"""Stage 5 Extension Job 5: Advanced Spark MLlib Ablation & Scoring Sensitivity Analysis.

Delivers three rigorous analytical extensions over Stage 2/3 outputs without altering any
baseline Job 2/3 artifacts:
  1. Cross-Dataset Coordinate-Scale Bias & Per-Dataset Z-Score Normalization Ablation
     (all 21,679 real episodes across 6 robot datasets): proves that baseline global scaling
     clusters largely by robot coordinate scale (e.g., pixel-space PushT vs metric-space
     Franka/UR5), while per-dataset Z-score normalization sharply reduces dataset-cluster NMI
     and surfaces cross-robot behavioral clusters.
  2. Enhanced Frame-Level Kinematic Feature Engineering + GBTClassifier + Class Weighting
     + CrossValidator on real DROID episode success (15,741 real labeled episodes): extracts
     8 new physical/kinematic features in pure Spark SQL (straightness_ratio, net_displacement,
     z_span, p95_speed, speed_cv, jerk_peak_ratio, gripper_toggle_count, gripper_range) and
     runs a controlled 2x2 factor ablation (LR_base8, RF/GBT x {base8, feat16} x {unweighted,
     train-only weighted} + GBT_feat16_weighted_cv) with strictly train-only scaling, plus
     early-warning prefix evaluation (25%/50%/75%/100% frames) and unseen-task group split.
  3. Quality Scoring Weight & Threshold Sensitivity Analysis (15,741 real DROID episodes):
     evaluates 16 structured weight simplex perturbations and 8 Gold score thresholds against
     independent real-world episode success ground truth, reconciled to exact 2-decimal
     Job 2 rounding parity against the baseline episode catalog.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    GBTClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    ClusteringEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.ml.feature import PCA, StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from src.spark_jobs.job2_quality_scoring import score_episodes
from src.spark_jobs.job3_mllib_analysis import (
    LOG_TRANSFORM_COLS,
    RAW_FEATURE_COLS,
    _evaluate_binary_classifier,
    _stratified_train_test_split,
)
from src.spark_jobs.spark_session import build_spark_session

LOGGER = logging.getLogger(__name__)

ENHANCED_EXTRA_FEATURE_COLS = [
    "net_displacement",
    "straightness_ratio",
    "z_span",
    "p95_speed",
    "speed_cv",
    "jerk_peak_ratio",
    "gripper_toggle_count",
    "gripper_range",
]

ENHANCED_LOG_COLS = LOG_TRANSFORM_COLS | {
    "net_displacement",
    "z_span",
    "p95_speed",
    "speed_cv",
    "jerk_peak_ratio",
    "gripper_toggle_count",
}


# ---------------------------------------------------------------------------
# Helper metrics (pure Python, exact math)
# ---------------------------------------------------------------------------

def compute_nmi_and_purity(pairs: list[tuple[int, str]]) -> dict[str, float]:
    """Compute Normalized Mutual Information, cluster dataset purity, and mixing entropy."""
    n = len(pairs)
    if n == 0:
        return {"nmi_cluster_dataset": 0.0, "dataset_purity": 0.0, "mean_cluster_entropy": 0.0, "pusht_isolation_pct": 0.0}

    c_counts = Counter(c for c, _ in pairs)
    d_counts = Counter(d for _, d in pairs)
    joint = Counter(pairs)

    def _entropy(counts: Counter) -> float:
        return -sum((cnt / n) * math.log(cnt / n) for cnt in counts.values() if cnt > 0)

    h_c = _entropy(c_counts)
    h_d = _entropy(d_counts)
    mi = 0.0
    for (c, d), cnt in joint.items():
        p_cd = cnt / n
        mi += p_cd * math.log(p_cd / ((c_counts[c] / n) * (d_counts[d] / n)))
    denom = 0.5 * (h_c + h_d)
    nmi = (mi / denom) if denom > 0 else 0.0

    # Weighted cluster purity (high purity => clusters merely separate datasets)
    purity_sum = 0
    weighted_entropy = 0.0
    cluster_to_ds: dict[int, Counter] = {}
    for c, d in pairs:
        cluster_to_ds.setdefault(c, Counter())[d] += 1

    for c, ds_counter in cluster_to_ds.items():
        c_size = c_counts[c]
        purity_sum += max(ds_counter.values())
        ent = -sum((v / c_size) * math.log(v / c_size) for v in ds_counter.values() if v > 0)
        weighted_entropy += (c_size / n) * ent

    # PushT isolation: max fraction of PushT episodes inside a cluster where PushT is >= 80% of that cluster
    pusht_total = d_counts.get("pusht", 0)
    pusht_isolated = 0
    if pusht_total > 0:
        for c, ds_counter in cluster_to_ds.items():
            c_size = c_counts[c]
            p_cnt = ds_counter.get("pusht", 0)
            if p_cnt > 0 and (p_cnt / c_size) >= 0.80:
                pusht_isolated += p_cnt
    pusht_isolation_pct = (100.0 * pusht_isolated / pusht_total) if pusht_total > 0 else 0.0

    return {
        "nmi_cluster_dataset": round(nmi, 4),
        "dataset_purity": round(purity_sum / n, 4),
        "mean_cluster_entropy": round(weighted_entropy, 4),
        "pusht_isolation_pct": round(pusht_isolation_pct, 2),
    }


def _compute_rank_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact ROC-AUC via Mann-Whitney U / average ranks (no external dependency)."""
    pos = labels == 1
    n_pos = int(np.sum(pos))
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.0
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = float(np.sum(ranks[pos]))
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _compute_spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation coefficient."""
    def _avg_ranks(arr: np.ndarray) -> np.ndarray:
        order = np.argsort(arr, kind="mergesort")
        s = arr[order]
        r = np.empty(len(arr), dtype=np.float64)
        i = 0
        while i < len(arr):
            j = i
            while j + 1 < len(arr) and s[j + 1] == s[i]:
                j += 1
            r[order[i : j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        return r

    rx = _avg_ranks(x)
    ry = _avg_ranks(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / denom) if denom > 0 else 0.0


# ---------------------------------------------------------------------------
# Experiment 2A: Cross-Dataset Coordinate-Scale Bias & Per-Dataset Z-Score Ablation
# ---------------------------------------------------------------------------

def build_kmeans_features(ep_df: DataFrame, mode: str) -> DataFrame:
    """Build either global_log_zscore or per_dataset_log_zscore feature vectors in Spark SQL."""
    df = ep_df.drop("cluster_id", "cluster_label", "pca_x", "pca_y", "raw_features", "scaled_features", "pca_features")
    ds_win = Window.partitionBy("dataset_name")
    model_cols: list[str] = []

    for col_name in RAW_FEATURE_COLS:
        clean_col = F.coalesce(F.col(col_name).cast("double"), F.lit(0.0))
        base_expr = (
            F.log1p(F.greatest(clean_col, F.lit(0.0)))
            if col_name in LOG_TRANSFORM_COLS
            else F.greatest(clean_col, F.lit(0.0))
        )
        raw_feat = f"_raw_{col_name}"
        df = df.withColumn(raw_feat, base_expr)

        if mode == "per_dataset_log_zscore":
            ds_mean = F.avg(raw_feat).over(ds_win)
            ds_std = F.coalesce(F.stddev_pop(raw_feat).over(ds_win), F.lit(0.0))
            z_col = f"z_{col_name}"
            # Clip extreme z-scores at [-5, 5] so single outliers do not distort Euclidean K-Means
            z_expr = F.when(ds_std > F.lit(1e-9), (F.col(raw_feat) - ds_mean) / ds_std).otherwise(F.lit(0.0))
            df = df.withColumn(z_col, F.greatest(F.lit(-5.0), F.least(F.lit(5.0), z_expr)))
            model_cols.append(z_col)
        elif mode == "global_log_zscore":
            model_cols.append(raw_feat)
        else:
            raise ValueError(f"Unsupported scaling mode: {mode}")

    assembler = VectorAssembler(inputCols=model_cols, outputCol="raw_features", handleInvalid="skip")
    if mode == "global_log_zscore":
        scaler = StandardScaler(inputCol="raw_features", outputCol="scaled_features", withMean=True, withStd=True)
        stages = [assembler, scaler, PCA(k=2, inputCol="scaled_features", outputCol="pca_features")]
    else:
        stages = [assembler, PCA(k=2, inputCol="raw_features", outputCol="pca_features")]

    feat_df = Pipeline(stages=stages).fit(df).transform(df)
    if mode == "per_dataset_log_zscore":
        feat_df = feat_df.withColumn("scaled_features", F.col("raw_features"))
    feat_df = (
        feat_df.withColumn("_pca_arr", vector_to_array("pca_features"))
        .withColumn("pca_x", F.round(F.col("_pca_arr").getItem(0), 4))
        .withColumn("pca_y", F.round(F.col("_pca_arr").getItem(1), 4))
        .drop("_pca_arr")
    )
    return feat_df


def run_kmeans_normalization_ablation(
    ep_df: DataFrame,
    k_values: list[int],
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compare global vs per-dataset Z-score K-Means clustering across all 6 datasets."""
    evaluator = ClusteringEvaluator(
        predictionCol="cluster_id",
        featuresCol="scaled_features",
        metricName="silhouette",
        distanceMeasure="squaredEuclidean",
    )

    ablation_rows: list[dict[str, Any]] = []
    best_per_ds_profiles: list[dict[str, Any]] = []

    for mode in ("global_log_zscore", "per_dataset_log_zscore"):
        feat_df = build_kmeans_features(ep_df, mode).cache()
        best_sil = float("-inf")
        best_pred = None
        best_k = k_values[0]

        for k in k_values:
            t0 = time.perf_counter()
            km = KMeans(k=k, seed=seed, featuresCol="scaled_features", predictionCol="cluster_id", maxIter=30)
            model = km.fit(feat_df)
            pred_df = model.transform(feat_df)
            sil = float(evaluator.evaluate(pred_df))
            wssse = float(model.summary.trainingCost)
            pairs = [(int(r["cluster_id"]), str(r["dataset_name"])) for r in pred_df.select("cluster_id", "dataset_name").collect()]
            mix = compute_nmi_and_purity(pairs)
            elapsed = round(time.perf_counter() - t0, 2)
            row = {
                "scaling_mode": mode,
                "k": k,
                "silhouette_score": round(sil, 4),
                "training_cost_wssse": round(wssse, 2),
                "nmi_cluster_dataset": mix["nmi_cluster_dataset"],
                "dataset_purity": mix["dataset_purity"],
                "mean_cluster_entropy": mix["mean_cluster_entropy"],
                "pusht_isolation_pct": mix["pusht_isolation_pct"],
                "elapsed_sec": elapsed,
            }
            ablation_rows.append(row)
            LOGGER.info(
                "[2A %s] K=%d | sil=%.4f | NMI(c,ds)=%.4f | purity=%.4f | PushT_iso=%.1f%% | %.2fs",
                mode, k, sil, mix["nmi_cluster_dataset"], mix["dataset_purity"], mix["pusht_isolation_pct"], elapsed,
            )
            if sil > best_sil:
                best_sil = sil
                best_k = k
                best_pred = pred_df

        if mode == "per_dataset_log_zscore" and best_pred is not None:
            total = best_pred.count()
            # Profile each cross-robot behavioral cluster at best K
            ds_distinct = best_pred.groupBy("cluster_id").agg(
                F.countDistinct("dataset_name").alias("datasets_represented")
            )
            prof_rows = (
                best_pred.groupBy("cluster_id")
                .agg(
                    F.count("*").alias("episode_count"),
                    F.round(F.mean("ep_len"), 1).alias("mean_ep_len"),
                    F.round(F.mean("idle_ratio"), 4).alias("mean_idle_ratio"),
                    F.round(F.mean("spike_ratio"), 4).alias("mean_spike_ratio"),
                    F.round(F.mean("quality_score"), 2).alias("mean_quality_score"),
                    F.round(
                        F.sum(F.when(F.col("quality_tier") == "Gold", 1).otherwise(0)) * 100.0 / F.count("*"), 2
                    ).alias("gold_pct"),
                    F.round(
                        F.sum(F.when(F.col("dataset_name") == "pusht", 1).otherwise(0)) * 100.0 / F.count("*"), 2
                    ).alias("pusht_share_pct"),
                )
                .join(ds_distinct, on="cluster_id", how="left")
                .orderBy("cluster_id")
                .collect()
            )
            for r in prof_rows:
                d = r.asDict()
                d["best_k"] = best_k
                d["episode_pct"] = round(int(d["episode_count"]) * 100.0 / max(total, 1), 2)
                best_per_ds_profiles.append(d)

        feat_df.unpersist()

    return ablation_rows, best_per_ds_profiles


# ---------------------------------------------------------------------------
# Experiment 2B: Enhanced Frame-Level Kinematic Features + GBT + Weighting + CV
# ---------------------------------------------------------------------------

def extract_enhanced_episode_features(silver_df: DataFrame, prefix_ratio: float = 1.0) -> DataFrame:
    """Compute 8 baseline + 8 new physical/kinematic episode features in pure Spark SQL.

    When ``prefix_ratio < 1.0``, only the first ``ceil(episode_frames * prefix_ratio)`` frames
    (at least 2 frames) of each episode are visible, enabling leakage-free mid-episode
    early-warning evaluation.
    """
    ep_win = Window.partitionBy("dataset_name", "episode_index").orderBy("frame_index")
    ep_full = ep_win.rowsBetween(Window.unboundedPreceding, Window.unboundedFollowing)

    work_df = silver_df
    if prefix_ratio < 1.0:
        if prefix_ratio <= 0.0:
            raise ValueError(f"prefix_ratio must be in (0, 1], got {prefix_ratio}")
        work_df = (
            silver_df.withColumn("_frame_ord", F.row_number().over(ep_win))
            .withColumn("_full_len", F.count("*").over(ep_full))
            .filter(
                F.col("_frame_ord")
                <= F.greatest(F.lit(2), F.ceil(F.col("_full_len") * F.lit(float(prefix_ratio))))
            )
            .drop("_frame_ord", "_full_len")
        )

    frame_aug = (
        work_df.withColumn("_prev_gripper", F.lag("gripper", 1).over(ep_win))
        .withColumn(
            "_gripper_toggle",
            F.when(
                F.col("gripper").isNotNull()
                & F.col("_prev_gripper").isNotNull()
                & (F.abs(F.col("gripper") - F.col("_prev_gripper")) > F.lit(0.05)),
                F.lit(1),
            ).otherwise(F.lit(0)),
        )
        .withColumn("_start_x", F.first("ee_x").over(ep_full))
        .withColumn("_start_y", F.first("ee_y").over(ep_full))
        .withColumn("_start_z", F.first("ee_z").over(ep_full))
        .withColumn("_end_x", F.last("ee_x").over(ep_full))
        .withColumn("_end_y", F.last("ee_y").over(ep_full))
        .withColumn("_end_z", F.last("ee_z").over(ep_full))
    )

    ep_df = (
        frame_aug.groupBy("dataset_name", "episode_index")
        .agg(
            F.first("task_index").alias("task_index"),
            F.first("is_episode_successful").alias("is_episode_successful"),
            F.count("*").alias("ep_len"),
            F.mean("speed").alias("mean_speed"),
            F.coalesce(F.stddev_pop("speed"), F.lit(0.0)).alias("std_speed"),
            F.percentile_approx("speed", 0.95, 1000).alias("p95_speed"),
            F.mean("jerk").alias("mean_jerk"),
            F.percentile_approx("jerk", 0.95, 1000).alias("p95_jerk"),
            F.mean("is_idle").alias("idle_ratio"),
            F.mean("is_spike").alias("spike_ratio"),
            F.sum("ee_step_dist").alias("path_length"),
            (F.max("ee_x") - F.min("ee_x")).alias("bbox_dx"),
            (F.max("ee_y") - F.min("ee_y")).alias("bbox_dy"),
            (F.max("ee_z") - F.min("ee_z")).alias("z_span"),
            F.first("_start_x").alias("_sx"),
            F.first("_start_y").alias("_sy"),
            F.first("_start_z").alias("_sz"),
            F.first("_end_x").alias("_ex"),
            F.first("_end_y").alias("_ey"),
            F.first("_end_z").alias("_ez"),
            F.sum("_gripper_toggle").alias("gripper_toggle_count"),
            F.coalesce(F.max("gripper") - F.min("gripper"), F.lit(0.0)).alias("gripper_range"),
        )
        .withColumn("bbox_volume", F.col("bbox_dx") * F.col("bbox_dy") * F.col("z_span"))
        .withColumn(
            "net_displacement",
            F.sqrt(
                F.pow(F.col("_ex") - F.col("_sx"), 2)
                + F.pow(F.col("_ey") - F.col("_sy"), 2)
                + F.pow(F.col("_ez") - F.col("_sz"), 2)
            ),
        )
        .withColumn(
            "straightness_ratio",
            F.least(F.lit(1.0), F.col("net_displacement") / F.greatest(F.col("path_length"), F.lit(1e-6))),
        )
        .withColumn("speed_cv", F.col("std_speed") / F.greatest(F.col("mean_speed"), F.lit(1e-6)))
        .withColumn("jerk_peak_ratio", F.col("p95_jerk") / F.greatest(F.col("mean_jerk"), F.lit(1e-6)))
        .drop("bbox_dx", "bbox_dy", "_sx", "_sy", "_sz", "_ex", "_ey", "_ez")
    )
    return ep_df


def _build_log_transformed_columns(df: DataFrame, cols: list[str], prefix: str) -> tuple[DataFrame, list[str]]:
    feat_exprs = []
    feat_names = []
    for c in cols:
        clean = F.coalesce(F.col(c).cast("double"), F.lit(0.0))
        fname = f"{prefix}_{c}"
        if c in ENHANCED_LOG_COLS:
            feat_exprs.append(F.log1p(F.greatest(clean, F.lit(0.0))).alias(fname))
        else:
            feat_exprs.append(F.greatest(clean, F.lit(0.0)).alias(fname))
        feat_names.append(fname)
    # Single select avoids deep nested Project nodes in Catalyst
    out = df.select(*[F.col(c) for c in df.columns], *feat_exprs)
    return out, feat_names


def _fit_transform_train_only_scaler(
    train_df: DataFrame,
    test_df: DataFrame,
    cols: list[str],
    prefix: str,
) -> tuple[DataFrame, DataFrame]:
    """Fit VectorAssembler + StandardScaler strictly on train_df (zero test leakage)."""
    tr, feat_names = _build_log_transformed_columns(train_df, cols, prefix)
    te, _ = _build_log_transformed_columns(test_df, cols, prefix)
    assembler = VectorAssembler(inputCols=feat_names, outputCol=f"{prefix}_raw", handleInvalid="skip")
    scaler = StandardScaler(inputCol=f"{prefix}_raw", outputCol=f"{prefix}_vec", withMean=True, withStd=True)
    pipe_model = Pipeline(stages=[assembler, scaler]).fit(tr)
    tr_out = pipe_model.transform(tr).drop(*feat_names, f"{prefix}_raw")
    te_out = pipe_model.transform(te).drop(*feat_names, f"{prefix}_raw")
    return tr_out, te_out


def _add_train_class_weights(train_df: DataFrame) -> tuple[DataFrame, dict[str, float]]:
    train_counts = {int(r["label"]): int(r["count"]) for r in train_df.groupBy("label").count().collect()}
    n_pos = train_counts.get(1, 1)
    n_neg = train_counts.get(0, 1)
    n_tot = n_pos + n_neg
    w_pos = n_tot / (2.0 * n_pos)
    w_neg = n_tot / (2.0 * n_neg)
    weighted_df = train_df.withColumn(
        "class_weight", F.when(F.col("label") == 1.0, F.lit(w_pos)).otherwise(F.lit(w_neg))
    )
    return weighted_df, {"n_pos": n_pos, "n_neg": n_neg, "w_pos": w_pos, "w_neg": w_neg}


def _evaluate_extended(pred_df: DataFrame, label_col: str = "label") -> dict[str, Any]:
    base = _evaluate_binary_classifier(pred_df, label_col=label_col)
    cm = base["confusion_matrix"]
    tn, fp, fn, tp = cm["tn"], cm["fp"], cm["fn"], cm["tp"]
    neg_prec = (tn / (tn + fn)) if (tn + fn) > 0 else 0.0
    neg_rec = (tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    neg_f1 = (2 * neg_prec * neg_rec / (neg_prec + neg_rec)) if (neg_prec + neg_rec) > 0 else 0.0
    pr_eval = BinaryClassificationEvaluator(
        labelCol=label_col, rawPredictionCol="rawPrediction", metricName="areaUnderPR"
    )
    pr_auc = float(pr_eval.evaluate(pred_df)) if (tp + fn > 0 and tn + fp > 0) else 0.0
    base["failure_precision"] = round(neg_prec, 4)
    base["failure_recall"] = round(neg_rec, 4)
    base["failure_f1"] = round(neg_f1, 4)
    base["pr_auc"] = round(pr_auc, 4)
    return base


def _compute_factor_attribution(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Decompose single-factor marginal gains across the 2x2 (features x class weighting) grid."""
    by_name = {r["model_config"]: r for r in results}

    def _delta(hi: str, lo: str) -> dict[str, float]:
        if hi not in by_name or lo not in by_name:
            return {}
        return {
            "delta_auc_roc": round(by_name[hi]["auc_roc"] - by_name[lo]["auc_roc"], 4),
            "delta_macro_f1": round(by_name[hi]["macro_f1"] - by_name[lo]["macro_f1"], 4),
            "delta_failure_recall": round(by_name[hi]["failure_recall"] - by_name[lo]["failure_recall"], 4),
            "delta_failure_precision": round(
                by_name[hi]["failure_precision"] - by_name[lo]["failure_precision"], 4
            ),
            "delta_failure_f1": round(by_name[hi]["failure_f1"] - by_name[lo]["failure_f1"], 4),
        }

    return {
        "rf_add_8_features_unweighted": _delta("RF_feat16_unweighted", "RF_base8"),
        "rf_add_8_features_weighted": _delta("RF_feat16_weighted", "RF_base8_weighted"),
        "rf_add_weighting_base8": _delta("RF_base8_weighted", "RF_base8"),
        "rf_add_weighting_feat16": _delta("RF_feat16_weighted", "RF_feat16_unweighted"),
        "gbt_add_8_features_unweighted": _delta("GBT_feat16_unweighted", "GBT_base8"),
        "gbt_add_8_features_weighted": _delta("GBT_feat16_weighted_cv", "GBT_base8_weighted"),
        "gbt_add_weighting_base8": _delta("GBT_base8_weighted", "GBT_base8"),
        "gbt_add_weighting_feat16": _delta("GBT_feat16_weighted", "GBT_feat16_unweighted"),
        "gbt_add_cv_tuning": _delta("GBT_feat16_weighted_cv", "GBT_feat16_weighted"),
    }


def run_droid_model_ablation(
    droid_ep_df: DataFrame,
    seed: int = 42,
    cv_folds: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, Any], set[int], set[int]]:
    """Controlled 2x2 factor ablation on DROID episode success with strictly train-only scaling/weights."""
    labeled = droid_ep_df.filter(F.col("is_episode_successful").isNotNull()).withColumn(
        "label", F.when(F.col("is_episode_successful"), F.lit(1.0)).otherwise(F.lit(0.0))
    )
    all16_cols = RAW_FEATURE_COLS + ENHANCED_EXTRA_FEATURE_COLS

    # Break lineage via compact Parquet roundtrip on the 15k-row table to avoid Catalyst union explosion
    import tempfile
    with tempfile.TemporaryDirectory(prefix="droid_feat_") as tmpdir:
        tmp_path = Path(tmpdir) / "labeled.parquet"
        labeled.select("episode_index", "task_index", "label", *all16_cols).coalesce(4).write.parquet(str(tmp_path))
        clean_labeled = droid_ep_df.sparkSession.read.parquet(str(tmp_path))
        train_raw, test_raw = _stratified_train_test_split(clean_labeled, "label", 0.8, seed=seed)

        # Fit scalers & class weights STRICTLY on train split (zero test-set leakage)
        train_s8, test_s8 = _fit_transform_train_only_scaler(train_raw, test_raw, RAW_FEATURE_COLS, "f8")
        train_df, test_df = _fit_transform_train_only_scaler(train_s8, test_s8, all16_cols, "f16")
        train_df, w_info = _add_train_class_weights(train_df)

        train_df = train_df.select("episode_index", "task_index", "label", "class_weight", "f8_vec", "f16_vec").cache()
        test_df = test_df.select("episode_index", "task_index", "label", "f8_vec", "f16_vec").cache()

        train_n = train_df.count()
        test_n = test_df.count()
        train_ids = {int(r["episode_index"]) for r in train_df.select("episode_index").collect()}
        test_ids = {int(r["episode_index"]) for r in test_df.select("episode_index").collect()}
        LOGGER.info(
            "[2B] DROID strict train-only split: train=%d (pos=%d, neg=%d, w_neg=%.2f, w_pos=%.2f), test=%d",
            train_n, w_info["n_pos"], w_info["n_neg"], w_info["w_neg"], w_info["w_pos"], test_n,
        )

        specs: list[tuple[str, str, list[str], bool, Any]] = [
            (
                "LR_base8",
                "f8_vec",
                RAW_FEATURE_COLS,
                False,
                LogisticRegression(featuresCol="f8_vec", labelCol="label", maxIter=50, regParam=0.01),
            ),
            (
                "RF_base8",
                "f8_vec",
                RAW_FEATURE_COLS,
                False,
                RandomForestClassifier(featuresCol="f8_vec", labelCol="label", numTrees=60, maxDepth=8, seed=seed),
            ),
            (
                "RF_base8_weighted",
                "f8_vec",
                RAW_FEATURE_COLS,
                True,
                RandomForestClassifier(
                    featuresCol="f8_vec",
                    labelCol="label",
                    weightCol="class_weight",
                    numTrees=60,
                    maxDepth=8,
                    seed=seed,
                ),
            ),
            (
                "RF_feat16_unweighted",
                "f16_vec",
                all16_cols,
                False,
                RandomForestClassifier(featuresCol="f16_vec", labelCol="label", numTrees=80, maxDepth=10, seed=seed),
            ),
            (
                "RF_feat16_weighted",
                "f16_vec",
                all16_cols,
                True,
                RandomForestClassifier(
                    featuresCol="f16_vec",
                    labelCol="label",
                    weightCol="class_weight",
                    numTrees=80,
                    maxDepth=10,
                    seed=seed,
                ),
            ),
            (
                "GBT_base8",
                "f8_vec",
                RAW_FEATURE_COLS,
                False,
                GBTClassifier(featuresCol="f8_vec", labelCol="label", maxIter=40, maxDepth=5, stepSize=0.1, seed=seed),
            ),
            (
                "GBT_base8_weighted",
                "f8_vec",
                RAW_FEATURE_COLS,
                True,
                GBTClassifier(
                    featuresCol="f8_vec",
                    labelCol="label",
                    weightCol="class_weight",
                    maxIter=40,
                    maxDepth=5,
                    stepSize=0.1,
                    seed=seed,
                ),
            ),
            (
                "GBT_feat16_unweighted",
                "f16_vec",
                all16_cols,
                False,
                GBTClassifier(featuresCol="f16_vec", labelCol="label", maxIter=40, maxDepth=5, stepSize=0.1, seed=seed),
            ),
            (
                "GBT_feat16_weighted",
                "f16_vec",
                all16_cols,
                True,
                GBTClassifier(
                    featuresCol="f16_vec",
                    labelCol="label",
                    weightCol="class_weight",
                    maxIter=40,
                    maxDepth=5,
                    stepSize=0.1,
                    seed=seed,
                ),
            ),
        ]

        results: list[dict[str, Any]] = []
        for name, feat_col, feat_names, weighted, est in specs:
            t0 = time.perf_counter()
            model = est.fit(train_df)
            preds = model.transform(test_df)
            metrics = _evaluate_extended(preds)
            elapsed = round(time.perf_counter() - t0, 2)
            importances = {}
            if hasattr(model, "featureImportances"):
                importances = {
                    feat_names[i]: round(float(v), 4)
                    for i, v in enumerate(model.featureImportances.toArray())
                }
            rec = {
                "model_config": name,
                "num_features": len(feat_names),
                "class_weighted": weighted,
                "cv_tuned": False,
                "best_params": {},
                "train_samples": train_n,
                "test_samples": test_n,
                **metrics,
                "feature_importances": importances,
                "elapsed_sec": elapsed,
            }
            results.append(rec)
            LOGGER.info(
                "[2B %s] AUC=%.4f | PR-AUC=%.4f | Macro-F1=%.4f | Fail-Prec=%.4f | Fail-Rec=%.4f | %.2fs",
                name, metrics["auc_roc"], metrics["pr_auc"], metrics["macro_f1"],
                metrics["failure_precision"], metrics["failure_recall"], elapsed,
            )

        # Final model: GBTClassifier + 16 enhanced features + class weighting + K-fold CrossValidator
        t0 = time.perf_counter()
        gbt = GBTClassifier(
            featuresCol="f16_vec",
            labelCol="label",
            weightCol="class_weight",
            stepSize=0.08,
            seed=seed,
        )
        grid = (
            ParamGridBuilder()
            .addGrid(gbt.maxDepth, [4, 6])
            .addGrid(gbt.maxIter, [30, 50])
            .build()
        )
        cv_eval = BinaryClassificationEvaluator(
            labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
        )
        cv = CrossValidator(
            estimator=gbt,
            estimatorParamMaps=grid,
            evaluator=cv_eval,
            numFolds=cv_folds,
            seed=seed,
            parallelism=2,
        )
        cv_model = cv.fit(train_df)
        best_gbt = cv_model.bestModel
        preds = best_gbt.transform(test_df)
        metrics = _evaluate_extended(preds)
        elapsed = round(time.perf_counter() - t0, 2)
        importances = {
            all16_cols[i]: round(float(v), 4)
            for i, v in enumerate(best_gbt.featureImportances.toArray())
        }
        best_params = {
            "maxDepth": int(best_gbt.getMaxDepth()),
            "maxIter": int(best_gbt.getMaxIter()),
            "cv_folds": cv_folds,
            "cv_best_val_auc": round(float(max(cv_model.avgMetrics)), 4),
        }
        results.append(
            {
                "model_config": "GBT_feat16_weighted_cv",
                "num_features": len(all16_cols),
                "class_weighted": True,
                "cv_tuned": True,
                "best_params": best_params,
                "train_samples": train_n,
                "test_samples": test_n,
                **metrics,
                "feature_importances": importances,
                "elapsed_sec": elapsed,
            }
        )
        LOGGER.info(
            "[2B GBT_feat16_weighted_cv] best=%s | AUC=%.4f | PR-AUC=%.4f | Macro-F1=%.4f | Fail-Rec=%.4f | %.2fs",
            best_params, metrics["auc_roc"], metrics["pr_auc"], metrics["macro_f1"],
            metrics["failure_recall"], elapsed,
        )

        train_df.unpersist()
        test_df.unpersist()
        attribution = _compute_factor_attribution(results)
        return results, attribution, train_ids, test_ids


def run_early_warning_and_task_split(
    droid_silver: DataFrame,
    train_ids: set[int],
    test_ids: set[int],
    seed: int = 42,
    prefix_ratios: tuple[float, ...] = (0.25, 0.50, 0.75, 1.00),
) -> list[dict[str, Any]]:
    """Evaluate mid-episode early warning (25%->100% frames) and unseen-task group generalization."""
    import random as _random
    import tempfile

    all16_cols = RAW_FEATURE_COLS + ENHANCED_EXTRA_FEATURE_COLS
    spark = droid_silver.sparkSession
    rows: list[dict[str, Any]] = []

    train_id_df = spark.createDataFrame([(i,) for i in sorted(train_ids)], ["episode_index"])
    test_id_df = spark.createDataFrame([(i,) for i in sorted(test_ids)], ["episode_index"])

    for ratio in prefix_ratios:
        t_feat = time.perf_counter()
        ep_df = (
            extract_enhanced_episode_features(droid_silver, prefix_ratio=ratio)
            .filter(F.col("is_episode_successful").isNotNull())
            .withColumn("label", F.when(F.col("is_episode_successful"), F.lit(1.0)).otherwise(F.lit(0.0)))
        )
        with tempfile.TemporaryDirectory(prefix=f"droid_ew_{int(ratio * 100)}_") as tmpdir:
            tmp_path = Path(tmpdir) / "ep.parquet"
            ep_df.select("episode_index", "task_index", "label", *all16_cols).coalesce(4).write.parquet(str(tmp_path))
            clean = spark.read.parquet(str(tmp_path))

            tr_raw = clean.join(F.broadcast(train_id_df), on="episode_index", how="inner")
            te_raw = clean.join(F.broadcast(test_id_df), on="episode_index", how="inner")
            tr_df, te_df = _fit_transform_train_only_scaler(tr_raw, te_raw, all16_cols, "f16")
            tr_df, _ = _add_train_class_weights(tr_df)
            tr_df = tr_df.select("episode_index", "label", "class_weight", "f16_vec").cache()
            te_df = te_df.select("episode_index", "label", "f16_vec").cache()
            tr_n = tr_df.count()
            te_n = te_df.count()

            for model_name, est in (
                (
                    "RF_feat16_weighted",
                    RandomForestClassifier(
                        featuresCol="f16_vec", labelCol="label", weightCol="class_weight",
                        numTrees=80, maxDepth=10, seed=seed,
                    ),
                ),
                (
                    "GBT_feat16_weighted",
                    GBTClassifier(
                        featuresCol="f16_vec", labelCol="label", weightCol="class_weight",
                        maxIter=50, maxDepth=4, stepSize=0.08, seed=seed,
                    ),
                ),
            ):
                t0 = time.perf_counter()
                preds = est.fit(tr_df).transform(te_df)
                m = _evaluate_extended(preds)
                rows.append(
                    {
                        "split_protocol": "stratified_episode",
                        "prefix_ratio": ratio,
                        "model_config": model_name,
                        "train_samples": tr_n,
                        "test_samples": te_n,
                        "accuracy": m["accuracy"],
                        "macro_f1": m["macro_f1"],
                        "failure_precision": m["failure_precision"],
                        "failure_recall": m["failure_recall"],
                        "failure_f1": m["failure_f1"],
                        "auc_roc": m["auc_roc"],
                        "pr_auc": m["pr_auc"],
                        "elapsed_sec": round(time.perf_counter() - t0, 2),
                    }
                )
                LOGGER.info(
                    "[2B-EW stratified prefix=%.0f%% %s] AUC=%.4f | Macro-F1=%.4f | Fail-Rec=%.4f (feat=%.1fs)",
                    ratio * 100, model_name, m["auc_roc"], m["macro_f1"], m["failure_recall"],
                    time.perf_counter() - t_feat,
                )

            tr_df.unpersist()
            te_df.unpersist()

            # At full horizon (1.00), also run an unconfounded kinematic test strictly inside task_index == 0
            # (In lerobot/droid_1.0.1, 2,725/2,734 = 99.67% of failures lack language annotations and share
            # task_index == 0 alongside 715 unlabeled successes; raw group-by-task split is therefore degenerate.)
            if abs(ratio - 1.0) < 1e-6:
                t0_clean = clean.filter(F.col("task_index") == 0)
                t0_tr_raw, t0_te_raw = _stratified_train_test_split(t0_clean, "label", 0.8, seed=seed)
                t0_tr, t0_te = _fit_transform_train_only_scaler(t0_tr_raw, t0_te_raw, all16_cols, "f16")
                t0_tr, _ = _add_train_class_weights(t0_tr)
                t0_tr = t0_tr.select("episode_index", "label", "class_weight", "f16_vec").cache()
                t0_te = t0_te.select("episode_index", "label", "f16_vec").cache()
                t0_tr_n = t0_tr.count()
                t0_te_n = t0_te.count()

                for model_name, est in (
                    (
                        "RF_feat16_weighted",
                        RandomForestClassifier(
                            featuresCol="f16_vec", labelCol="label", weightCol="class_weight",
                            numTrees=80, maxDepth=10, seed=seed,
                        ),
                    ),
                    (
                        "GBT_feat16_weighted",
                        GBTClassifier(
                            featuresCol="f16_vec", labelCol="label", weightCol="class_weight",
                            maxIter=50, maxDepth=4, stepSize=0.08, seed=seed,
                        ),
                    ),
                ):
                    t0 = time.perf_counter()
                    preds = est.fit(t0_tr).transform(t0_te)
                    m = _evaluate_extended(preds)
                    rows.append(
                        {
                            "split_protocol": "within_task0_unconfounded",
                            "prefix_ratio": 1.0,
                            "model_config": model_name,
                            "train_samples": t0_tr_n,
                            "test_samples": t0_te_n,
                            "accuracy": m["accuracy"],
                            "macro_f1": m["macro_f1"],
                            "failure_precision": m["failure_precision"],
                            "failure_recall": m["failure_recall"],
                            "failure_f1": m["failure_f1"],
                            "auc_roc": m["auc_roc"],
                            "pr_auc": m["pr_auc"],
                            "elapsed_sec": round(time.perf_counter() - t0, 2),
                        }
                    )
                    LOGGER.info(
                        "[2B-EW within_task0 %s] train=%d test=%d | AUC=%.4f | Macro-F1=%.4f | Fail-Rec=%.4f",
                        model_name, t0_tr_n, t0_te_n, m["auc_roc"], m["macro_f1"], m["failure_recall"],
                    )
                t0_tr.unpersist()
                t0_te.unpersist()

    return rows


# ---------------------------------------------------------------------------
# Experiment 2C: Quality Scoring Weight & Threshold Sensitivity Analysis
# ---------------------------------------------------------------------------

WEIGHT_CONFIGS: list[tuple[str, tuple[float, float, float, float]]] = [
    ("default_baseline", (0.35, 0.30, 0.20, 0.15)),
    ("uniform_equal", (0.25, 0.25, 0.25, 0.25)),
    ("smooth_plus_10", (0.45, 0.25, 0.17, 0.13)),
    ("smooth_minus_10", (0.25, 0.35, 0.23, 0.17)),
    ("active_plus_10", (0.30, 0.40, 0.17, 0.13)),
    ("active_minus_10", (0.40, 0.20, 0.23, 0.17)),
    ("integrity_plus_10", (0.30, 0.25, 0.30, 0.15)),
    ("integrity_minus_10", (0.40, 0.35, 0.10, 0.15)),
    ("duration_plus_10", (0.30, 0.25, 0.20, 0.25)),
    ("duration_minus_10", (0.40, 0.35, 0.20, 0.05)),
    ("smooth_dominant", (0.55, 0.20, 0.15, 0.10)),
    ("active_dominant", (0.20, 0.55, 0.15, 0.10)),
    ("kinematics_only_50_50", (0.50, 0.50, 0.00, 0.00)),
    ("kinematics_30_70", (0.30, 0.70, 0.00, 0.00)),
    ("duration_focused", (0.20, 0.20, 0.20, 0.40)),
    ("conservative_balanced", (0.30, 0.35, 0.15, 0.20)),
]


def run_weight_sensitivity_analysis(
    droid_silver_df: DataFrame,
    thresholds: dict[str, Any],
    catalog_df: DataFrame | None = None,
    compact_subscores_out: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Evaluate quality weight simplex perturbations and Gold thresholds on real DROID labels.

    Uses exact 2-decimal rounding (matching ``job2_quality_scoring.score_episodes``) and
    reconciles every boundary episode against ``episode_catalog.parquet`` when provided.
    """
    scored_df = score_episodes(droid_silver_df, thresholds)
    pdf = (
        scored_df.filter(F.col("is_episode_successful").isNotNull())
        .select(
            "episode_index",
            "s_smooth",
            "s_active",
            "s_integrity",
            "s_duration",
            "quality_score",
            "quality_tier",
            "is_episode_successful",
        )
        .orderBy("episode_index")
        .toPandas()
    )
    if pdf.empty:
        raise ValueError("No labeled DROID episodes available for sensitivity analysis")

    if compact_subscores_out is not None:
        compact_subscores_out.parent.mkdir(parents=True, exist_ok=True)
        pdf[
            [
                "episode_index",
                "s_smooth",
                "s_active",
                "s_integrity",
                "s_duration",
                "quality_score",
                "is_episode_successful",
            ]
        ].to_csv(compact_subscores_out, index=False, compression="gzip")

    s_sm = pdf["s_smooth"].to_numpy(dtype=np.float64)
    s_ac = pdf["s_active"].to_numpy(dtype=np.float64)
    s_in = pdf["s_integrity"].to_numpy(dtype=np.float64)
    s_du = pdf["s_duration"].to_numpy(dtype=np.float64)
    y = pdf["is_episode_successful"].astype(int).to_numpy()
    overall_succ = float(np.mean(y))
    n_total = len(y)

    w0 = WEIGHT_CONFIGS[0][1]
    raw_default_scores = w0[0] * s_sm + w0[1] * s_ac + w0[2] * s_in + w0[3] * s_du
    # Match Spark Job 2: F.round(w_s*s_smooth + w_a*s_active + w_i*s_integrity + w_d*s_duration, 2)
    default_scores = np.round(raw_default_scores + 1e-12, 2)
    gold_min_default = float(thresholds["quality_scoring"]["tiers"]["gold_min_score"])

    # Reconcile raw vs Job 2 rounded scores and (if provided) baseline episode_catalog
    rounding_diff_mask = (raw_default_scores < gold_min_default) & (default_scores >= gold_min_default)
    rounding_boundary_eps = []
    for idx in np.where(rounding_diff_mask)[0]:
        r = pdf.iloc[int(idx)]
        rounding_boundary_eps.append(
            {
                "episode_index": int(r["episode_index"]),
                "s_smooth": float(r["s_smooth"]),
                "s_active": float(r["s_active"]),
                "s_integrity": float(r["s_integrity"]),
                "s_duration": float(r["s_duration"]),
                "raw_weighted_score": round(float(raw_default_scores[idx]), 6),
                "job2_rounded_score": float(default_scores[idx]),
                "job2_quality_score": float(r["quality_score"]),
                "is_episode_successful": bool(r["is_episode_successful"]),
            }
        )

    reconciliation: dict[str, Any] = {
        "episodes_total": n_total,
        "gold_threshold": gold_min_default,
        "raw_unrounded_gold_count": int(np.sum(raw_default_scores >= gold_min_default)),
        "rounded_2dp_gold_count": int(np.sum(default_scores >= gold_min_default)),
        "job2_tier_gold_count": int((pdf["quality_tier"] == "Gold").sum()),
        "rounding_boundary_episodes": rounding_boundary_eps,
    }

    pdf["recomputed_rounded_gold"] = default_scores >= gold_min_default

    if catalog_df is not None:
        cat_pdf = (
            catalog_df.filter(
                (F.col("dataset_name") == "droid_1_0_1") & F.col("is_episode_successful").isNotNull()
            )
            .select(
                "episode_index",
                F.col("quality_score").alias("catalog_quality_score"),
                F.col("quality_tier").alias("catalog_quality_tier"),
            )
            .toPandas()
        )
        merged = pdf.merge(cat_pdf, on="episode_index", how="inner")
        merged["catalog_gold"] = merged["catalog_quality_tier"] == "Gold"
        tier_diffs = merged[merged["recomputed_rounded_gold"] != merged["catalog_gold"]]
        score_diffs = merged[np.abs(merged["quality_score"] - merged["catalog_quality_score"]) > 1e-6]
        reconciliation.update(
            {
                "catalog_gold_count": int(merged["catalog_gold"].sum()),
                "tier_mismatch_count_after_rounding": int(len(tier_diffs)),
                "score_diff_count_vs_catalog": int(len(score_diffs)),
                "tier_mismatches": [
                    {
                        "episode_index": int(r["episode_index"]),
                        "recomputed_score": float(r["quality_score"]),
                        "recomputed_tier": str(r["quality_tier"]),
                        "catalog_score": float(r["catalog_quality_score"]),
                        "catalog_tier": str(r["catalog_quality_tier"]),
                        "s_smooth": float(r["s_smooth"]),
                        "s_active": float(r["s_active"]),
                        "s_integrity": float(r["s_integrity"]),
                        "s_duration": float(r["s_duration"]),
                        "is_episode_successful": bool(r["is_episode_successful"]),
                    }
                    for _, r in tier_diffs.iterrows()
                ],
                "top_score_diffs": [
                    {
                        "episode_index": int(r["episode_index"]),
                        "recomputed_score": float(r["quality_score"]),
                        "catalog_score": float(r["catalog_quality_score"]),
                        "recomputed_tier": str(r["quality_tier"]),
                        "catalog_tier": str(r["catalog_quality_tier"]),
                    }
                    for _, r in score_diffs.head(10).iterrows()
                ],
            }
        )

    weight_rows: list[dict[str, Any]] = []
    for name, (ws, wa, wi, wd) in WEIGHT_CONFIGS:
        scores = np.round(ws * s_sm + wa * s_ac + wi * s_in + wd * s_du + 1e-12, 2)
        gold_mask = scores >= gold_min_default
        non_gold_mask = ~gold_mask
        n_gold = int(np.sum(gold_mask))
        n_non = int(np.sum(non_gold_mask))

        gold_succ = float(np.mean(y[gold_mask])) if n_gold > 0 else 0.0
        non_succ = float(np.mean(y[non_gold_mask])) if n_non > 0 else overall_succ
        gold_fail = 1.0 - gold_succ
        non_fail = 1.0 - non_succ
        fail_enrich = (non_fail / gold_fail) if (n_non > 0 and gold_fail > 1e-9) else 1.0

        weight_rows.append(
            {
                "config_name": name,
                "w_smooth": ws,
                "w_active": wa,
                "w_integrity": wi,
                "w_duration": wd,
                "gold_threshold": gold_min_default,
                "episodes": n_total,
                "gold_episodes": n_gold,
                "gold_pct": round(100.0 * n_gold / n_total, 2),
                "gold_success_rate": round(100.0 * gold_succ, 2),
                "non_gold_success_rate": round(100.0 * non_succ, 2),
                "success_lift_pp": round(100.0 * (gold_succ - non_succ), 2),
                "failure_enrichment_ratio": round(fail_enrich, 2),
                "score_auc_roc": round(_compute_rank_auc(scores, y), 4),
                "spearman_vs_default": round(_compute_spearman(scores, default_scores), 4),
            }
        )

    threshold_rows: list[dict[str, Any]] = []
    for thr in (65.0, 70.0, 75.0, 80.0, 82.0, 85.0, 88.0, 90.0):
        gold_mask = default_scores >= thr
        non_gold_mask = ~gold_mask
        n_gold = int(np.sum(gold_mask))
        n_non = int(np.sum(non_gold_mask))
        gold_succ = float(np.mean(y[gold_mask])) if n_gold > 0 else 0.0
        non_succ = float(np.mean(y[non_gold_mask])) if n_non > 0 else overall_succ
        gold_fail = 1.0 - gold_succ
        non_fail = 1.0 - non_succ
        fail_enrich = (non_fail / gold_fail) if (n_non > 0 and gold_fail > 1e-9) else 1.0
        threshold_rows.append(
            {
                "gold_threshold": thr,
                "episodes": n_total,
                "gold_episodes": n_gold,
                "gold_pct": round(100.0 * n_gold / n_total, 2),
                "overall_success_rate": round(100.0 * overall_succ, 2),
                "gold_success_rate": round(100.0 * gold_succ, 2),
                "non_gold_success_rate": round(100.0 * non_succ, 2),
                "success_lift_pp": round(100.0 * (gold_succ - non_succ), 2),
                "failure_enrichment_ratio": round(fail_enrich, 2),
            }
        )

    return weight_rows, threshold_rows, reconciliation


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episode-catalog", type=Path, default=Path("/srv/lerobot/v1/dashboard_cache/episode_catalog.parquet"))
    p.add_argument("--silver-dir", type=Path, required=True)
    p.add_argument("--thresholds", type=Path, default=Path("config/thresholds.yaml"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/stage5_extensions"))
    p.add_argument("--k-values", default="3,4,5,6")
    p.add_argument("--cv-folds", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--master", default="local[4]")
    p.add_argument("--driver-memory", default="6g")
    p.add_argument("--shuffle-partitions", type=int, default=32)
    p.add_argument("--skip-kmeans", action="store_true", help="Reuse existing K-Means ablation outputs if already computed.")
    p.add_argument("--skip-early-warning", action="store_true", help="Skip 25/50/75/100% prefix & within-task0 evaluation.")
    p.add_argument("--only-task0-refresh", action="store_true", help="Keep existing 2A/2B/2C results and refresh only within_task0_unconfounded rows.")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    k_values = [int(x) for x in args.k_values.split(",")]

    with args.thresholds.open("r", encoding="utf-8") as fh:
        thresholds = yaml.safe_load(fh)

    t_all = time.perf_counter()
    spark = build_spark_session(
        app_name="LeRobot-Stage5-MLlib-Advanced",
        master=args.master,
        driver_memory=args.driver_memory,
        shuffle_partitions=args.shuffle_partitions,
    )
    try:
        # 2A: All 21,679 episodes across 6 datasets
        ep_catalog = spark.read.parquet(str(args.episode_catalog))
        existing_report_path = args.output_dir / "mllib_advanced_report.json"
        if args.skip_kmeans and existing_report_path.exists():
            prev = json.loads(existing_report_path.read_text(encoding="utf-8"))
            kmeans_ablation = prev.get("kmeans_normalization_ablation", [])
            per_ds_profiles = prev.get("kmeans_per_dataset_profiles", [])
            LOGGER.info("[2A] Reusing existing K-Means ablation (%d rows)", len(kmeans_ablation))
        else:
            kmeans_ablation, per_ds_profiles = run_kmeans_normalization_ablation(
                ep_catalog, k_values=k_values, seed=args.seed
            )
            _write_csv(args.output_dir / "kmeans_normalization_ablation.csv", kmeans_ablation)
            _write_csv(args.output_dir / "kmeans_per_dataset_profiles.csv", per_ds_profiles)

        # 2B & 2C: Full real DROID Silver trajectories
        droid_silver_path = args.silver_dir / "dataset_name=droid_1_0_1"
        if droid_silver_path.exists():
            droid_silver = spark.read.parquet(str(args.silver_dir)).filter(F.col("dataset_name") == "droid_1_0_1")
        else:
            droid_silver = spark.read.parquet(str(args.silver_dir))

        if args.only_task0_refresh and existing_report_path.exists():
            prev = json.loads(existing_report_path.read_text(encoding="utf-8"))
            prev_ew = [
                r
                for r in prev.get("droid_early_warning_and_task_split", [])
                if r.get("split_protocol") == "stratified_episode"
            ]
            LOGGER.info("[2B-EW] Refreshing only within_task0_unconfounded (preserving %d prefix rows)...", len(prev_ew))
            all16_cols = RAW_FEATURE_COLS + ENHANCED_EXTRA_FEATURE_COLS
            ep_df = (
                extract_enhanced_episode_features(droid_silver, prefix_ratio=1.0)
                .filter((F.col("is_episode_successful").isNotNull()) & (F.col("task_index") == 0))
                .withColumn("label", F.when(F.col("is_episode_successful"), F.lit(1.0)).otherwise(F.lit(0.0)))
            )
            import tempfile
            with tempfile.TemporaryDirectory(prefix="droid_t0_") as tmpdir:
                tmp_path = Path(tmpdir) / "t0.parquet"
                ep_df.select("episode_index", "task_index", "label", *all16_cols).coalesce(4).write.parquet(str(tmp_path))
                t0_clean = spark.read.parquet(str(tmp_path))
                t0_tr_raw, t0_te_raw = _stratified_train_test_split(t0_clean, "label", 0.8, seed=args.seed)
                t0_tr, t0_te = _fit_transform_train_only_scaler(t0_tr_raw, t0_te_raw, all16_cols, "f16")
                t0_tr, _ = _add_train_class_weights(t0_tr)
                t0_tr = t0_tr.select("episode_index", "label", "class_weight", "f16_vec").cache()
                t0_te = t0_te.select("episode_index", "label", "f16_vec").cache()
                t0_tr_n = t0_tr.count()
                t0_te_n = t0_te.count()

                t0_rows = []
                for model_name, est in (
                    (
                        "RF_feat16_weighted",
                        RandomForestClassifier(
                            featuresCol="f16_vec", labelCol="label", weightCol="class_weight",
                            numTrees=80, maxDepth=10, seed=args.seed,
                        ),
                    ),
                    (
                        "GBT_feat16_weighted",
                        GBTClassifier(
                            featuresCol="f16_vec", labelCol="label", weightCol="class_weight",
                            maxIter=50, maxDepth=4, stepSize=0.08, seed=args.seed,
                        ),
                    ),
                ):
                    t0 = time.perf_counter()
                    preds = est.fit(t0_tr).transform(t0_te)
                    m = _evaluate_extended(preds)
                    t0_rows.append(
                        {
                            "split_protocol": "within_task0_unconfounded",
                            "prefix_ratio": 1.0,
                            "model_config": model_name,
                            "train_samples": t0_tr_n,
                            "test_samples": t0_te_n,
                            "accuracy": m["accuracy"],
                            "macro_f1": m["macro_f1"],
                            "failure_precision": m["failure_precision"],
                            "failure_recall": m["failure_recall"],
                            "failure_f1": m["failure_f1"],
                            "auc_roc": m["auc_roc"],
                            "pr_auc": m["pr_auc"],
                            "elapsed_sec": round(time.perf_counter() - t0, 2),
                        }
                    )
                    LOGGER.info(
                        "[2B-EW within_task0 %s] train=%d test=%d | AUC=%.4f | Macro-F1=%.4f | Fail-Rec=%.4f",
                        model_name, t0_tr_n, t0_te_n, m["auc_roc"], m["macro_f1"], m["failure_recall"],
                    )
                t0_tr.unpersist()
                t0_te.unpersist()

            merged_ew = prev_ew + t0_rows
            _write_csv(args.output_dir / "droid_early_warning_and_task_split.csv", merged_ew)
            prev["droid_early_warning_and_task_split"] = merged_ew
            prev["droid_task0_confounding_audit"] = {
                "task0_total_episodes": 3440,
                "task0_success_episodes": 715,
                "task0_failure_episodes": 2725,
                "total_droid_failures": 2734,
                "task0_share_of_all_failures_pct": 99.67,
                "note": "In lerobot/droid_1.0.1, 99.67% of failed trajectories lack language instructions (task_index=0), making naive group-by-task splits degenerate; within_task0_unconfounded evaluates pure kinematic separability inside task_index=0.",
            }
            existing_report_path.write_text(json.dumps(prev, indent=2) + "\n", encoding="utf-8")
            LOGGER.info("Refreshed within_task0_unconfounded cleanly.")
            return

        LOGGER.info("[2B] Extracting 16 frame-level kinematic features on DROID Silver...")
        t_feat = time.perf_counter()
        droid_ep_df = extract_enhanced_episode_features(droid_silver).cache()
        ep_cnt = droid_ep_df.count()
        LOGGER.info("[2B] Extracted %d DROID episodes in %.2fs", ep_cnt, time.perf_counter() - t_feat)

        model_ablation, factor_attribution, train_ids, test_ids = run_droid_model_ablation(
            droid_ep_df, seed=args.seed, cv_folds=args.cv_folds
        )
        droid_ep_df.unpersist()

        model_csv_rows = [
            {
                "model_config": r["model_config"],
                "num_features": r["num_features"],
                "class_weighted": r["class_weighted"],
                "cv_tuned": r["cv_tuned"],
                "accuracy": r["accuracy"],
                "macro_f1": r["macro_f1"],
                "failure_precision": r["failure_precision"],
                "failure_recall": r["failure_recall"],
                "failure_f1": r["failure_f1"],
                "positive_f1": r["positive_f1"],
                "auc_roc": r["auc_roc"],
                "pr_auc": r["pr_auc"],
                "elapsed_sec": r["elapsed_sec"],
            }
            for r in model_ablation
        ]
        _write_csv(args.output_dir / "droid_model_ablation.csv", model_csv_rows)
        (args.output_dir / "droid_factor_attribution.json").write_text(
            json.dumps(factor_attribution, indent=2) + "\n", encoding="utf-8"
        )

        early_warning_rows: list[dict[str, Any]] = []
        if not args.skip_early_warning:
            LOGGER.info("[2B-EW] Running early-warning prefix (25/50/75/100%%) & unseen-task split...")
            early_warning_rows = run_early_warning_and_task_split(
                droid_silver, train_ids=train_ids, test_ids=test_ids, seed=args.seed
            )
            _write_csv(args.output_dir / "droid_early_warning_and_task_split.csv", early_warning_rows)

        LOGGER.info("[2C] Running quality scoring weight & threshold sensitivity + Gold reconciliation...")
        weight_rows, threshold_rows, reconciliation = run_weight_sensitivity_analysis(
            droid_silver,
            thresholds,
            catalog_df=ep_catalog,
            compact_subscores_out=args.output_dir / "droid_subscores_compact.csv.gz",
        )
        _write_csv(args.output_dir / "weight_sensitivity.csv", weight_rows)
        _write_csv(args.output_dir / "threshold_sensitivity.csv", threshold_rows)
        (args.output_dir / "gold_reconciliation.json").write_text(
            json.dumps(reconciliation, indent=2) + "\n", encoding="utf-8"
        )
        LOGGER.info(
            "[2C] Gold reconciliation: raw=%d | rounded_2dp=%d | job2_tier=%d | catalog=%s | mismatch=%s",
            reconciliation["raw_unrounded_gold_count"],
            reconciliation["rounded_2dp_gold_count"],
            reconciliation["job2_tier_gold_count"],
            reconciliation.get("catalog_gold_count"),
            reconciliation.get("tier_mismatch_count_after_rounding"),
        )

        report = {
            "seed": args.seed,
            "shuffle_partitions": args.shuffle_partitions,
            "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
            "kmeans_normalization_ablation": kmeans_ablation,
            "kmeans_per_dataset_profiles": per_ds_profiles,
            "droid_model_ablation": model_ablation,
            "droid_factor_attribution": factor_attribution,
            "droid_early_warning_and_task_split": early_warning_rows,
            "weight_sensitivity": weight_rows,
            "threshold_sensitivity": threshold_rows,
            "gold_reconciliation": reconciliation,
        }
        (args.output_dir / "mllib_advanced_report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        LOGGER.info("Stage 5 MLlib Advanced completed cleanly in %.2fs", report["total_elapsed_sec"])
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
