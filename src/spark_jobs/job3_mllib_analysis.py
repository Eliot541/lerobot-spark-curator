"""Spark Job 3: Spark MLlib Trajectory Behavior Clustering and Supervised Classification.

Performs:
1. Feature engineering (log1p scaling for heavy-tailed kinematics + VectorAssembler + StandardScaler)
   over the 8 episode-level features from Gold `episode_quality`.
2. Unsupervised K-Means sweep over K in {3, 4, 5, 6} with Silhouette Score selection,
   2D PCA projection for dashboard visualization, and cluster semantic profiling.
3. Supervised classification comparing Logistic Regression vs Random Forest on:
   - Task A: Quality anomaly detection (`quality_tier != 'Gold'`, all datasets)
   - Task B: Real-world episode success prediction (`is_episode_successful`, DROID labeled subset)
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path
from typing import Any

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    ClusteringEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.ml.feature import PCA, StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.spark_jobs.spark_session import build_spark_session

LOGGER = logging.getLogger(__name__)

RAW_FEATURE_COLS = [
    "ep_len",
    "mean_speed",
    "std_speed",
    "p95_jerk",
    "idle_ratio",
    "spike_ratio",
    "path_length",
    "bbox_volume",
]

LOG_TRANSFORM_COLS = {
    "ep_len",
    "mean_speed",
    "std_speed",
    "p95_jerk",
    "path_length",
    "bbox_volume",
}


def prepare_ml_features(ep_df: DataFrame) -> tuple[DataFrame, list[str]]:
    """Build log1p-stabilized numeric columns and assemble + standardize feature vectors."""
    df = ep_df
    model_cols: list[str] = []
    for col_name in RAW_FEATURE_COLS:
        clean_col = F.coalesce(F.col(col_name).cast("double"), F.lit(0.0))
        if col_name in LOG_TRANSFORM_COLS:
            feat_name = f"feat_log_{col_name}"
            df = df.withColumn(feat_name, F.log1p(F.greatest(clean_col, F.lit(0.0))))
        else:
            feat_name = f"feat_{col_name}"
            df = df.withColumn(feat_name, F.greatest(clean_col, F.lit(0.0)))
        model_cols.append(feat_name)

    assembler = VectorAssembler(inputCols=model_cols, outputCol="raw_features", handleInvalid="skip")
    scaler = StandardScaler(
        inputCol="raw_features",
        outputCol="scaled_features",
        withMean=True,
        withStd=True,
    )
    pca = PCA(k=2, inputCol="scaled_features", outputCol="pca_features")
    pipeline = Pipeline(stages=[assembler, scaler, pca])
    feat_df = pipeline.fit(df).transform(df)
    feat_df = (
        feat_df.withColumn("_pca_arr", vector_to_array("pca_features"))
        .withColumn("pca_x", F.round(F.col("_pca_arr").getItem(0), 4))
        .withColumn("pca_y", F.round(F.col("_pca_arr").getItem(1), 4))
        .drop("_pca_arr")
    )
    return feat_df, model_cols


def _label_cluster_semantics(profiles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Assign human-interpretable physical behavior tags to K-Means clusters."""
    if not profiles:
        return profiles

    max_idle_cid = max(profiles, key=lambda p: p["mean_idle_ratio"])["cluster_id"]
    max_jerk_cid = max(profiles, key=lambda p: p["mean_p95_jerk"])["cluster_id"]
    min_len_cid = min(profiles, key=lambda p: p["mean_ep_len"])["cluster_id"]
    max_score_cid = max(profiles, key=lambda p: p["mean_quality_score"])["cluster_id"]

    used_labels: set[str] = set()
    for prof in sorted(profiles, key=lambda p: -p["episode_count"]):
        cid = prof["cluster_id"]
        if cid == max_idle_cid and prof["mean_idle_ratio"] >= 0.08 and "High-Idle Hesitation" not in used_labels:
            label = "High-Idle Hesitation"
        elif cid == max_jerk_cid and "High-Jerk Dynamic Motion" not in used_labels:
            label = "High-Jerk Dynamic Motion"
        elif cid == min_len_cid and "Short / Compact Trajectory" not in used_labels:
            label = "Short / Compact Trajectory"
        elif cid == max_score_cid and "Standard Smooth Manipulation" not in used_labels:
            label = "Standard Smooth Manipulation"
        else:
            label = f"Mixed Behavior Cluster {cid}"
        used_labels.add(label)
        prof["semantic_label"] = label
    return sorted(profiles, key=lambda p: p["cluster_id"])


def run_kmeans_sweep(
    feat_df: DataFrame,
    k_values: list[int],
    seed: int = 42,
) -> tuple[DataFrame, list[dict[str, Any]], list[dict[str, Any]], int]:
    """Sweep K-Means over candidate K values, pick best Silhouette K, and profile clusters."""
    evaluator = ClusteringEvaluator(
        predictionCol="cluster_id",
        featuresCol="scaled_features",
        metricName="silhouette",
        distanceMeasure="squaredEuclidean",
    )

    sweep_results: list[dict[str, Any]] = []
    best_k = k_values[0]
    best_sil = float("-inf")
    best_pred_df: DataFrame | None = None

    for k in k_values:
        t0 = time.perf_counter()
        km = KMeans(k=k, seed=seed, featuresCol="scaled_features", predictionCol="cluster_id", maxIter=30)
        model = km.fit(feat_df)
        pred_df = model.transform(feat_df)
        sil = float(evaluator.evaluate(pred_df))
        wssse = float(model.summary.trainingCost)
        sizes = [int(s) for s in model.summary.clusterSizes]
        elapsed = round(time.perf_counter() - t0, 2)
        sweep_results.append(
            {
                "k": k,
                "silhouette_score": round(sil, 4),
                "training_cost_wssse": round(wssse, 2),
                "cluster_sizes": sizes,
                "elapsed_sec": elapsed,
            }
        )
        LOGGER.info("[KMEANS] K=%d | silhouette=%.4f | wssse=%.1f | sizes=%s | %.2fs", k, sil, wssse, sizes, elapsed)
        if sil > best_sil:
            best_sil = sil
            best_k = k
            best_pred_df = pred_df

    assert best_pred_df is not None
    total_eps = best_pred_df.count()

    # Compute cluster profiles + dominant dataset per cluster
    ds_counts = (
        best_pred_df.groupBy("cluster_id", "dataset_name")
        .agg(F.count("*").alias("_cnt"))
    )
    dominant_ds_map: dict[int, str] = {}
    for row in ds_counts.orderBy("cluster_id", F.desc("_cnt")).collect():
        cid = int(row["cluster_id"])
        if cid not in dominant_ds_map:
            dominant_ds_map[cid] = str(row["dataset_name"])

    raw_profiles = (
        best_pred_df.groupBy("cluster_id")
        .agg(
            F.count("*").alias("episode_count"),
            F.round(F.mean("ep_len"), 1).alias("mean_ep_len"),
            F.round(F.mean("mean_speed"), 4).alias("mean_speed"),
            F.round(F.mean("p95_jerk"), 2).alias("mean_p95_jerk"),
            F.round(F.mean("idle_ratio"), 4).alias("mean_idle_ratio"),
            F.round(F.mean("spike_ratio"), 4).alias("mean_spike_ratio"),
            F.round(F.mean("path_length"), 3).alias("mean_path_length"),
            F.round(F.mean("quality_score"), 2).alias("mean_quality_score"),
            F.round(
                F.sum(F.when(F.col("quality_tier") == "Gold", 1).otherwise(0)) * 100.0 / F.count("*"),
                2,
            ).alias("gold_pct"),
        )
        .orderBy("cluster_id")
        .collect()
    )

    profiles = []
    for row in raw_profiles:
        d = row.asDict()
        d["cluster_id"] = int(d["cluster_id"])
        d["episode_count"] = int(d["episode_count"])
        d["episode_pct"] = round(d["episode_count"] * 100.0 / max(total_eps, 1), 2)
        d["dominant_dataset"] = dominant_ds_map.get(d["cluster_id"], "unknown")
        profiles.append(d)

    profiles = _label_cluster_semantics(profiles)
    label_map_expr = F.create_map(*[x for p in profiles for x in (F.lit(p["cluster_id"]), F.lit(p["semantic_label"]))])
    best_pred_df = best_pred_df.withColumn("cluster_label", label_map_expr[F.col("cluster_id")])
    return best_pred_df, sweep_results, profiles, best_k


def _stratified_train_test_split(df: DataFrame, label_col: str, train_ratio: float, seed: int) -> tuple[DataFrame, DataFrame]:
    """Deterministic per-class split preserving positive/negative class proportions."""
    pos_train, pos_test = df.filter(F.col(label_col) == 1.0).randomSplit([train_ratio, 1.0 - train_ratio], seed=seed)
    neg_train, neg_test = df.filter(F.col(label_col) == 0.0).randomSplit([train_ratio, 1.0 - train_ratio], seed=seed + 1)
    return pos_train.unionByName(neg_train), pos_test.unionByName(neg_test)


def _evaluate_binary_classifier(pred_df: DataFrame, label_col: str = "label") -> dict[str, Any]:
    acc_eval = MulticlassClassificationEvaluator(labelCol=label_col, predictionCol="prediction", metricName="accuracy")
    f1_eval = MulticlassClassificationEvaluator(labelCol=label_col, predictionCol="prediction", metricName="f1")
    auc_eval = BinaryClassificationEvaluator(labelCol=label_col, rawPredictionCol="rawPrediction", metricName="areaUnderROC")

    accuracy = float(acc_eval.evaluate(pred_df))
    weighted_f1 = float(f1_eval.evaluate(pred_df))

    # Compute exact confusion matrix and macro-F1
    cm_rows = pred_df.groupBy(label_col, "prediction").count().collect()
    counts = {(int(r[label_col]), int(r["prediction"])): int(r["count"]) for r in cm_rows}
    tn = counts.get((0, 0), 0)
    fp = counts.get((0, 1), 0)
    fn = counts.get((1, 0), 0)
    tp = counts.get((1, 1), 0)

    def _f1(t_pos: int, f_pos: int, f_neg: int) -> float:
        denom = 2 * t_pos + f_pos + f_neg
        return (2.0 * t_pos / denom) if denom > 0 else 0.0

    f1_pos = _f1(tp, fp, fn)
    f1_neg = _f1(tn, fn, fp)
    macro_f1 = 0.5 * (f1_pos + f1_neg)
    precision_pos = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall_pos = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    # AUC requires both classes present in test split
    auc = float(auc_eval.evaluate(pred_df)) if (tp + fn > 0 and tn + fp > 0) else 0.0

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "positive_precision": round(precision_pos, 4),
        "positive_recall": round(recall_pos, 4),
        "positive_f1": round(f1_pos, 4),
        "auc_roc": round(auc, 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def run_classification_benchmark(
    feat_df: DataFrame,
    task_name: str,
    label_expr: F.Column,
    feature_names: list[str],
    seed: int = 42,
) -> tuple[list[dict[str, Any]], DataFrame | None]:
    """Compare LogisticRegression vs RandomForestClassifier on a binary episode classification task."""
    labeled = feat_df.withColumn("label", label_expr.cast("double")).filter(F.col("label").isNotNull())
    total_n = labeled.count()
    pos_n = labeled.filter(F.col("label") == 1.0).count()
    neg_n = total_n - pos_n
    if pos_n < 5 or neg_n < 5:
        LOGGER.warning("[CLASSIFY:%s] Skipped: insufficient class counts (pos=%d, neg=%d).", task_name, pos_n, neg_n)
        return [], None

    train_df, test_df = _stratified_train_test_split(labeled, "label", train_ratio=0.8, seed=seed)
    train_df = train_df.cache()
    test_df = test_df.cache()
    train_n = train_df.count()
    test_n = test_df.count()

    # Add inverse-frequency class weights for imbalanced binary tasks
    w_pos = float(total_n) / (2.0 * max(pos_n, 1))
    w_neg = float(total_n) / (2.0 * max(neg_n, 1))
    train_w = train_df.withColumn(
        "class_weight",
        F.when(F.col("label") == 1.0, F.lit(w_pos)).otherwise(F.lit(w_neg)),
    )

    models = [
        (
            "LogisticRegression",
            LogisticRegression(
                featuresCol="scaled_features",
                labelCol="label",
                weightCol="class_weight",
                maxIter=50,
                regParam=0.01,
            ),
        ),
        (
            "RandomForest",
            RandomForestClassifier(
                featuresCol="scaled_features",
                labelCol="label",
                weightCol="class_weight",
                numTrees=50,
                maxDepth=8,
                seed=seed,
            ),
        ),
    ]

    metrics_list: list[dict[str, Any]] = []
    best_pred_df: DataFrame | None = None
    best_macro_f1 = -1.0

    for model_name, estimator in models:
        t0 = time.perf_counter()
        fitted = estimator.fit(train_w)
        preds = fitted.transform(test_df)
        eval_metrics = _evaluate_binary_classifier(preds, label_col="label")
        elapsed = round(time.perf_counter() - t0, 2)

        feat_imp: dict[str, float] = {}
        if hasattr(fitted, "featureImportances"):
            imp_vec = fitted.featureImportances.toArray().tolist()
            feat_imp = {name: round(float(val), 4) for name, val in zip(feature_names, imp_vec)}

        record = {
            "task": task_name,
            "model": model_name,
            "total_samples": int(total_n),
            "positive_samples": int(pos_n),
            "negative_samples": int(neg_n),
            "train_samples": int(train_n),
            "test_samples": int(test_n),
            **eval_metrics,
            "feature_importances": feat_imp,
            "elapsed_sec": elapsed,
        }
        metrics_list.append(record)
        LOGGER.info(
            "[CLASSIFY:%s] %-18s | acc=%.4f | macro_f1=%.4f | auc=%.4f | cm=%s | %.2fs",
            task_name,
            model_name,
            record["accuracy"],
            record["macro_f1"],
            record["auc_roc"],
            record["confusion_matrix"],
            elapsed,
        )
        if record["macro_f1"] > best_macro_f1:
            best_macro_f1 = record["macro_f1"]
            best_pred_df = preds.select(
                F.lit(task_name).alias("task"),
                F.lit(model_name).alias("model"),
                "dataset_name",
                "episode_index",
                "quality_tier",
                "quality_score",
                F.col("label").cast("int").alias("label"),
                F.col("prediction").cast("int").alias("prediction"),
            )

    train_df.unpersist()
    test_df.unpersist()
    return metrics_list, best_pred_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Spark Job 3: MLlib K-Means & Classification.")
    parser.add_argument("--gold-dir", type=Path, default=Path("data/gold"))
    parser.add_argument("--report-out", type=Path, default=Path("outputs/mllib_report.json"))
    parser.add_argument("--k-values", type=str, default="3,4,5,6")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--driver-memory", type=str, default="8g")
    parser.add_argument("--shuffle-partitions", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    k_values = [int(x.strip()) for x in args.k_values.split(",") if x.strip()]

    spark = build_spark_session(
        app_name="job3-mllib-analysis",
        driver_memory=args.driver_memory,
        shuffle_partitions=args.shuffle_partitions,
    )
    t0 = time.perf_counter()
    try:
        ep_df = spark.read.parquet(str(args.gold_dir / "episode_quality"))
        feat_df, model_cols = prepare_ml_features(ep_df)
        feat_df = feat_df.cache()

        # 1. Unsupervised K-Means sweep + PCA projection
        clustered_df, k_sweep, cluster_profiles, best_k = run_kmeans_sweep(
            feat_df=feat_df, k_values=k_values, seed=args.seed
        )

        clusters_out = args.gold_dir / "mllib_clusters"
        (
            clustered_df.select(
                "dataset_name",
                "episode_index",
                "task_index",
                "task_desc",
                "ep_len",
                "mean_speed",
                "std_speed",
                "p95_jerk",
                "idle_ratio",
                "spike_ratio",
                "path_length",
                "bbox_volume",
                "quality_score",
                "quality_tier",
                "primary_issue",
                "is_episode_successful",
                "cluster_id",
                "cluster_label",
                "pca_x",
                "pca_y",
            )
            .repartition("dataset_name")
            .write.mode("overwrite")
            .partitionBy("dataset_name")
            .option("compression", "snappy")
            .parquet(str(clusters_out))
        )

        # 2. Supervised Task A: Non-Gold quality anomaly classification (all datasets)
        task_a_metrics, pred_a = run_classification_benchmark(
            feat_df=feat_df,
            task_name="quality_anomaly_non_gold",
            label_expr=F.when(F.col("quality_tier") != F.lit("Gold"), F.lit(1.0)).otherwise(F.lit(0.0)),
            feature_names=RAW_FEATURE_COLS,
            seed=args.seed,
        )

        # 3. Supervised Task B: Real-world episode success prediction on DROID ground-truth labels
        droid_df = feat_df.filter(
            (F.col("dataset_name") == F.lit("droid_1_0_1")) & F.col("is_episode_successful").isNotNull()
        )
        task_b_metrics, pred_b = run_classification_benchmark(
            feat_df=droid_df,
            task_name="droid_episode_success",
            label_expr=F.when(F.col("is_episode_successful") == F.lit(True), F.lit(1.0)).otherwise(F.lit(0.0)),
            feature_names=RAW_FEATURE_COLS,
            seed=args.seed,
        )

        preds_out = args.gold_dir / "mllib_predictions"
        pred_frames = [p for p in (pred_a, pred_b) if p is not None]
        if pred_frames:
            combined_preds = pred_frames[0]
            for extra in pred_frames[1:]:
                combined_preds = combined_preds.unionByName(extra)
            combined_preds.coalesce(1).write.mode("overwrite").parquet(str(preds_out))

        feat_df.unpersist()
    finally:
        spark.stop()

    elapsed = round(time.perf_counter() - t0, 2)
    all_cls_metrics = task_a_metrics + task_b_metrics
    report = {
        "seed": args.seed,
        "feature_columns": RAW_FEATURE_COLS,
        "kmeans_best_k": best_k,
        "kmeans_sweep": k_sweep,
        "cluster_profiles": cluster_profiles,
        "classification_results": all_cls_metrics,
        "elapsed_sec": elapsed,
    }

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export flat CSV tables for dashboard & report charts
    out_dir = args.report_out.parent
    with (out_dir / "mllib_kmeans_k_sweep.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["k", "silhouette_score", "training_cost_wssse", "elapsed_sec"])
        w.writeheader()
        for r in k_sweep:
            w.writerow({k: r[k] for k in ["k", "silhouette_score", "training_cost_wssse", "elapsed_sec"]})

    if cluster_profiles:
        with (out_dir / "mllib_cluster_profiles.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(cluster_profiles[0].keys()))
            w.writeheader()
            w.writerows(cluster_profiles)

    if all_cls_metrics:
        flat_fields = [
            "task",
            "model",
            "total_samples",
            "positive_samples",
            "test_samples",
            "accuracy",
            "macro_f1",
            "weighted_f1",
            "positive_precision",
            "positive_recall",
            "positive_f1",
            "auc_roc",
            "tn",
            "fp",
            "fn",
            "tp",
            "elapsed_sec",
        ]
        with (out_dir / "mllib_classification_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=flat_fields)
            w.writeheader()
            for r in all_cls_metrics:
                cm = r["confusion_matrix"]
                row = {k: r[k] for k in flat_fields if k in r}
                row.update({"tn": cm["tn"], "fp": cm["fp"], "fn": cm["fn"], "tp": cm["tp"]})
                w.writerow(row)

    LOGGER.info("Job 3 complete in %.2fs. Best K=%d. Report saved to %s", elapsed, best_k, args.report_out)


if __name__ == "__main__":
    main()
