"""Spark Job 1: Bronze -> Silver ETL, Cleaning Funnel, and Native Window Kinematics.

All cleaning filters and kinematic computations (L2 action step, 3D end-effector
displacement, speed, acceleration, jerk, idle/spike flags) are implemented using
pure Spark SQL / DataFrame expressions without Python UDFs.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import yaml
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, StringType, StructField, StructType

from src.ingest.datasets import select_dataset_names
from src.spark_jobs.spark_session import build_spark_session

LOGGER = logging.getLogger(__name__)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_task_descriptions(meta_dir: Path) -> list[tuple[int, str]]:
    """Load (task_index, task_desc) pairs from LeRobot v3.0 tasks.parquet or legacy tasks.jsonl."""
    tasks_pq = meta_dir / "tasks.parquet"
    if tasks_pq.exists():
        df = pq.read_table(tasks_pq).to_pandas()
        pairs: dict[int, str] = {}
        if "task" in df.columns and "task_index" in df.columns:
            for idx_val, desc in zip(df["task_index"].tolist(), df["task"].tolist()):
                pairs[int(idx_val)] = str(desc)
        elif "task_index" in df.columns:
            for desc, idx_val in zip(df.index.tolist(), df["task_index"].tolist()):
                pairs[int(idx_val)] = str(desc)
        else:
            col_name = df.columns[0]
            for i, desc in enumerate(df[col_name].tolist()):
                pairs[int(i)] = str(desc)
        return sorted(pairs.items())

    tasks_jsonl = meta_dir / "tasks.jsonl"
    if tasks_jsonl.exists():
        pairs = {}
        with tasks_jsonl.open("r", encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                idx_val = int(row.get("task_index", i))
                pairs[idx_val] = str(row.get("task", f"task_{idx_val}"))
        return sorted(pairs.items())

    return []


def _is_finite_double(col: F.Column) -> F.Column:
    return col.isNotNull() & (~F.isnan(col)) & (col != F.lit(float("inf"))) & (col != F.lit(float("-inf")))


def _is_valid_double_array(col_name: str) -> F.Column:
    arr = F.col(col_name)
    return (
        arr.isNotNull()
        & (F.size(arr) > 0)
        & F.forall(
            arr,
            lambda x: x.isNotNull()
            & (~F.isnan(x))
            & (x != F.lit(float("inf")))
            & (x != F.lit(float("-inf"))),
        )
    )


def standardize_bronze_df(
    spark: SparkSession,
    raw_df: DataFrame,
    dataset_name: str,
    spec: dict[str, Any],
    task_pairs: list[tuple[int, str]],
) -> DataFrame:
    """Project a Bronze LeRobot DataFrame onto the unified Silver logical schema."""
    cols = spec["columns"]
    ee_col = F.col(f"`{cols['ee_pos_col']}`")
    ix, iy, iz = cols["ee_pos_indices"]

    ee_x_expr = ee_col.getItem(int(ix)).cast("double")
    ee_y_expr = ee_col.getItem(int(iy)).cast("double")
    ee_z_expr = ee_col.getItem(int(iz)).cast("double") if iz is not None else F.lit(0.0)

    if cols.get("gripper_col") is not None:
        g_col = F.col(f"`{cols['gripper_col']}`")
        g_idx = cols.get("gripper_index")
        gripper_expr = g_col.getItem(int(g_idx)).cast("double") if g_idx is not None else g_col.cast("double")
    else:
        gripper_expr = F.lit(0.0)

    if cols.get("success_col") is not None and cols["success_col"] in raw_df.columns:
        success_expr = F.col(f"`{cols['success_col']}`").cast("boolean")
    else:
        success_expr = F.lit(None).cast("boolean")

    action_expr = F.transform(F.col(f"`{cols['action_col']}`"), lambda x: x.cast("double"))
    state_expr = F.transform(F.col(f"`{cols['state_col']}`"), lambda x: x.cast("double"))

    base = raw_df.select(
        F.lit(dataset_name).alias("dataset_name"),
        F.col("episode_index").cast("int").alias("episode_index"),
        F.col("frame_index").cast("int").alias("frame_index"),
        F.col("task_index").cast("int").alias("task_index"),
        F.col("timestamp").cast("double").alias("timestamp"),
        F.lit(float(spec["fps"])).alias("fps"),
        ee_x_expr.alias("ee_x"),
        ee_y_expr.alias("ee_y"),
        ee_z_expr.alias("ee_z"),
        gripper_expr.alias("gripper"),
        action_expr.alias("action_vec"),
        state_expr.alias("state_vec"),
        success_expr.alias("is_episode_successful"),
    )

    if task_pairs:
        task_schema = StructType(
            [
                StructField("task_index", IntegerType(), False),
                StructField("task_desc", StringType(), False),
            ]
        )
        task_df = spark.createDataFrame(task_pairs, schema=task_schema)
        base = base.join(F.broadcast(task_df), on="task_index", how="left")
        base = base.withColumn(
            "task_desc",
            F.coalesce(F.col("task_desc"), F.concat(F.lit("task_"), F.col("task_index").cast("string"))),
        )
    else:
        base = base.withColumn("task_desc", F.concat(F.lit("task_"), F.col("task_index").cast("string")))

    return base.select(
        "dataset_name",
        "episode_index",
        "frame_index",
        "task_index",
        "task_desc",
        "timestamp",
        "fps",
        "ee_x",
        "ee_y",
        "ee_z",
        "gripper",
        "action_vec",
        "state_vec",
        "is_episode_successful",
    )


def clean_and_compute_kinematics(
    std_df: DataFrame,
    thresholds: dict[str, Any],
) -> tuple[DataFrame, dict[str, Any]]:
    """Apply integrity/dedup cleaning, temporal checks, and pure-Spark window kinematics."""
    clean_cfg = thresholds["cleaning"]
    kin_cfg = thresholds["kinematics"]

    min_ep_frames = int(clean_cfg["min_episode_frames"])
    max_len_q = float(clean_cfg["max_episode_length_quantile"])
    max_dt_mult = float(clean_cfg["max_dt_fps_multiplier"])
    idle_eps = float(kin_cfg["idle_action_delta_eps"])
    jerk_q = float(kin_cfg["jerk_quantile_prob"])
    spike_mult = float(kin_cfg["jerk_spike_multiplier"])

    raw_rows = std_df.count()

    # 1. Integrity cleaning: drop null/NaN/Inf/empty vectors or invalid coordinates/timestamps
    integrity_cond = (
        F.col("episode_index").isNotNull()
        & F.col("frame_index").isNotNull()
        & _is_finite_double(F.col("timestamp"))
        & _is_finite_double(F.col("ee_x"))
        & _is_finite_double(F.col("ee_y"))
        & _is_finite_double(F.col("ee_z"))
        & _is_finite_double(F.col("gripper"))
        & _is_valid_double_array("action_vec")
        & _is_valid_double_array("state_vec")
    )
    valid_df = std_df.filter(integrity_cond)
    after_integrity_rows = valid_df.count()

    # 2. Deduplication by (dataset_name, episode_index, frame_index)
    dedup_df = valid_df.dropDuplicates(["dataset_name", "episode_index", "frame_index"])
    after_dedup_rows = dedup_df.count()

    # 3. Windowed temporal checks and pure-Spark kinematics (zero Python UDFs)
    w_ep = Window.partitionBy("dataset_name", "episode_index").orderBy("frame_index")

    with_lags = (
        dedup_df.withColumn("_prev_ts", F.lag("timestamp", 1).over(w_ep))
        .withColumn("_prev_action", F.lag("action_vec", 1).over(w_ep))
        .withColumn("_prev_ee_x", F.lag("ee_x", 1).over(w_ep))
        .withColumn("_prev_ee_y", F.lag("ee_y", 1).over(w_ep))
        .withColumn("_prev_ee_z", F.lag("ee_z", 1).over(w_ep))
    )

    dt_raw = F.col("timestamp") - F.col("_prev_ts")
    max_dt = F.lit(max_dt_mult) / F.col("fps")
    nominal_dt = F.lit(1.0) / F.col("fps")

    action_delta_expr = F.when(
        F.col("_prev_action").isNotNull() & (F.size("action_vec") == F.size("_prev_action")),
        F.sqrt(
            F.aggregate(
                F.arrays_zip("action_vec", "_prev_action"),
                F.lit(0.0),
                lambda acc, pair: acc
                + F.pow(pair.getField("action_vec") - pair.getField("_prev_action"), F.lit(2.0)),
            )
        ),
    ).otherwise(F.lit(0.0))

    ee_dist_expr = F.when(
        F.col("_prev_ee_x").isNotNull(),
        F.sqrt(
            F.pow(F.col("ee_x") - F.col("_prev_ee_x"), F.lit(2.0))
            + F.pow(F.col("ee_y") - F.col("_prev_ee_y"), F.lit(2.0))
            + F.pow(F.col("ee_z") - F.col("_prev_ee_z"), F.lit(2.0))
        ),
    ).otherwise(F.lit(0.0))

    kin_df = (
        with_lags.withColumn("dt", dt_raw)
        .withColumn(
            "is_time_break",
            F.when(
                F.col("_prev_ts").isNotNull() & ((dt_raw <= 0.0) | (dt_raw > max_dt)),
                F.lit(1),
            ).otherwise(F.lit(0)),
        )
        .withColumn(
            "_dt_safe",
            F.when(F.col("_prev_ts").isNull(), F.lit(None).cast("double"))
            .when((dt_raw > 0.0) & (dt_raw <= max_dt), dt_raw)
            .otherwise(nominal_dt),
        )
        .withColumn("action_delta_l2", action_delta_expr)
        .withColumn("ee_step_dist", ee_dist_expr)
        .withColumn(
            "speed",
            F.when(F.col("_dt_safe").isNotNull(), F.col("action_delta_l2") / F.col("_dt_safe")).otherwise(F.lit(0.0)),
        )
        .withColumn("_prev_speed", F.lag("speed", 1).over(w_ep))
        .withColumn(
            "accel",
            F.when(
                F.col("_prev_speed").isNotNull() & F.col("_dt_safe").isNotNull(),
                F.abs(F.col("speed") - F.col("_prev_speed")) / F.col("_dt_safe"),
            ).otherwise(F.lit(0.0)),
        )
        .withColumn("_prev_accel", F.lag("accel", 1).over(w_ep))
        .withColumn(
            "jerk",
            F.when(
                F.col("_prev_accel").isNotNull() & F.col("_dt_safe").isNotNull(),
                F.abs(F.col("accel") - F.col("_prev_accel")) / F.col("_dt_safe"),
            ).otherwise(F.lit(0.0)),
        )
        .withColumn(
            "is_idle",
            F.when(
                F.col("_prev_action").isNotNull() & (F.col("action_delta_l2") < F.lit(idle_eps)),
                F.lit(1),
            ).otherwise(F.lit(0)),
        )
    )

    # 4. Adaptive per-task Jerk Q99 spike threshold (with dataset-level fallback for sparse tasks)
    ds_jerk_stats = kin_df.groupBy("dataset_name").agg(
        F.percentile_approx("jerk", jerk_q, 1000).alias("_ds_jerk_q99")
    )
    task_jerk_stats = kin_df.groupBy("dataset_name", "task_index").agg(
        F.count("*").alias("_task_frame_cnt"),
        F.percentile_approx("jerk", jerk_q, 1000).alias("_task_jerk_q99"),
    )

    # 5. Episode length flags (short < min_ep_frames, long > task P99 length with dataset fallback)
    ep_lengths = kin_df.groupBy("dataset_name", "episode_index", "task_index").agg(
        F.count("*").alias("ep_len")
    )
    ds_len_stats = ep_lengths.groupBy("dataset_name").agg(
        F.percentile_approx("ep_len", max_len_q, 1000).alias("_ds_p99_len")
    )
    task_len_stats = ep_lengths.groupBy("dataset_name", "task_index").agg(
        F.count("*").alias("_task_ep_cnt"),
        F.percentile_approx("ep_len", max_len_q, 1000).alias("_task_p99_len"),
    )
    ep_flags = (
        ep_lengths.join(F.broadcast(ds_len_stats), on="dataset_name", how="left")
        .join(F.broadcast(task_len_stats), on=["dataset_name", "task_index"], how="left")
        .withColumn(
            "_eff_p99_len",
            F.when(F.col("_task_ep_cnt") >= 5, F.col("_task_p99_len")).otherwise(F.col("_ds_p99_len")),
        )
        .select(
            "dataset_name",
            "episode_index",
            F.when(F.col("ep_len") < F.lit(min_ep_frames), F.lit(1)).otherwise(F.lit(0)).alias("is_short_episode"),
            F.when(F.col("ep_len") > F.col("_eff_p99_len"), F.lit(1)).otherwise(F.lit(0)).alias("is_long_episode"),
        )
    )

    silver_df = (
        kin_df.join(F.broadcast(ds_jerk_stats), on="dataset_name", how="left")
        .join(F.broadcast(task_jerk_stats), on=["dataset_name", "task_index"], how="left")
        .withColumn(
            "task_jerk_q99",
            F.when(F.col("_task_frame_cnt") >= 30, F.col("_task_jerk_q99")).otherwise(F.col("_ds_jerk_q99")),
        )
        .withColumn(
            "is_spike",
            F.when(
                (F.col("task_jerk_q99") > 0.0) & (F.col("jerk") > F.lit(spike_mult) * F.col("task_jerk_q99")),
                F.lit(1),
            ).otherwise(F.lit(0)),
        )
        .join(F.broadcast(ep_flags), on=["dataset_name", "episode_index"], how="left")
        .select(
            "dataset_name",
            "episode_index",
            "frame_index",
            "task_index",
            "task_desc",
            "timestamp",
            "fps",
            "ee_x",
            "ee_y",
            "ee_z",
            "gripper",
            "action_vec",
            "state_vec",
            "is_episode_successful",
            "dt",
            "action_delta_l2",
            "ee_step_dist",
            "speed",
            "accel",
            "jerk",
            "task_jerk_q99",
            "is_time_break",
            "is_idle",
            "is_spike",
            "is_short_episode",
            "is_long_episode",
        )
    )

    funnel_stats = {
        "raw_frames": int(raw_rows),
        "after_integrity_frames": int(after_integrity_rows),
        "dropped_corrupt_frames": int(raw_rows - after_integrity_rows),
        "after_dedup_frames": int(after_dedup_rows),
        "dropped_duplicate_frames": int(after_integrity_rows - after_dedup_rows),
    }
    return silver_df, funnel_stats


def run_etl_for_dataset(
    spark: SparkSession,
    dataset_name: str,
    spec: dict[str, Any],
    thresholds: dict[str, Any],
    raw_dir: Path,
    silver_dir: Path,
) -> dict[str, Any]:
    """Run Bronze -> Silver ETL for a single dataset and write Hive-partitioned Parquet."""
    t0 = time.perf_counter()
    ds_raw_dir = raw_dir / dataset_name
    parquet_glob = str(ds_raw_dir / "data" / "**" / "*.parquet")
    task_pairs = load_task_descriptions(ds_raw_dir / "meta")

    raw_df = spark.read.parquet(parquet_glob)
    std_df = standardize_bronze_df(spark, raw_df, dataset_name, spec, task_pairs)
    silver_df, funnel = clean_and_compute_kinematics(std_df, thresholds)

    # Write directly to Hive partition path `dataset_name=<name>` to bound per-dataset memory
    out_partition = silver_dir / f"dataset_name={dataset_name}"
    (
        silver_df.drop("dataset_name")
        .sortWithinPartitions("episode_index", "frame_index")
        .write.mode("overwrite")
        .option("compression", "snappy")
        .parquet(str(out_partition))
    )

    # Read back written partition to collect exact post-write Silver metrics
    written = spark.read.parquet(str(out_partition))
    metrics = written.agg(
        F.count("*").alias("silver_frames"),
        F.countDistinct("episode_index").alias("silver_episodes"),
        F.countDistinct("task_index").alias("silver_tasks"),
        F.sum("is_time_break").alias("time_break_frames"),
        F.sum("is_idle").alias("idle_frames"),
        F.sum("is_spike").alias("spike_frames"),
        F.mean("speed").alias("mean_speed"),
        F.mean("jerk").alias("mean_jerk"),
    ).collect()[0]

    ep_anomaly = (
        written.groupBy("episode_index")
        .agg(
            F.max("is_short_episode").alias("is_short"),
            F.max("is_long_episode").alias("is_long"),
        )
        .agg(
            F.sum("is_short").alias("short_episodes"),
            F.sum("is_long").alias("long_episodes"),
        )
        .collect()[0]
    )

    elapsed = round(time.perf_counter() - t0, 2)
    result = {
        "dataset_name": dataset_name,
        "fps": spec["fps"],
        **funnel,
        "silver_frames": int(metrics["silver_frames"]),
        "silver_episodes": int(metrics["silver_episodes"]),
        "silver_tasks": int(metrics["silver_tasks"]),
        "time_break_frames": int(metrics["time_break_frames"] or 0),
        "idle_frames": int(metrics["idle_frames"] or 0),
        "idle_ratio": round(float(metrics["idle_frames"] or 0) / max(int(metrics["silver_frames"]), 1), 4),
        "spike_frames": int(metrics["spike_frames"] or 0),
        "spike_ratio": round(float(metrics["spike_frames"] or 0) / max(int(metrics["silver_frames"]), 1), 4),
        "short_episodes": int(ep_anomaly["short_episodes"] or 0),
        "long_episodes": int(ep_anomaly["long_episodes"] or 0),
        "mean_speed": round(float(metrics["mean_speed"] or 0.0), 4),
        "mean_jerk": round(float(metrics["mean_jerk"] or 0.0), 4),
        "elapsed_sec": elapsed,
    }
    LOGGER.info(
        "[SILVER_OK] %-24s | raw=%9d -> silver=%9d (corrupt=-%d, dup=-%d) | eps=%6d | idle=%.1f%% | spike=%.2f%% | %.2fs",
        dataset_name,
        result["raw_frames"],
        result["silver_frames"],
        result["dropped_corrupt_frames"],
        result["dropped_duplicate_frames"],
        result["silver_episodes"],
        result["idle_ratio"] * 100.0,
        result["spike_ratio"] * 100.0,
        elapsed,
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Spark Job 1: Bronze -> Silver ETL & Kinematics.")
    parser.add_argument("--datasets-config", type=Path, default=Path("config/datasets.yaml"))
    parser.add_argument("--thresholds-config", type=Path, default=Path("config/thresholds.yaml"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--silver-dir", type=Path, default=Path("data/silver"))
    parser.add_argument(
        "--datasets", type=str, default=None,
        help="Comma-separated dataset keys (default: datasets with include_by_default enabled).",
    )
    parser.add_argument("--driver-memory", type=str, default="8g")
    parser.add_argument("--shuffle-partitions", type=int, default=16)
    parser.add_argument("--funnel-out", type=Path, default=Path("outputs/cleaning_funnel.json"))
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()

    ds_cfg = load_yaml(args.datasets_config)["datasets"]
    thresholds = load_yaml(args.thresholds_config)
    selected = select_dataset_names(ds_cfg, args.datasets)

    args.silver_dir.mkdir(parents=True, exist_ok=True)
    spark = build_spark_session(
        app_name="job1-etl-clean-kinematics",
        driver_memory=args.driver_memory,
        shuffle_partitions=args.shuffle_partitions,
    )
    t_total = time.perf_counter()
    try:
        rows = [
            run_etl_for_dataset(
                spark=spark,
                dataset_name=name,
                spec=ds_cfg[name],
                thresholds=thresholds,
                raw_dir=args.raw_dir,
                silver_dir=args.silver_dir,
            )
            for name in selected
        ]
    finally:
        spark.stop()

    total_elapsed = round(time.perf_counter() - t_total, 2)
    summary = {
        "total_datasets": len(rows),
        "total_raw_frames": sum(r["raw_frames"] for r in rows),
        "total_after_integrity_frames": sum(r["after_integrity_frames"] for r in rows),
        "total_dropped_corrupt_frames": sum(r["dropped_corrupt_frames"] for r in rows),
        "total_dropped_duplicate_frames": sum(r["dropped_duplicate_frames"] for r in rows),
        "total_silver_frames": sum(r["silver_frames"] for r in rows),
        "total_silver_episodes": sum(r["silver_episodes"] for r in rows),
        "total_time_break_frames": sum(r["time_break_frames"] for r in rows),
        "total_idle_frames": sum(r["idle_frames"] for r in rows),
        "total_spike_frames": sum(r["spike_frames"] for r in rows),
        "total_short_episodes": sum(r["short_episodes"] for r in rows),
        "total_long_episodes": sum(r["long_episodes"] for r in rows),
        "total_elapsed_sec": total_elapsed,
        "datasets": rows,
    }

    args.funnel_out.parent.mkdir(parents=True, exist_ok=True)
    args.funnel_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_out = args.funnel_out.with_suffix(".csv")
    if rows:
        with csv_out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    LOGGER.info(
        "Job 1 complete in %.2fs: %d raw -> %d silver frames across %d episodes. Funnel saved to %s",
        total_elapsed,
        summary["total_raw_frames"],
        summary["total_silver_frames"],
        summary["total_silver_episodes"],
        args.funnel_out,
    )


if __name__ == "__main__":
    main()
