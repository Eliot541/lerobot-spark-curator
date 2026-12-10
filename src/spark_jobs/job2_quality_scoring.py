"""Spark Job 2: Silver -> Gold Episode Quality Scoring, Tiering, and Curated Export.

Computes an explainable 0-100 episode quality score combining smoothness, activity,
temporal integrity, and task-relative duration quantiles, assigning each episode to
Gold (>= 80), Silver (60-79.99), or Reject (< 60) with a primary diagnostic reason.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path
from typing import Any

import yaml
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.spark_jobs.spark_session import build_spark_session

LOGGER = logging.getLogger(__name__)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def score_episodes(silver_df: DataFrame, thresholds: dict[str, Any]) -> DataFrame:
    """Aggregate frame-level Silver kinematics into episode-level features, scores, and tiers."""
    clean_cfg = thresholds["cleaning"]
    q_cfg = thresholds["quality_scoring"]

    min_ep_frames = int(clean_cfg["min_episode_frames"])
    w = q_cfg["weights"]
    w_smooth = float(w["smooth"])
    w_active = float(w["active"])
    w_integrity = float(w["integrity"])
    w_duration = float(w["duration"])

    dur_low_q = float(q_cfg["duration_quantile_bounds"]["lower"])
    dur_high_q = float(q_cfg["duration_quantile_bounds"]["upper"])
    gold_min = float(q_cfg["tiers"]["gold_min_score"])
    silver_min = float(q_cfg["tiers"]["silver_min_score"])

    # 1. Per-episode kinematic and spatial aggregation (also serves as MLlib feature table)
    ep_df = silver_df.groupBy("dataset_name", "episode_index").agg(
        F.first("task_index").alias("task_index"),
        F.first("task_desc").alias("task_desc"),
        F.first("fps").alias("fps"),
        F.max("is_episode_successful").alias("is_episode_successful"),
        F.count("*").alias("ep_len"),
        (F.max("timestamp") - F.min("timestamp")).alias("duration_sec"),
        F.mean("speed").alias("mean_speed"),
        F.coalesce(F.stddev("speed"), F.lit(0.0)).alias("std_speed"),
        F.max("speed").alias("max_speed"),
        F.mean("jerk").alias("mean_jerk"),
        F.percentile_approx("jerk", 0.95, 1000).alias("p95_jerk"),
        F.max("jerk").alias("max_jerk"),
        F.sum("is_idle").alias("idle_frames"),
        F.mean("is_idle").alias("idle_ratio"),
        F.sum("is_spike").alias("spike_frames"),
        F.mean("is_spike").alias("spike_ratio"),
        F.sum("is_time_break").alias("time_break_frames"),
        F.mean("is_time_break").alias("time_break_ratio"),
        F.sum("ee_step_dist").alias("path_length"),
        (F.max("ee_x") - F.min("ee_x")).alias("bbox_dx"),
        (F.max("ee_y") - F.min("ee_y")).alias("bbox_dy"),
        (F.max("ee_z") - F.min("ee_z")).alias("bbox_dz"),
    ).withColumn("bbox_volume", F.col("bbox_dx") * F.col("bbox_dy") * F.col("bbox_dz"))

    # 2. Task-level duration bounds [P5, P95] and dataset-level jerk scale (with sparse-task fallback)
    ds_ref = ep_df.groupBy("dataset_name").agg(
        F.percentile_approx("ep_len", dur_low_q, 1000).alias("_ds_p05_len"),
        F.percentile_approx("ep_len", dur_high_q, 1000).alias("_ds_p95_len"),
        F.percentile_approx("mean_jerk", 0.95, 1000).alias("_ds_p95_mean_jerk"),
    )
    task_ref = ep_df.groupBy("dataset_name", "task_index").agg(
        F.count("*").alias("_task_ep_cnt"),
        F.percentile_approx("ep_len", dur_low_q, 1000).alias("_task_p05_len"),
        F.percentile_approx("ep_len", dur_high_q, 1000).alias("_task_p95_len"),
    )

    enriched = (
        ep_df.join(F.broadcast(ds_ref), on="dataset_name", how="left")
        .join(F.broadcast(task_ref), on=["dataset_name", "task_index"], how="left")
        .withColumn(
            "duration_p05",
            F.when(F.col("_task_ep_cnt") >= 5, F.col("_task_p05_len")).otherwise(F.col("_ds_p05_len")),
        )
        .withColumn(
            "duration_p95",
            F.when(F.col("_task_ep_cnt") >= 5, F.col("_task_p95_len")).otherwise(F.col("_ds_p95_len")),
        )
    )

    # 3. Four explainable 0-100 sub-scores
    spike_comp = F.greatest(F.lit(0.0), F.lit(100.0) * (F.lit(1.0) - F.lit(5.0) * F.col("spike_ratio")))
    jerk_ratio = F.col("mean_jerk") / F.greatest(F.col("_ds_p95_mean_jerk"), F.lit(1.0e-6))
    jerk_comp = F.greatest(F.lit(0.0), F.lit(100.0) * (F.lit(1.0) - F.least(jerk_ratio, F.lit(1.0))))
    s_smooth = F.lit(0.6) * spike_comp + F.lit(0.4) * jerk_comp

    s_active = F.greatest(F.lit(0.0), F.least(F.lit(100.0), F.lit(100.0) * (F.lit(1.0) - F.col("idle_ratio"))))

    base_integrity = F.greatest(F.lit(0.0), F.lit(100.0) * (F.lit(1.0) - F.lit(10.0) * F.col("time_break_ratio")))
    s_integrity = F.when(F.col("ep_len") < F.lit(min_ep_frames), base_integrity * F.lit(0.5)).otherwise(base_integrity)

    # Duration score: 100 inside [P5, P95] and >= min_ep_frames; smooth penalty outside; 0 if truncated
    s_duration = (
        F.when(F.col("ep_len") < F.lit(min_ep_frames), F.lit(0.0))
        .when(
            (F.col("ep_len") >= F.col("duration_p05")) & (F.col("ep_len") <= F.col("duration_p95")),
            F.lit(100.0),
        )
        .when(
            F.col("ep_len") < F.col("duration_p05"),
            F.greatest(F.lit(0.0), F.lit(100.0) * F.col("ep_len") / F.greatest(F.col("duration_p05"), F.lit(1.0))),
        )
        .otherwise(
            F.greatest(
                F.lit(0.0),
                F.lit(100.0) * F.col("duration_p95") / F.greatest(F.col("ep_len").cast("double"), F.lit(1.0)),
            )
        )
    )

    scored = (
        enriched.withColumn("s_smooth", F.round(s_smooth, 2))
        .withColumn("s_active", F.round(s_active, 2))
        .withColumn("s_integrity", F.round(s_integrity, 2))
        .withColumn("s_duration", F.round(s_duration, 2))
        .withColumn(
            "quality_score",
            F.round(
                F.lit(w_smooth) * F.col("s_smooth")
                + F.lit(w_active) * F.col("s_active")
                + F.lit(w_integrity) * F.col("s_integrity")
                + F.lit(w_duration) * F.col("s_duration"),
                2,
            ),
        )
        .withColumn(
            "quality_tier",
            F.when(F.col("quality_score") >= F.lit(gold_min), F.lit("Gold"))
            .when(F.col("quality_score") >= F.lit(silver_min), F.lit("Silver"))
            .otherwise(F.lit("Reject")),
        )
        .withColumn(
            "primary_issue",
            F.when(F.col("quality_tier") == F.lit("Gold"), F.lit("healthy"))
            .when(
                (F.col("s_integrity") <= F.col("s_smooth"))
                & (F.col("s_integrity") <= F.col("s_active"))
                & (F.col("s_integrity") <= F.col("s_duration")),
                F.lit("time_discontinuity"),
            )
            .when(
                (F.col("s_active") <= F.col("s_smooth")) & (F.col("s_active") <= F.col("s_duration")),
                F.lit("high_idle_ratio"),
            )
            .when(F.col("s_smooth") <= F.col("s_duration"), F.lit("high_jerk_spikes"))
            .otherwise(F.lit("abnormal_duration")),
        )
        .drop("_ds_p05_len", "_ds_p95_len", "_ds_p95_mean_jerk", "_task_ep_cnt", "_task_p05_len", "_task_p95_len")
    )
    return scored


def summarize_by_dataset(scored_df: DataFrame) -> DataFrame:
    """Compute per-dataset tier counts, ratios, and quality score summary statistics."""
    return (
        scored_df.groupBy("dataset_name")
        .agg(
            F.count("*").alias("total_episodes"),
            F.sum("ep_len").alias("total_frames"),
            F.sum(F.when(F.col("quality_tier") == "Gold", 1).otherwise(0)).alias("gold_episodes"),
            F.sum(F.when(F.col("quality_tier") == "Silver", 1).otherwise(0)).alias("silver_episodes"),
            F.sum(F.when(F.col("quality_tier") == "Reject", 1).otherwise(0)).alias("reject_episodes"),
            F.sum(F.when(F.col("quality_tier") == "Gold", F.col("ep_len")).otherwise(0)).alias("gold_frames"),
            F.round(F.mean("quality_score"), 2).alias("mean_quality_score"),
            F.round(F.percentile_approx("quality_score", 0.5, 1000), 2).alias("median_quality_score"),
            F.round(F.mean("s_smooth"), 2).alias("mean_s_smooth"),
            F.round(F.mean("s_active"), 2).alias("mean_s_active"),
            F.round(F.mean("s_integrity"), 2).alias("mean_s_integrity"),
            F.round(F.mean("s_duration"), 2).alias("mean_s_duration"),
            F.round(F.mean("idle_ratio"), 4).alias("mean_idle_ratio"),
            F.round(F.mean("spike_ratio"), 4).alias("mean_spike_ratio"),
        )
        .withColumn("gold_episode_pct", F.round(F.col("gold_episodes") * 100.0 / F.col("total_episodes"), 2))
        .withColumn("silver_episode_pct", F.round(F.col("silver_episodes") * 100.0 / F.col("total_episodes"), 2))
        .withColumn("reject_episode_pct", F.round(F.col("reject_episodes") * 100.0 / F.col("total_episodes"), 2))
        .orderBy("dataset_name")
    )


def export_curated_gold_frames(
    spark: SparkSession,
    silver_dir: Path,
    episode_quality_df: DataFrame,
    curated_out_dir: Path,
    dataset_names: list[str],
) -> int:
    """Export only Gold-tier trajectories into data/gold/curated_gold_frames partitioned by dataset_name."""
    total_gold_frames = 0
    for ds_name in dataset_names:
        part_in = silver_dir / f"dataset_name={ds_name}"
        if not part_in.exists():
            continue
        gold_eps = (
            episode_quality_df.filter(
                (F.col("dataset_name") == ds_name) & (F.col("quality_tier") == "Gold")
            )
            .select("episode_index", "quality_score")
        )
        silver_part = spark.read.parquet(str(part_in))
        curated = silver_part.join(F.broadcast(gold_eps), on="episode_index", how="inner")
        part_out = curated_out_dir / f"dataset_name={ds_name}"
        (
            curated.sortWithinPartitions("episode_index", "frame_index")
            .write.mode("overwrite")
            .option("compression", "snappy")
            .parquet(str(part_out))
        )
        cnt = spark.read.parquet(str(part_out)).count()
        total_gold_frames += cnt
        LOGGER.info("[GOLD_FRAMES] %-24s | exported %9d Gold frames -> %s", ds_name, cnt, part_out)
    return total_gold_frames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Spark Job 2: Episode Quality Scoring & Gold Tiering.")
    parser.add_argument("--thresholds-config", type=Path, default=Path("config/thresholds.yaml"))
    parser.add_argument("--silver-dir", type=Path, default=Path("data/silver"))
    parser.add_argument("--gold-dir", type=Path, default=Path("data/gold"))
    parser.add_argument("--summary-out", type=Path, default=Path("outputs/quality_summary.json"))
    parser.add_argument("--export-gold-frames", action="store_true", help="Also write Gold-only curated frames.")
    parser.add_argument("--driver-memory", type=str, default="8g")
    parser.add_argument("--shuffle-partitions", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    thresholds = load_yaml(args.thresholds_config)

    spark = build_spark_session(
        app_name="job2-episode-quality-scoring",
        driver_memory=args.driver_memory,
        shuffle_partitions=args.shuffle_partitions,
    )
    t0 = time.perf_counter()
    try:
        silver_df = spark.read.parquet(str(args.silver_dir))
        scored_df = score_episodes(silver_df, thresholds)

        ep_out = args.gold_dir / "episode_quality"
        (
            scored_df.repartition("dataset_name")
            .sortWithinPartitions("episode_index")
            .write.mode("overwrite")
            .partitionBy("dataset_name")
            .option("compression", "snappy")
            .parquet(str(ep_out))
        )

        # Read back persisted Gold episode_quality table for clean summary & optional Gold frame export
        ep_persisted = spark.read.parquet(str(ep_out)).cache()
        summary_df = summarize_by_dataset(ep_persisted)
        summary_out_pq = args.gold_dir / "dataset_summary"
        summary_df.coalesce(1).write.mode("overwrite").parquet(str(summary_out_pq))

        summary_rows = [row.asDict() for row in summary_df.collect()]
        issue_rows = [
            row.asDict()
            for row in ep_persisted.groupBy("quality_tier", "primary_issue")
            .agg(F.count("*").alias("episodes"))
            .orderBy("quality_tier", F.desc("episodes"))
            .collect()
        ]

        exported_gold_frames = 0
        if args.export_gold_frames:
            ds_names = [r["dataset_name"] for r in summary_rows]
            exported_gold_frames = export_curated_gold_frames(
                spark=spark,
                silver_dir=args.silver_dir,
                episode_quality_df=ep_persisted,
                curated_out_dir=args.gold_dir / "curated_gold_frames",
                dataset_names=ds_names,
            )

        ep_persisted.unpersist()
    finally:
        spark.stop()

    elapsed = round(time.perf_counter() - t0, 2)
    total_eps = sum(r["total_episodes"] for r in summary_rows)
    total_gold = sum(r["gold_episodes"] for r in summary_rows)
    total_silver = sum(r["silver_episodes"] for r in summary_rows)
    total_reject = sum(r["reject_episodes"] for r in summary_rows)

    report = {
        "total_episodes": total_eps,
        "total_frames": sum(r["total_frames"] for r in summary_rows),
        "gold_episodes": total_gold,
        "gold_episode_pct": round(total_gold * 100.0 / max(total_eps, 1), 2),
        "silver_episodes": total_silver,
        "silver_episode_pct": round(total_silver * 100.0 / max(total_eps, 1), 2),
        "reject_episodes": total_reject,
        "reject_episode_pct": round(total_reject * 100.0 / max(total_eps, 1), 2),
        "exported_gold_frames": exported_gold_frames,
        "elapsed_sec": elapsed,
        "datasets": summary_rows,
        "issue_breakdown": issue_rows,
    }

    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_out = args.summary_out.with_suffix(".csv")
    if summary_rows:
        with csv_out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    for r in summary_rows:
        LOGGER.info(
            "[GOLD_SUMMARY] %-24s | eps=%6d | Gold=%5d (%.1f%%) | Silver=%5d (%.1f%%) | Reject=%4d (%.1f%%) | mean=%.2f",
            r["dataset_name"],
            r["total_episodes"],
            r["gold_episodes"],
            r["gold_episode_pct"],
            r["silver_episodes"],
            r["silver_episode_pct"],
            r["reject_episodes"],
            r["reject_episode_pct"],
            r["mean_quality_score"],
        )
    LOGGER.info("Job 2 complete in %.2fs. Summary saved to %s", elapsed, args.summary_out)


if __name__ == "__main__":
    main()
