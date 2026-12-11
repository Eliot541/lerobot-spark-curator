"""Spark Job 4: Structured Streaming Real-Time Telemetry Monitor & Alert Engine.

Ingests JSON telemetry micro-batches from `data/stream_input/`, applies event-time
watermarking and sliding-window aggregation per `(robot_id, dataset_name)`, emits
real-time jitter/stall alerts to `data/gold/stream_alerts/` (and JSONL feed), and
records Structured Streaming micro-batch latency/throughput telemetry.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

import yaml
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

from src.spark_jobs.spark_session import build_spark_session

LOGGER = logging.getLogger(__name__)

TELEMETRY_SCHEMA = StructType(
    [
        StructField("robot_id", StringType(), True),
        StructField("dataset_name", StringType(), True),
        StructField("episode_index", IntegerType(), True),
        StructField("frame_index", IntegerType(), True),
        StructField("task_index", IntegerType(), True),
        StructField("event_time", StringType(), True),
        StructField("ee_x", DoubleType(), True),
        StructField("ee_y", DoubleType(), True),
        StructField("ee_z", DoubleType(), True),
        StructField("speed", DoubleType(), True),
        StructField("jerk", DoubleType(), True),
        StructField("is_idle", IntegerType(), True),
        StructField("injected_fault", StringType(), True),
    ]
)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def build_monitoring_query_df(raw_stream_df: DataFrame, streaming_cfg: dict[str, Any]) -> DataFrame:
    """Apply event-time watermark, sliding window aggregation, and alert classification."""
    watermark_delay = str(streaming_cfg["watermark_delay"])
    window_duration = str(streaming_cfg["window_duration"])
    slide_duration = str(streaming_cfg["slide_duration"])
    max_jerk_thr = float(streaming_cfg["alert_max_jerk_threshold"])
    idle_ratio_thr = float(streaming_cfg["alert_idle_ratio_threshold"])

    parsed = raw_stream_df.withColumn("event_ts", F.to_timestamp(F.col("event_time"))).filter(
        F.col("event_ts").isNotNull() & F.col("robot_id").isNotNull()
    )

    windowed = (
        parsed.withWatermark("event_ts", watermark_delay)
        .groupBy(
            F.window(F.col("event_ts"), window_duration, slide_duration).alias("win"),
            F.col("robot_id"),
            F.col("dataset_name"),
        )
        .agg(
            F.count("*").alias("frame_count"),
            F.round(F.mean("speed"), 4).alias("mean_speed"),
            F.round(F.max("jerk"), 2).alias("max_jerk"),
            F.round(F.mean("jerk"), 2).alias("mean_jerk"),
            F.round(F.mean("is_idle"), 4).alias("idle_ratio"),
            F.round(F.mean("ee_x"), 4).alias("mean_ee_x"),
            F.round(F.mean("ee_y"), 4).alias("mean_ee_y"),
            F.round(F.mean("ee_z"), 4).alias("mean_ee_z"),
        )
    )

    is_jitter = F.col("max_jerk") > F.lit(max_jerk_thr)
    is_stall = F.col("idle_ratio") > F.lit(idle_ratio_thr)
    is_critical = (
        (is_jitter & is_stall)
        | (F.col("max_jerk") > F.lit(2.0 * max_jerk_thr))
        | (F.col("idle_ratio") >= F.lit(0.95))
    )

    return windowed.select(
        F.col("win.start").alias("window_start"),
        F.col("win.end").alias("window_end"),
        "robot_id",
        "dataset_name",
        "frame_count",
        "mean_speed",
        "max_jerk",
        "mean_jerk",
        "idle_ratio",
        "mean_ee_x",
        "mean_ee_y",
        "mean_ee_z",
        F.when(is_critical, F.lit("CRITICAL"))
        .when(is_jitter | is_stall, F.lit("WARNING"))
        .otherwise(F.lit("NORMAL"))
        .alias("alert_level"),
        F.when(is_jitter & is_stall, F.lit("jitter_and_stall"))
        .when(is_jitter, F.lit("high_jerk_spike"))
        .when(is_stall, F.lit("telemetry_stall"))
        .otherwise(F.lit("ok"))
        .alias("alert_reason"),
    )


def extract_progress_records(recent_progress: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize Spark StreamingQuery.recentProgress entries into flat benchmarkable records."""
    rows: list[dict[str, Any]] = []
    for p in recent_progress:
        num_rows = int(p.get("numInputRows") or 0)
        dur_ms = p.get("durationMs") or {}
        trigger_exec = int(dur_ms.get("triggerExecution") or 0)
        batch_dur = int(p.get("batchDuration") or trigger_exec)
        rows.append(
            {
                "batch_id": int(p.get("batchId", -1)),
                "timestamp": str(p.get("timestamp", "")),
                "num_input_rows": num_rows,
                "input_rows_per_sec": round(float(p.get("inputRowsPerSecond") or 0.0), 2),
                "processed_rows_per_sec": round(float(p.get("processedRowsPerSecond") or 0.0), 2),
                "batch_duration_ms": batch_dur,
                "trigger_execution_ms": trigger_exec,
            }
        )
    return rows


def run_streaming_monitor(
    spark: SparkSession,
    stream_input_dir: Path,
    alerts_dir: Path,
    metrics_dir: Path,
    checkpoint_dir: Path,
    streaming_cfg: dict[str, Any],
    trigger_interval: str = "1 second",
    duration_sec: float | None = None,
    available_now: bool = False,
    clean_start: bool = False,
    max_files_per_trigger: int = 8,
    expected_input_rows: int | None = None,
    query_name: str | None = None,
) -> dict[str, Any]:
    """Start Structured Streaming monitor and return summary + recentProgress telemetry."""
    if expected_input_rows is not None and (expected_input_rows <= 0 or duration_sec is None or available_now):
        raise ValueError("An expected input count requires a positive count and a bounded live query")
    if clean_start:
        for d in (alerts_dir, metrics_dir, checkpoint_dir):
            if d.exists():
                shutil.rmtree(d)

    stream_input_dir.mkdir(parents=True, exist_ok=True)
    alerts_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    live_jsonl = alerts_dir.parent / "stream_alerts_live.jsonl"
    if clean_start and live_jsonl.exists():
        live_jsonl.unlink()

    raw_stream = (
        spark.readStream.schema(TELEMETRY_SCHEMA)
        .option("maxFilesPerTrigger", str(max_files_per_trigger))
        .json(str(stream_input_dir))
    )
    monitored_df = build_monitoring_query_df(raw_stream, streaming_cfg)

    batch_stats = {"batches": 0, "total_window_rows": 0, "total_alerts": 0}

    def _sink_batch(batch_df: DataFrame, batch_id: int) -> None:
        cached = batch_df.withColumn("batch_id", F.lit(int(batch_id))).cache()
        try:
            row_cnt = cached.count()
            if not row_cnt:
                return
            cached.write.mode("append").parquet(str(metrics_dir))

            alerts_df = cached.filter(F.col("alert_level") != F.lit("NORMAL"))
            alert_cnt = alerts_df.count()
            if alert_cnt > 0:
                alerts_df.write.mode("append").parquet(str(alerts_dir))
                alert_rows = alerts_df.orderBy(F.desc("window_end"), F.desc("max_jerk")).collect()
                with live_jsonl.open("a", encoding="utf-8") as fh:
                    for r in alert_rows:
                        d = r.asDict()
                        d["window_start"] = d["window_start"].isoformat() if d["window_start"] else None
                        d["window_end"] = d["window_end"].isoformat() if d["window_end"] else None
                        fh.write(json.dumps(d, ensure_ascii=False) + "\n")

            batch_stats["batches"] += 1
            batch_stats["total_window_rows"] += int(row_cnt)
            batch_stats["total_alerts"] += int(alert_cnt)
            LOGGER.info(
                "[STREAM_BATCH %d] windows=%d | alerts=%d",
                batch_id,
                row_cnt,
                alert_cnt,
            )
        finally:
            cached.unpersist()

    writer = (
        monitored_df.writeStream.outputMode("update")
        .option("checkpointLocation", str(checkpoint_dir))
        .foreachBatch(_sink_batch)
    )
    if query_name is not None:
        writer = writer.queryName(query_name)
    if available_now:
        writer = writer.trigger(availableNow=True)
    else:
        writer = writer.trigger(processingTime=trigger_interval)

    query = writer.start()
    progress_by_id: dict[int, dict[str, Any]] = {}
    t0 = time.perf_counter()
    def record_progress() -> None:
        for progress in extract_progress_records(query.recentProgress):
            batch_id = progress["batch_id"]
            if progress["num_input_rows"] or batch_id not in progress_by_id:
                progress_by_id[batch_id] = progress

    try:
        if available_now:
            query.awaitTermination()
        elif duration_sec is not None:
            while query.isActive and (time.perf_counter() - t0) < duration_sec:
                record_progress()
                if expected_input_rows is not None:
                    processed = sum(batch["num_input_rows"] for batch in progress_by_id.values())
                    if processed >= expected_input_rows:
                        break
                time.sleep(0.25 if expected_input_rows is not None else 0.5)
            query.stop()
            query.awaitTermination(timeout=15)
        else:
            query.awaitTermination()
    finally:
        record_progress()
        if query.isActive:
            query.stop()

    progress_rows = [progress_by_id[k] for k in sorted(progress_by_id.keys()) if k >= 0]
    non_empty = [r for r in progress_rows if r["num_input_rows"] > 0]
    avg_batch_ms = (
        round(sum(r["batch_duration_ms"] for r in non_empty) / len(non_empty), 2) if non_empty else 0.0
    )
    avg_proc_rps = (
        round(sum(r["processed_rows_per_sec"] for r in non_empty) / len(non_empty), 2) if non_empty else 0.0
    )
    total_input_rows = sum(r["num_input_rows"] for r in non_empty)
    if expected_input_rows is not None and total_input_rows != expected_input_rows:
        raise RuntimeError(f"Stream processed {total_input_rows} of {expected_input_rows} expected rows")

    return {
        "total_micro_batches": len(non_empty),
        "total_input_rows": total_input_rows,
        "total_window_rows": batch_stats["total_window_rows"],
        "total_alerts": batch_stats["total_alerts"],
        "avg_batch_duration_ms": avg_batch_ms,
        "avg_processed_rows_per_sec": avg_proc_rps,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "progress": progress_rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Spark Job 4: Structured Streaming Telemetry Monitor.")
    parser.add_argument("--thresholds-config", type=Path, default=Path("config/thresholds.yaml"))
    parser.add_argument("--stream-input-dir", type=Path, default=Path("data/stream_input"))
    parser.add_argument("--alerts-dir", type=Path, default=Path("data/gold/stream_alerts"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("data/gold/stream_metrics"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("data/checkpoints/stream_monitor"))
    parser.add_argument("--progress-out", type=Path, default=Path("outputs/streaming_progress.json"))
    parser.add_argument("--trigger-interval", type=str, default="1 second")
    parser.add_argument("--duration-sec", type=float, default=None)
    parser.add_argument("--once", action="store_true", help="Process all currently available files and exit.")
    parser.add_argument("--clean-start", action="store_true")
    parser.add_argument("--max-files-per-trigger", type=int, default=8)
    parser.add_argument("--driver-memory", type=str, default="4g")
    parser.add_argument("--shuffle-partitions", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    streaming_cfg = load_yaml(args.thresholds_config)["streaming"]

    spark = build_spark_session(
        app_name="job4-streaming-telemetry-monitor",
        driver_memory=args.driver_memory,
        shuffle_partitions=args.shuffle_partitions,
    )
    try:
        summary = run_streaming_monitor(
            spark=spark,
            stream_input_dir=args.stream_input_dir,
            alerts_dir=args.alerts_dir,
            metrics_dir=args.metrics_dir,
            checkpoint_dir=args.checkpoint_dir,
            streaming_cfg=streaming_cfg,
            trigger_interval=args.trigger_interval,
            duration_sec=args.duration_sec,
            available_now=args.once,
            clean_start=args.clean_start,
            max_files_per_trigger=args.max_files_per_trigger,
        )
    finally:
        spark.stop()

    args.progress_out.parent.mkdir(parents=True, exist_ok=True)
    args.progress_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_out = args.progress_out.with_suffix(".csv")
    if summary["progress"]:
        with csv_out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summary["progress"][0].keys()))
            writer.writeheader()
            writer.writerows(summary["progress"])

    LOGGER.info(
        "Job 4 complete: %d micro-batches | %d input rows | %d alerts | avg batch=%.1f ms | saved to %s",
        summary["total_micro_batches"],
        summary["total_input_rows"],
        summary["total_alerts"],
        summary["avg_batch_duration_ms"],
        args.progress_out,
    )


if __name__ == "__main__":
    main()
