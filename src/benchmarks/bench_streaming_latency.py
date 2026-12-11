"""Measure file-stream delivery, job-4 processing, and drain across replay rates."""

from __future__ import annotations

import argparse
import json
import math
import random
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from statistics import mean

from src.benchmarks.common import int_list, parser, positive_int, save_results, start_spark, trials, write_csv
from src.spark_jobs.job4_streaming_monitor import load_yaml, run_streaming_monitor
from src.streaming.telemetry_producer import (
    DEFAULT_ROBOT_IDS, build_batch_records, load_replay_pool, write_batch_atomic,
)


def replay(pool: list[dict], input_dir: Path, batch_frames: int, files: int,
           interval: float, seed: int) -> list[float]:
    rng = random.Random(seed)
    schedule = time.monotonic()
    published = []
    cursor = 0
    for index in range(files):
        records, cursor, _ = build_batch_records(
            pool, cursor, batch_frames, DEFAULT_ROBOT_IDS, rng, inject_anomaly_prob=0.25
        )
        write_batch_atomic(records, input_dir, index)
        published.append(time.time())
        if index + 1 < files:
            time.sleep(max(0.0, schedule + (index + 1) * interval - time.monotonic()))
    return published


def summarize_batches(progress: list[dict], published: list[float], batch_frames: int,
                      rate: int, trial: int) -> list[dict]:
    """Use file counts and trigger completion to estimate delivery-to-completion latency."""
    seen = 0
    rows = []
    for batch in progress:
        frames = batch["num_input_rows"]
        if not frames:
            continue
        count, remainder = divmod(frames, batch_frames)
        if remainder or seen + count > len(published):
            raise RuntimeError(f"Inconsistent file-source progress: {batch}")
        finished = (
            datetime.fromisoformat(batch["timestamp"].replace("Z", "+00:00")).timestamp()
            + batch["trigger_execution_ms"] / 1000
        )
        latencies = [max(0, (finished - start) * 1000) for start in published[seen : seen + count]]
        seen += count
        backlog = max(0, sum(stamp <= finished for stamp in published) - seen)
        rows.append({
            "target_rows_per_s": rate, "trial": trial, **batch,
            "consumed_files": count, "backlog_files_at_completion": backlog,
            "delivery_to_completion_ms": mean(latencies),
            "max_delivery_to_completion_ms": max(latencies),
            "elapsed_after_last_publish_s": max(0.0, finished - published[-1]),
        })
    if seen != len(published):
        raise RuntimeError(f"Consumed {seen} of {len(published)} published files")
    return rows


def run_trial(spark, args, pool, rate: int, repeat: int, root: Path):
    interval = args.file_interval_ms / 1000
    batch_frames = max(1, round(rate * interval))
    expected = batch_frames * args.files
    ingress = root / "input"
    ingress.mkdir(parents=True)
    cfg = load_yaml(args.thresholds_config)["streaming"]
    label = f"Streaming {rate} rows/s, trial {repeat}"
    spark.sparkContext.setJobGroup(label, label)
    with ThreadPoolExecutor(max_workers=1) as executor:
        def feed():
            # Start replay after the query is registered and can receive files.
            deadline = time.monotonic() + 30
            while not spark.streams.active:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Streaming query did not register")
                time.sleep(0.1)
            return replay(pool, ingress, batch_frames, args.files, interval, args.seed + repeat)

        producer = executor.submit(feed)
        run = run_streaming_monitor(
            spark=spark, stream_input_dir=ingress, alerts_dir=root / "alerts",
            metrics_dir=root / "metrics", checkpoint_dir=root / "checkpoint",
            streaming_cfg=cfg, trigger_interval="1 second", duration_sec=args.drain_timeout,
            max_files_per_trigger=args.max_files_per_trigger, expected_input_rows=expected,
            query_name=f"rate-{rate}-trial-{repeat}",
        )
        published = producer.result()
    batches = summarize_batches(run["progress"], published, batch_frames, rate, repeat)
    input_rates = [b["input_rows_per_sec"] for b in batches[1:]
                   if math.isfinite(b["input_rows_per_sec"]) and b["input_rows_per_sec"] > 0]
    row = {
        "target_rows_per_s": rate, "trial": repeat, "seed": args.seed + repeat,
        "published_rows": expected, "consumed_rows": run["total_input_rows"],
        "non_empty_batches": len(batches), "alerts": run["total_alerts"],
        "producer_rows_per_s": (expected - batch_frames) / (published[-1] - published[0]),
        "spark_input_rows_per_s": mean(input_rates) if input_rates else 0.0,
        "spark_input_rate_samples": len(input_rates),
        "spark_processed_rows_per_s": expected * 1000 / sum(b["batch_duration_ms"] for b in batches),
        "spark_batch_duration_ms": mean(b["batch_duration_ms"] for b in batches),
        "delivery_to_completion_ms": sum(
            b["num_input_rows"] * b["delivery_to_completion_ms"] for b in batches
        ) / expected,
        "max_backlog_files": max(b["backlog_files_at_completion"] for b in batches),
        "drain_s": batches[-1]["elapsed_after_last_publish_s"],
    }
    return row, batches, run


def main():
    cli = parser(__doc__)
    cli.set_defaults(shuffle_partitions=4, driver_memory="6g")
    cli.add_argument("--rates", type=int_list, default=[500, 2000, 5000])
    cli.add_argument("--file-interval-ms", type=positive_int, default=500)
    cli.add_argument("--files", type=positive_int, default=30)
    cli.add_argument("--drain-timeout", type=positive_int, default=180)
    cli.add_argument("--max-files-per-trigger", type=positive_int, default=8)
    cli.add_argument("--thresholds-config", type=Path, default=Path("config/thresholds.yaml"))
    args = cli.parse_args()
    if args.files < 2:
        cli.error("--files must be at least two")
    pool = load_replay_pool(args.silver_dir, ["stanford_hydra_dataset", "berkeley_autolab_ur5"])
    spark = start_spark(args, "streaming_latency", adaptive=False)
    try:
        with tempfile.TemporaryDirectory(prefix="streaming-", dir=args.work_dir) as directory:
            root = Path(directory)
            # Start Spark execution and the real stateful sink before timed trials.
            warmup = argparse.Namespace(**{**vars(args), "files": min(args.files, 6)})
            run_trial(spark, warmup, pool, min(args.rates), 0, root / "warmup")
            rows, batches = [], []
            for repeat, rate in trials(args.rates, args.repeats, args.seed):
                row, batch_rows, run = run_trial(spark, args, pool, rate, repeat, root / f"{rate}-{repeat}")
                rows.append(row)
                batches.extend(batch_rows)
                print(f"Streaming {rate} rows/s trial {repeat}: {row}", flush=True)
                (args.output_dir / f"stream_progress_{rate}_{repeat}.json").write_text(
                    json.dumps(run, indent=2) + "\n", encoding="utf-8"
                )
                write_csv(args.output_dir / "streaming_batch_progress.csv", batches)
                save_results(args.output_dir, "streaming_latency", rows, ("target_rows_per_s",), (
                    "producer_rows_per_s", "spark_input_rows_per_s", "spark_processed_rows_per_s",
                    "spark_batch_duration_ms", "delivery_to_completion_ms", "max_backlog_files", "drain_s",
                    "published_rows", "consumed_rows", "alerts",
                ))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
