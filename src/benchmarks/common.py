"""Shared controls and result writers for the Spark system benchmarks."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import random
from pathlib import Path
from statistics import mean, stdev

import pyarrow as pa
import pyarrow.parquet as pq
from pyspark.sql import functions as F

from src.spark_jobs.spark_session import build_spark_session

LOG = logging.getLogger(__name__)


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def int_list(value: str) -> list[int]:
    values = [positive_int(part) for part in value.split(",")]
    if len(values) != len(set(values)):
        raise argparse.ArgumentTypeError("duplicate levels")
    return values


def parser(description: str) -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=description)
    result.add_argument("--output-dir", type=Path, default=Path("outputs/benchmarks"))
    result.add_argument("--work-dir", type=Path, default=Path("data/benchmarks"))
    result.add_argument("--silver-dir", type=Path, default=Path("data/silver"))
    result.add_argument("--repeats", type=positive_int, default=3)
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("--master", default="local[4]")
    result.add_argument("--driver-memory", default="8g")
    result.add_argument("--shuffle-partitions", type=positive_int, default=16)
    result.add_argument("--ui-port", type=positive_int, default=4040)
    return result


def start_spark(args: argparse.Namespace, name: str, adaptive: bool = True):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    event_dir = args.output_dir / "event_logs"
    event_dir.mkdir(exist_ok=True)
    spark = build_spark_session(
        app_name=f"benchmark-{name}",
        master=args.master,
        driver_memory=args.driver_memory,
        shuffle_partitions=args.shuffle_partitions,
        ui_port=args.ui_port,
        extra_configs={
            "spark.eventLog.enabled": "true",
            "spark.eventLog.compress": "true",
            "spark.eventLog.dir": event_dir.resolve().as_uri(),
            "spark.sql.adaptive.enabled": str(adaptive).lower(),
            "spark.sql.session.timeZone": "UTC",
        },
    )
    details = {
        "application_id": spark.sparkContext.applicationId,
        "spark_version": spark.version,
        "platform": platform.platform(),
        "options": {key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()},
        "adaptive_execution": adaptive,
    }
    (args.output_dir / f"{name}_run.json").write_text(
        json.dumps(details, indent=2) + "\n", encoding="utf-8"
    )
    return spark


def trials(cases, repeats: int, seed: int):
    rng = random.Random(seed)
    for repeat in range(1, repeats + 1):
        order = list(cases)
        rng.shuffle(order)
        for case in order:
            yield repeat, case


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_results(directory: Path, name: str, rows: list[dict], group: tuple[str, ...],
                 metrics: tuple[str, ...]) -> None:
    write_csv(directory / f"{name}_trials.csv", rows)
    buckets = {}
    for row in rows:
        key = tuple(row[column] for column in group)
        buckets.setdefault(key, []).append(row)
    summary = []
    for key, samples in sorted(buckets.items()):
        item = dict(zip(group, key))
        item["repeats"] = len(samples)
        for metric in metrics:
            values = [row[metric] for row in samples]
            item[f"{metric}_mean"] = mean(values)
            item[f"{metric}_sd"] = stdev(values) if len(values) > 1 else 0.0
        summary.append(item)
    write_csv(directory / f"{name}_summary.csv", summary)


def copy_parquet_prefix(sources: list[Path], target: Path, rows: int) -> list[dict]:
    """Copy exactly N source rows in sorted shard order, retaining all source columns."""
    target.mkdir(parents=True, exist_ok=False)
    manifest = []
    remaining = rows
    for source in sources:
        if not remaining:
            break
        suffix = 0
        reader = pq.ParquetFile(source)
        for batch in reader.iter_batches(batch_size=100_000):
            selected = batch.slice(0, min(remaining, batch.num_rows))
            pq.write_table(
                pa.Table.from_batches([selected]),
                target / f"part-{len(manifest):05d}.parquet",
                compression="snappy",
            )
            manifest.append({"source": str(source), "shard_batch": suffix, "rows": selected.num_rows})
            remaining -= selected.num_rows
            suffix += 1
            if not remaining:
                break
    if remaining:
        raise ValueError(f"{rows} rows requested, only {rows - remaining} found")
    return manifest


def silver_sample(spark, args, directory: Path):
    """Build a repeatable real-data sample with a fixed Taco Play cohort for pruning."""
    directory.mkdir()
    manifest = {}
    taco = args.silver_dir / "dataset_name=taco_play"
    taco_files = sorted(taco.glob("*.parquet"))
    taco_rows = min(args.frames // 4, sum(pq.ParquetFile(p).metadata.num_rows for p in taco_files))
    for dataset, rows in (("taco_play", taco_rows), ("droid_1_0_1", args.frames - taco_rows)):
        if rows:
            partition = f"dataset_name={dataset}"
            manifest[dataset] = copy_parquet_prefix(
                sorted((args.silver_dir / partition).glob("*.parquet")), directory / partition, rows
            )
    return spark.read.parquet(str(directory)), manifest


def aggregate_by_task(frame):
    return frame.groupBy("dataset_name", "task_index").agg(
        F.count("*").alias("rows"),
        F.avg("speed").alias("mean_speed"),
        F.avg("jerk").alias("mean_jerk"),
        F.avg(F.element_at("action_vec", 1)).alias("mean_action_0"),
        F.sum("is_idle").alias("idle_frames"),
    )


def sql_metrics(frame) -> dict[str, int]:
    """Read SQL operator counters from the same executed plan as collect()."""
    result: dict[str, int] = {}

    def walk(node):
        if node.nodeName().startswith("Scan"):
            metrics = node.metrics()
            for name in ("numFiles", "filesSize", "numPartitions", "numOutputRows"):
                if metrics.contains(name):
                    result[name] = result.get(name, 0) + int(metrics.apply(name).value())
        children = node.children().iterator()
        while children.hasNext():
            walk(children.next())

    walk(frame._jdf.queryExecution().executedPlan())
    return result
