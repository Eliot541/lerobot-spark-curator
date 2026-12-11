"""Measure Hive partition pruning separately from Parquet predicate pushdown."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from pyspark.sql import functions as F

from src.benchmarks.bench_storage_format import check_results
from src.benchmarks.common import (
    aggregate_by_task, parser, positive_int, save_results, silver_sample, sql_metrics,
    start_spark, trials,
)


def run(spark, args, work: Path) -> None:
    source, manifest = silver_sample(spark, args, work / "input")
    task = (source.filter(F.col("dataset_name") == args.dataset).groupBy("task_index").count()
            .orderBy(F.desc("count"), "task_index").first())
    if task is None:
        raise ValueError(f"No sample rows for {args.dataset}")
    selected = source.filter((F.col("dataset_name") == args.dataset) & (F.col("task_index") == task.task_index))
    lo, hi = selected.approxQuantile("timestamp", [0.25, 0.75], 0.001)

    def query(layout):
        frames = spark.read.parquet(str(work / layout))
        return aggregate_by_task(frames.filter(
            (F.col("dataset_name") == args.dataset) & (F.col("task_index") == task.task_index)
            & F.col("timestamp").between(lo, hi)
        ))

    base = source.repartition(args.write_partitions, "dataset_name", "task_index").sortWithinPartitions(
        "dataset_name", "task_index", "timestamp"
    )
    flat, hive = "unpartitioned", "hive_partitioned"
    base.write.option("compression", "snappy").parquet(str(work / flat))
    base.write.option("compression", "snappy").partitionBy("dataset_name", "task_index").parquet(str(work / hive))
    layouts = (flat, hive)
    metadata = {
        "rows": args.frames, "dataset": args.dataset, "task_index": task.task_index,
        "min_timestamp_inclusive": lo, "max_timestamp_inclusive": hi,
        "files_on_disk": {layout: len(list((work / layout).rglob("part-*.parquet"))) for layout in layouts},
        "samples": manifest,
    }
    (args.output_dir / "partitioning_sample.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    cases = [(layout, pushdown) for layout in layouts for pushdown in (False, True)]
    reference = aggregate_by_task(selected.filter(F.col("timestamp").between(lo, hi))).collect()
    if not reference:
        raise RuntimeError("Reference filter returned no rows")
    for layout, pushdown in cases:
        spark.conf.set("spark.sql.parquet.filterPushdown", str(pushdown).lower())
        check_results(reference, query(layout).collect())

    rows = []
    for repeat, (layout, pushdown) in trials(cases, args.repeats, args.seed):
        spark.conf.set("spark.sql.parquet.filterPushdown", str(pushdown).lower())
        label = f"Partition {layout}, pushdown {pushdown}, trial {repeat}"
        spark.sparkContext.setJobGroup(label, label)
        start = time.perf_counter()
        statement = query(layout)
        result = statement.collect()
        elapsed = time.perf_counter() - start
        check_results(reference, result)
        metrics = sql_metrics(statement)
        if not metrics.get("numFiles") or not metrics.get("filesSize"):
            raise RuntimeError(f"Spark scan metrics missing from {label}: {metrics}")
        if layout == hive and metrics.get("numPartitions") != 1:
            raise RuntimeError(f"Expected one Hive partition in {label}: {metrics}")
        if repeat == 1:
            plan = statement._jdf.queryExecution().executedPlan().toString()
            (args.output_dir / f"partition_plan_{layout}_pushdown_{pushdown}.txt").write_text(
                plan + "\n", encoding="utf-8"
            )
        rows.append({"layout": layout, "pushdown": pushdown, "trial": repeat, "frames": args.frames,
                     "result_rows": result[0].rows, "query_s": elapsed, "scan_files": metrics["numFiles"],
                     "scan_file_bytes": metrics["filesSize"], "scan_output_rows": metrics.get("numOutputRows", 0),
                     "hive_partitions_read": metrics.get("numPartitions", 0)})
        save_results(args.output_dir, "partitioning", rows, ("layout", "pushdown"),
                     ("result_rows", "query_s", "scan_files", "scan_file_bytes",
                      "scan_output_rows", "hive_partitions_read"))


def main():
    cli = parser(__doc__)
    cli.add_argument("--frames", type=positive_int, default=1_000_000)
    cli.add_argument("--write-partitions", type=positive_int, default=16)
    cli.add_argument("--dataset", default="taco_play", choices=("taco_play", "droid_1_0_1"))
    args = cli.parse_args()
    spark = start_spark(args, "partitioning", adaptive=False)
    try:
        with tempfile.TemporaryDirectory(prefix="partition-", dir=args.work_dir) as work:
            run(spark, args, Path(work))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
