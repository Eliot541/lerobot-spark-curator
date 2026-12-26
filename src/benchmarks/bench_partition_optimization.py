"""Stage 5 Extension Benchmark 1A: Small-File Mitigation & Layout Optimization Ablation.

Directly closes the Stage 4 negative-result loop where Hive over-partitioning by
(dataset_name, task_index) generated ~2,323 small files and degraded end-to-end
latency from 0.448s to 12.901s (28.8x slowdown) due to directory/metadata discovery.

Compares four Parquet Snappy layouts on the same 1,000,000 real Silver frames
(taco_play + droid_1_0_1) under identical filtered aggregation semantics:
  1. flat_sorted               : Stage 4 flat baseline (16 files, sorted)
  2. hive_dataset_task         : Stage 4 over-partitioned bottleneck (~2,323 files)
  3. opt_coarse_dataset_sorted : Optimization A - coarse partitionBy(dataset_name)
                                 + range-partitioned sortWithinPartitions(task_index, timestamp)
  4. opt_dataset_task_bucket16 : Optimization B - bounded-cardinality partitionBy(dataset_name, task_bucket)
                                 where task_bucket = pmod(task_index, 16) (<= 32 files)
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from pyspark.sql import functions as F

from src.benchmarks.bench_storage_format import check_results
from src.benchmarks.common import (
    aggregate_by_task,
    parser,
    positive_int,
    save_results,
    silver_sample,
    sql_metrics,
    start_spark,
    trials,
)


def _count_files_and_dirs(root: Path) -> tuple[int, int]:
    files = len(list(root.rglob("part-*.parquet")))
    dirs = sum(1 for p in root.rglob("*") if p.is_dir())
    return files, dirs


def run(spark, args, work: Path) -> None:
    source, manifest = silver_sample(spark, args, work / "input")
    task = (
        source.filter(F.col("dataset_name") == args.dataset)
        .groupBy("task_index")
        .count()
        .orderBy(F.desc("count"), "task_index")
        .first()
    )
    if task is None:
        raise ValueError(f"No sample rows for {args.dataset}")
    target_task = int(task.task_index)
    target_bucket = target_task % args.num_buckets

    selected = source.filter(
        (F.col("dataset_name") == args.dataset) & (F.col("task_index") == target_task)
    )
    lo, hi = selected.approxQuantile("timestamp", [0.25, 0.75], 0.001)

    # 1. Flat sorted (Stage 4 baseline)
    flat_name = "flat_sorted"
    base_flat = source.repartition(args.write_partitions, "dataset_name", "task_index").sortWithinPartitions(
        "dataset_name", "task_index", "timestamp"
    )
    base_flat.write.option("compression", "snappy").parquet(str(work / flat_name))

    # 2. Over-partitioned Hive (dataset_name, task_index) (Stage 4 bottleneck)
    hive_name = "hive_dataset_task"
    base_flat.write.option("compression", "snappy").partitionBy("dataset_name", "task_index").parquet(
        str(work / hive_name)
    )

    # 3. Optimization A: Coarse partitionBy(dataset_name) + range-sorted (task_index, timestamp)
    #    Eliminates directory explosion while maximizing Parquet footer/RowGroup min-max skipping.
    coarse_name = "opt_coarse_dataset_sorted"
    (
        source.repartitionByRange(args.write_partitions, "dataset_name", "task_index", "timestamp")
        .sortWithinPartitions("task_index", "timestamp")
        .write.option("compression", "snappy")
        .partitionBy("dataset_name")
        .parquet(str(work / coarse_name))
    )

    # 4. Optimization B: Bounded-cardinality hash-bucketed Hive partition (dataset_name, task_bucket)
    #    Caps partition directories at <= 2 * num_buckets while pruning (num_buckets - 1)/num_buckets of task files.
    bucket_name = f"opt_dataset_task_bucket{args.num_buckets}"
    (
        source.withColumn("task_bucket", F.pmod(F.col("task_index"), F.lit(args.num_buckets)))
        .repartition(args.num_buckets * 2, "dataset_name", "task_bucket")
        .sortWithinPartitions("task_index", "timestamp")
        .write.option("compression", "snappy")
        .partitionBy("dataset_name", "task_bucket")
        .parquet(str(work / bucket_name))
    )

    layouts = (flat_name, hive_name, coarse_name, bucket_name)
    layout_stats = {}
    for layout in layouts:
        f_cnt, d_cnt = _count_files_and_dirs(work / layout)
        layout_stats[layout] = {"files_on_disk": f_cnt, "partition_dirs": d_cnt}

    metadata = {
        "rows": args.frames,
        "dataset": args.dataset,
        "task_index": target_task,
        "task_bucket": target_bucket,
        "num_buckets": args.num_buckets,
        "min_timestamp_inclusive": lo,
        "max_timestamp_inclusive": hi,
        "layout_stats": layout_stats,
        "samples": manifest,
    }
    (args.output_dir / "partition_optimization_sample.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    def query(layout: str):
        frames = spark.read.parquet(str(work / layout))
        cond = (
            (F.col("dataset_name") == args.dataset)
            & (F.col("task_index") == target_task)
            & F.col("timestamp").between(lo, hi)
        )
        if layout == bucket_name:
            cond = cond & (F.col("task_bucket") == target_bucket)
        return aggregate_by_task(frames.filter(cond))

    spark.conf.set("spark.sql.parquet.filterPushdown", "true")
    reference = aggregate_by_task(selected.filter(F.col("timestamp").between(lo, hi))).collect()
    if not reference:
        raise RuntimeError("Reference filter returned no rows")

    # Warm-up & exact numerical parity verification
    for layout in layouts:
        check_results(reference, query(layout).collect())

    rows = []
    for repeat, layout in trials(layouts, args.repeats, args.seed):
        label = f"OptPartition {layout}, trial {repeat}"
        spark.sparkContext.setJobGroup(label, label)
        start = time.perf_counter()
        statement = query(layout)
        result = statement.collect()
        elapsed = time.perf_counter() - start
        check_results(reference, result)
        metrics = sql_metrics(statement)
        if repeat == 1:
            plan = statement._jdf.queryExecution().executedPlan().toString()
            (args.output_dir / f"partition_opt_plan_{layout}.txt").write_text(
                plan + "\n", encoding="utf-8"
            )
        rows.append(
            {
                "layout": layout,
                "trial": repeat,
                "frames": args.frames,
                "files_on_disk": layout_stats[layout]["files_on_disk"],
                "partition_dirs": layout_stats[layout]["partition_dirs"],
                "result_rows": result[0].rows,
                "query_s": elapsed,
                "scan_files": metrics.get("numFiles", 0),
                "scan_file_bytes": metrics.get("filesSize", 0),
                "scan_output_rows": metrics.get("numOutputRows", 0),
                "hive_partitions_read": metrics.get("numPartitions", 0),
            }
        )
        save_results(
            args.output_dir,
            "partition_optimization",
            rows,
            ("layout",),
            (
                "files_on_disk",
                "partition_dirs",
                "result_rows",
                "query_s",
                "scan_files",
                "scan_file_bytes",
                "scan_output_rows",
                "hive_partitions_read",
            ),
        )


def main():
    cli = parser(__doc__)
    cli.set_defaults(output_dir=Path("outputs/stage5_extensions"))
    cli.add_argument("--frames", type=positive_int, default=1_000_000)
    cli.add_argument("--write-partitions", type=positive_int, default=16)
    cli.add_argument("--num-buckets", type=positive_int, default=16)
    cli.add_argument("--dataset", default="taco_play", choices=("taco_play", "droid_1_0_1"))
    args = cli.parse_args()
    spark = start_spark(args, "partition_optimization", adaptive=False)
    try:
        with tempfile.TemporaryDirectory(prefix="opt-partition-", dir=args.work_dir) as work:
            run(spark, args, Path(work))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
