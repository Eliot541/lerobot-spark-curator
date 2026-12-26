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
import shutil
import tempfile
import time
from pathlib import Path
from statistics import mean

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


def _sanitize_manifest(manifest: dict) -> dict:
    """Strip host-specific home directory prefixes from sample paths before persisting JSON."""
    clean = {}
    for ds_name, entries in manifest.items():
        clean[ds_name] = [
            {
                **e,
                "source": (
                    "silver/" + str(e["source"]).split("/silver/", 1)[1]
                    if "/silver/" in str(e.get("source", ""))
                    else Path(str(e.get("source", ""))).name
                ),
            }
            for e in entries
        ]
    return clean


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
        "samples": _sanitize_manifest(manifest),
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


def _write_layout(source, layout: str, dest: Path, write_partitions: int, num_buckets: int) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    if layout == "flat_sorted":
        (
            source.repartition(write_partitions, "dataset_name", "task_index")
            .sortWithinPartitions("dataset_name", "task_index", "timestamp")
            .write.option("compression", "snappy")
            .parquet(str(dest))
        )
    elif layout == "hive_dataset_task":
        (
            source.repartition(write_partitions, "dataset_name", "task_index")
            .sortWithinPartitions("dataset_name", "task_index", "timestamp")
            .write.option("compression", "snappy")
            .partitionBy("dataset_name", "task_index")
            .parquet(str(dest))
        )
    elif layout == "opt_coarse_dataset_sorted":
        (
            source.repartitionByRange(write_partitions, "dataset_name", "task_index", "timestamp")
            .sortWithinPartitions("task_index", "timestamp")
            .write.option("compression", "snappy")
            .partitionBy("dataset_name")
            .parquet(str(dest))
        )
    elif layout == f"opt_dataset_task_bucket{num_buckets}":
        (
            source.withColumn("task_bucket", F.pmod(F.col("task_index"), F.lit(num_buckets)))
            .repartition(num_buckets * 2, "dataset_name", "task_bucket")
            .sortWithinPartitions("task_index", "timestamp")
            .write.option("compression", "snappy")
            .partitionBy("dataset_name", "task_bucket")
            .parquet(str(dest))
        )
    else:
        raise ValueError(f"Unsupported layout: {layout}")


def run_total_cost(spark, args, work: Path) -> None:
    """Measure write/rewrite cost + single-task point query + cross-task full-dataset scan + break-even."""
    source, manifest = silver_sample(spark, args, work / "input_tc")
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

    bucket_name = f"opt_dataset_task_bucket{args.num_buckets}"
    layouts = ("flat_sorted", "hive_dataset_task", "opt_coarse_dataset_sorted", bucket_name)

    spark.conf.set("spark.sql.parquet.filterPushdown", "true")
    ref_point = aggregate_by_task(selected.filter(F.col("timestamp").between(lo, hi))).collect()
    ref_full = sorted(
        aggregate_by_task(source.filter(F.col("dataset_name") == args.dataset)).collect(),
        key=lambda r: (r.dataset_name, r.task_index),
    )
    if not ref_point or not ref_full:
        raise RuntimeError("Reference queries returned no rows")

    # Warm-up Spark write/read paths once
    _write_layout(source, "flat_sorted", work / "tc_warmup", args.write_partitions, args.num_buckets)
    shutil.rmtree(work / "tc_warmup")

    rows = []
    for repeat, layout in trials(layouts, args.repeats, args.seed):
        dest = work / f"tc_{layout}_t{repeat}"
        spark.sparkContext.setJobGroup(f"TotalCost Write {layout} t{repeat}", layout)
        t0 = time.perf_counter()
        _write_layout(source, layout, dest, args.write_partitions, args.num_buckets)
        write_s = time.perf_counter() - t0
        f_cnt, d_cnt = _count_files_and_dirs(dest)

        # Query 1: Single-task point query
        spark.sparkContext.setJobGroup(f"TotalCost Point {layout} t{repeat}", layout)
        t1 = time.perf_counter()
        df_p = spark.read.parquet(str(dest))
        cond = (
            (F.col("dataset_name") == args.dataset)
            & (F.col("task_index") == target_task)
            & F.col("timestamp").between(lo, hi)
        )
        if layout == bucket_name:
            cond = cond & (F.col("task_bucket") == target_bucket)
        stmt_p = aggregate_by_task(df_p.filter(cond))
        res_p = stmt_p.collect()
        point_s = time.perf_counter() - t1
        check_results(ref_point, res_p)
        m_point = sql_metrics(stmt_p)

        # Query 2: Cross-task full-dataset aggregation scan (no task_index/task_bucket filter)
        spark.sparkContext.setJobGroup(f"TotalCost FullScan {layout} t{repeat}", layout)
        t2 = time.perf_counter()
        df_f = spark.read.parquet(str(dest))
        stmt_f = aggregate_by_task(df_f.filter(F.col("dataset_name") == args.dataset))
        res_f = stmt_f.collect()
        full_s = time.perf_counter() - t2
        check_results(ref_full, sorted(res_f, key=lambda r: (r.dataset_name, r.task_index)))
        m_full = sql_metrics(stmt_f)

        shutil.rmtree(dest)

        rows.append(
            {
                "layout": layout,
                "trial": repeat,
                "frames": args.frames,
                "files_on_disk": f_cnt,
                "partition_dirs": d_cnt,
                "write_s": write_s,
                "point_query_s": point_s,
                "point_scan_files": m_point.get("numFiles", 0),
                "point_scan_bytes": m_point.get("filesSize", 0),
                "full_scan_s": full_s,
                "full_scan_files": m_full.get("numFiles", 0),
                "full_scan_bytes": m_full.get("filesSize", 0),
                "full_scan_tasks": len(res_f),
            }
        )
        print(
            f"[TC] {layout:<26} t={repeat} | write={write_s:.2f}s | point={point_s:.3f}s "
            f"| full_scan={full_s:.3f}s (files={m_full.get('numFiles', 0)})",
            flush=True,
        )
        save_results(
            args.output_dir,
            "partition_total_cost",
            rows,
            ("layout",),
            (
                "files_on_disk",
                "partition_dirs",
                "write_s",
                "point_query_s",
                "point_scan_files",
                "point_scan_bytes",
                "full_scan_s",
                "full_scan_files",
                "full_scan_bytes",
            ),
        )

    # Compute break-even & multi-query total cost matrix
    by_layout: dict[str, dict[str, float]] = {}
    for layout in layouts:
        sub = [r for r in rows if r["layout"] == layout]
        by_layout[layout] = {
            "write_s_mean": round(mean(r["write_s"] for r in sub), 4),
            "point_query_s_mean": round(mean(r["point_query_s"] for r in sub), 4),
            "full_scan_s_mean": round(mean(r["full_scan_s"] for r in sub), 4),
            "files_on_disk": int(sub[0]["files_on_disk"]),
            "point_scan_mib": round(mean(r["point_scan_bytes"] for r in sub) / (1024 * 1024), 3),
            "full_scan_mib": round(mean(r["full_scan_bytes"] for r in sub) / (1024 * 1024), 3),
        }

    def _breakeven(candidate: str, baseline: str, query_key: str) -> dict[str, float | str]:
        dw = by_layout[candidate]["write_s_mean"] - by_layout[baseline]["write_s_mean"]
        dq = by_layout[baseline][query_key] - by_layout[candidate][query_key]
        if dw <= 0 and dq >= 0:
            return {"status": "strictly_dominates", "delta_write_s": round(dw, 4), "per_query_saving_s": round(dq, 4), "queries_to_breakeven": 0.0}
        if dq <= 1e-6:
            return {"status": "never_breaks_even", "delta_write_s": round(dw, 4), "per_query_saving_s": round(dq, 4), "queries_to_breakeven": -1.0}
        return {
            "status": "breaks_even",
            "delta_write_s": round(dw, 4),
            "per_query_saving_s": round(dq, 4),
            "queries_to_breakeven": round(dw / dq, 2),
        }

    horizons = {}
    for n_q in (1, 5, 10, 25, 50, 100):
        horizons[str(n_q)] = {
            layout: {
                "write_plus_n_point_s": round(v["write_s_mean"] + n_q * v["point_query_s_mean"], 3),
                "write_plus_n_full_s": round(v["write_s_mean"] + n_q * v["full_scan_s_mean"], 3),
            }
            for layout, v in by_layout.items()
        }

    breakeven_report = {
        "frames": args.frames,
        "dataset": args.dataset,
        "target_task": target_task,
        "num_buckets": args.num_buckets,
        "samples": _sanitize_manifest(manifest),
        "layouts": by_layout,
        "breakeven_point_query": {
            "bucket16_vs_hive": _breakeven(bucket_name, "hive_dataset_task", "point_query_s_mean"),
            "coarse_vs_hive": _breakeven("opt_coarse_dataset_sorted", "hive_dataset_task", "point_query_s_mean"),
            "bucket16_vs_flat": _breakeven(bucket_name, "flat_sorted", "point_query_s_mean"),
            "coarse_vs_flat": _breakeven("opt_coarse_dataset_sorted", "flat_sorted", "point_query_s_mean"),
        },
        "breakeven_full_scan": {
            "bucket16_vs_hive": _breakeven(bucket_name, "hive_dataset_task", "full_scan_s_mean"),
            "coarse_vs_flat": _breakeven("opt_coarse_dataset_sorted", "flat_sorted", "full_scan_s_mean"),
            "bucket16_vs_flat": _breakeven(bucket_name, "flat_sorted", "full_scan_s_mean"),
        },
        "total_cost_horizons": horizons,
    }
    (args.output_dir / "partition_total_cost_breakeven.json").write_text(
        json.dumps(breakeven_report, indent=2) + "\n", encoding="utf-8"
    )


def main():
    cli = parser(__doc__)
    cli.set_defaults(output_dir=Path("outputs/stage5_extensions"))
    cli.add_argument("--mode", choices=("point", "total_cost", "all"), default="point")
    cli.add_argument("--frames", type=positive_int, default=1_000_000)
    cli.add_argument("--write-partitions", type=positive_int, default=16)
    cli.add_argument("--num-buckets", type=positive_int, default=16)
    cli.add_argument("--dataset", default="taco_play", choices=("taco_play", "droid_1_0_1"))
    args = cli.parse_args()
    spark = start_spark(args, f"partition_optimization_{args.mode}", adaptive=False)
    try:
        with tempfile.TemporaryDirectory(prefix="opt-partition-", dir=args.work_dir) as work:
            if args.mode in ("point", "all"):
                run(spark, args, Path(work))
            if args.mode in ("total_cost", "all"):
                run_total_cost(spark, args, Path(work))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
