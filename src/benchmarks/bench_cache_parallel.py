"""Benchmark SQL caching, shuffle parallelism, and production ETL scaling."""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import time
from pathlib import Path

from pyspark import StorageLevel
from pyspark.sql import functions as F

from src.benchmarks.common import (
    aggregate_by_task,
    copy_parquet_prefix,
    int_list,
    parser,
    positive_int,
    save_results,
    silver_sample,
    start_spark,
    trials,
)
from src.spark_jobs.job1_etl_clean import load_yaml, run_etl_for_dataset

LOG = logging.getLogger(__name__)
DATASET = "droid_1_0_1"


def run_scaling(spark, args, work: Path) -> None:
    spec = load_yaml(args.datasets_config)["datasets"][DATASET]
    thresholds = load_yaml(args.thresholds_config)
    source = args.raw_dir / DATASET
    slices = {}
    manifest = {}
    for size in args.sizes:
        raw = work / str(size)
        manifest[str(size)] = copy_parquet_prefix(
            sorted((source / "data").rglob("*.parquet")), raw / DATASET / "data" / "chunk-000", size
        )
        (raw / DATASET / "meta").symlink_to((source / "meta").resolve(), target_is_directory=True)
        slices[size] = raw
    (args.output_dir / "etl_scaling_samples.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    # Warm Spark's JVM and the complete production path on the smallest cohort.
    warm = work / "warm"
    run_etl_for_dataset(spark, DATASET, spec, thresholds, slices[min(slices)], warm)
    shutil.rmtree(warm)
    rows = []
    for repeat, size in trials(args.sizes, args.repeats, args.seed):
        label = f"ETL {size} frames, trial {repeat}"
        spark.sparkContext.setJobGroup(label, label)
        destination = work / f"silver-{size}-{repeat}"
        start = time.perf_counter()
        metrics = run_etl_for_dataset(spark, DATASET, spec, thresholds, slices[size], destination)
        elapsed = time.perf_counter() - start
        if metrics["raw_frames"] != size or metrics["silver_frames"] <= 0:
            raise RuntimeError(f"ETL produced unexpected counts: {metrics}")
        rows.append({"frames": size, "trial": repeat, "elapsed_s": elapsed,
                     "frames_per_s": size / elapsed, "silver_frames": metrics["silver_frames"]})
        save_results(args.output_dir, "etl_scaling", rows, ("frames",),
                     ("elapsed_s", "frames_per_s", "silver_frames"))
        shutil.rmtree(destination)
        LOG.info("%s: %.2f s", label, elapsed)


def quality_queries(frame):
    return (
        ("by_task", aggregate_by_task(frame)),
        ("by_episode", frame.groupBy("dataset_name", "episode_index").agg(
            F.avg("speed"), F.sum("is_idle"), F.max("jerk")
        )),
        ("anomalies_by_dataset", frame.groupBy("dataset_name").agg(
            F.sum("is_spike"), F.sum("is_time_break"), F.avg("action_delta_l2")
        )),
    )


def run_cache_shuffle(spark, args, work: Path) -> None:
    _, manifest = silver_sample(spark, args, work / "input")
    (args.output_dir / "cache_shuffle_samples.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    base = str(work / "input")
    quality_queries(spark.read.parquet(base))[0][1].collect()
    rows = []
    for repeat, case in trials(("uncached", "cached"), args.repeats, args.seed):
        label = f"Quality queries {case}, trial {repeat}"
        spark.sparkContext.setJobGroup(label, label)
        frame = spark.read.parquet(base)
        fill_s = 0.0
        try:
            if case == "cached":
                start = time.perf_counter()
                frame.persist(StorageLevel.MEMORY_AND_DISK).count()
                fill_s = time.perf_counter() - start
            query_times = {}
            for query_name, query in quality_queries(frame):
                start = time.perf_counter()
                result = query.collect()
                query_times[f"{query_name}_s"] = time.perf_counter() - start
                if not result:
                    raise RuntimeError(f"No results for {query_name}")
            total_s = sum(query_times.values())
            rows.append({"mode": case, "trial": repeat, "frames": args.frames, **query_times,
                         "fill_s": fill_s, "query_total_s": total_s, "total_with_fill_s": total_s + fill_s})
            save_results(args.output_dir, "cache", rows, ("mode",), (
                "by_task_s", "by_episode_s", "anomalies_by_dataset_s", "fill_s",
                "query_total_s", "total_with_fill_s",
            ))
        finally:
            if case == "cached":
                frame.unpersist(blocking=True)

    rows = []
    for repeat, partitions in trials(args.partitions, args.repeats, args.seed):
        label = f"Shuffle {partitions} partitions, trial {repeat}"
        spark.sparkContext.setJobGroup(label, label)
        spark.conf.set("spark.sql.shuffle.partitions", partitions)
        # Group by episode to exercise an actual shuffle across thousands of groups.
        query = quality_queries(spark.read.parquet(base))[1][1]
        start = time.perf_counter()
        groups = len(query.collect())
        elapsed = time.perf_counter() - start
        if not groups:
            raise RuntimeError("Shuffle aggregation returned no groups")
        rows.append({"partitions": partitions, "trial": repeat, "frames": args.frames,
                     "elapsed_s": elapsed, "episode_groups": groups})
        save_results(args.output_dir, "shuffle", rows, ("partitions",), ("elapsed_s", "episode_groups"))


def main() -> None:
    cli = parser(__doc__)
    cli.add_argument("--mode", choices=("scale", "cache-shuffle"), required=True)
    cli.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    cli.add_argument("--datasets-config", type=Path, default=Path("config/datasets.yaml"))
    cli.add_argument("--thresholds-config", type=Path, default=Path("config/thresholds.yaml"))
    cli.add_argument("--sizes", type=int_list, default=[100_000, 500_000, 1_000_000, 3_000_000])
    cli.add_argument("--frames", type=positive_int, default=1_000_000)
    cli.add_argument("--partitions", type=int_list, default=[4, 16, 64, 200])
    args = cli.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    spark = start_spark(args, args.mode, adaptive=args.mode == "scale")
    try:
        with tempfile.TemporaryDirectory(prefix=f"{args.mode}-", dir=args.work_dir) as directory:
            if args.mode == "scale":
                run_scaling(spark, args, Path(directory))
            else:
                run_cache_shuffle(spark, args, Path(directory))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
