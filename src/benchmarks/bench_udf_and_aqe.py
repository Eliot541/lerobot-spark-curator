"""Stage 5 Extension Benchmark 1B: Catalyst Native SQL vs UDFs & AQE Skew Mitigation.

Provides quantitative proof for two core Spark architectural claims:
  1. Mode `udf`: Native Catalyst/Tungsten Spark SQL vs. Vectorized Pandas Arrow UDF vs.
     Row-by-Row Python UDF computing identical kinematic intensity + action-vector L2 norm
     and anomaly flags on real Silver frames.
  2. Mode `aqe`: Adaptive Query Execution (AQE On vs. Off) under Spark's default 200
     shuffle partitions on real cross-dataset skew (DROID >> Taco Play >> PushT), measuring
     skewed SortMergeJoin + task-level rollup latency and post-shuffle partition coalescing.
"""

from __future__ import annotations

import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql import types as T

from src.benchmarks.common import (
    copy_parquet_prefix,
    parser,
    positive_int,
    save_results,
    silver_sample,
    start_spark,
    trials,
)


def _compute_native_sql(df: DataFrame) -> DataFrame:
    """Pure JVM Catalyst/Tungsten higher-order array + kinematic expression pipeline."""
    action_sq_sum = F.aggregate(
        F.coalesce(F.col("action_vec"), F.array().cast("array<double>")),
        F.lit(0.0),
        lambda acc, x: acc + F.coalesce(x, F.lit(0.0)) * F.coalesce(x, F.lit(0.0)),
    )
    action_l2 = F.sqrt(action_sq_sum)
    kin_energy = (
        F.lit(0.5) * F.col("speed") * F.col("speed")
        + F.lit(0.01) * F.abs(F.col("accel"))
        + F.lit(0.001) * F.col("jerk")
    )
    anomaly_flag = F.when(
        (F.col("jerk") > F.lit(250.0))
        | ((F.col("is_idle") == F.lit(1)) & (action_l2 < F.lit(0.01))),
        F.lit(1),
    ).otherwise(F.lit(0))
    return (
        df.withColumn("action_l2", action_l2)
        .withColumn("kin_energy", kin_energy)
        .withColumn("anomaly_flag", anomaly_flag)
        .groupBy("dataset_name", "task_index")
        .agg(
            F.count("*").alias("rows"),
            F.avg("action_l2").alias("mean_action_l2"),
            F.avg("kin_energy").alias("mean_kin_energy"),
            F.sum("anomaly_flag").alias("anomaly_frames"),
        )
    )


_PY_ROW_SCHEMA = T.StructType(
    [
        T.StructField("action_l2", T.DoubleType(), True),
        T.StructField("kin_energy", T.DoubleType(), True),
        T.StructField("anomaly_flag", T.IntegerType(), True),
    ]
)


@F.pandas_udf(_PY_ROW_SCHEMA)
def _pandas_batch_metrics(
    speed: pd.Series,
    accel: pd.Series,
    jerk: pd.Series,
    is_idle: pd.Series,
    action_series: pd.Series,
) -> pd.DataFrame:
    sp = speed.fillna(0.0).to_numpy(dtype=np.float64)
    ac = accel.fillna(0.0).to_numpy(dtype=np.float64)
    jk = jerk.fillna(0.0).to_numpy(dtype=np.float64)
    idle = is_idle.fillna(0).to_numpy(dtype=np.int32)
    ke = 0.5 * (sp ** 2) + 0.01 * np.abs(ac) + 0.001 * jk

    l2 = np.empty(len(action_series), dtype=np.float64)
    for i, arr in enumerate(action_series):
        if arr is None or len(arr) == 0:
            l2[i] = 0.0
        else:
            v = np.asarray(arr, dtype=np.float64)
            v = np.nan_to_num(v, nan=0.0)
            l2[i] = math.sqrt(float(np.dot(v, v)))

    flags = np.where((jk > 250.0) | ((idle == 1) & (l2 < 0.01)), 1, 0).astype(np.int32)
    return pd.DataFrame({"action_l2": l2, "kin_energy": ke, "anomaly_flag": flags})


def _compute_pandas_udf(df: DataFrame) -> DataFrame:
    """Single-pass Arrow-backed Pandas UDF implementation (1-to-1 with Python Row UDF)."""
    return (
        df.withColumn(
            "_m",
            _pandas_batch_metrics(
                F.col("speed"),
                F.col("accel"),
                F.col("jerk"),
                F.col("is_idle"),
                F.col("action_vec"),
            ),
        )
        .groupBy("dataset_name", "task_index")
        .agg(
            F.count("*").alias("rows"),
            F.avg("_m.action_l2").alias("mean_action_l2"),
            F.avg("_m.kin_energy").alias("mean_kin_energy"),
            F.sum("_m.anomaly_flag").alias("anomaly_frames"),
        )
    )


def _py_row_metrics(speed, accel, jerk, is_idle, action_vec):
    sq = 0.0
    if action_vec:
        for x in action_vec:
            if x is not None and not math.isnan(x):
                sq += x * x
    l2 = math.sqrt(sq)
    sp = float(speed) if speed is not None else 0.0
    ac = float(accel) if accel is not None else 0.0
    jk = float(jerk) if jerk is not None else 0.0
    ke = 0.5 * sp * sp + 0.01 * abs(ac) + 0.001 * jk
    flag = 1 if (jk > 250.0 or (int(is_idle or 0) == 1 and l2 < 0.01)) else 0
    return (l2, ke, flag)


_py_row_udf = F.udf(_py_row_metrics, _PY_ROW_SCHEMA)


def _compute_python_udf(df: DataFrame) -> DataFrame:
    """Standard row-at-a-time Python UDF (demonstrating JVM<->Python serialization overhead)."""
    return (
        df.withColumn(
            "_m",
            _py_row_udf(
                F.col("speed"),
                F.col("accel"),
                F.col("jerk"),
                F.col("is_idle"),
                F.col("action_vec"),
            ),
        )
        .groupBy("dataset_name", "task_index")
        .agg(
            F.count("*").alias("rows"),
            F.avg("_m.action_l2").alias("mean_action_l2"),
            F.avg("_m.kin_energy").alias("mean_kin_energy"),
            F.sum("_m.anomaly_flag").alias("anomaly_frames"),
        )
    )


def _verify_udf_parity(reference: list, candidate: list) -> None:
    ref_map = {(r.dataset_name, int(r.task_index)): r for r in reference}
    cand_map = {(r.dataset_name, int(r.task_index)): r for r in candidate}
    if set(ref_map) != set(cand_map):
        raise AssertionError(f"Key mismatch: ref={len(ref_map)}, cand={len(cand_map)}")
    for key, ref_row in ref_map.items():
        c_row = cand_map[key]
        if int(ref_row.rows) != int(c_row.rows) or int(ref_row.anomaly_frames) != int(c_row.anomaly_frames):
            raise AssertionError(f"Count mismatch at {key}: {ref_row} vs {c_row}")
        for col in ("mean_action_l2", "mean_kin_energy"):
            if not math.isclose(float(ref_row[col]), float(c_row[col]), rel_tol=1e-5, abs_tol=1e-6):
                raise AssertionError(f"Float mismatch {col} at {key}: {ref_row[col]} vs {c_row[col]}")


def run_udf_benchmark(spark, args, work: Path) -> None:
    args_for_sample = type("SampleArgs", (), {"silver_dir": args.silver_dir, "frames": args.udf_frames})()
    source, manifest = silver_sample(spark, args_for_sample, work / "udf_input")
    # Write a clean 16-partition Parquet input so all 3 engines read the exact same files
    prepared_path = work / "udf_prepared"
    (
        source.select("dataset_name", "task_index", "speed", "accel", "jerk", "is_idle", "action_vec")
        .repartition(16)
        .write.option("compression", "snappy")
        .parquet(str(prepared_path))
    )
    (args.output_dir / "udf_benchmark_sample.json").write_text(
        json.dumps({"frames": args.udf_frames, "samples": manifest}, indent=2) + "\n",
        encoding="utf-8",
    )

    engines = {
        "native_spark_sql": _compute_native_sql,
        "pandas_arrow_udf": _compute_pandas_udf,
        "python_row_udf": _compute_python_udf,
    }

    # Warm-up & numerical equivalence check
    reference = _compute_native_sql(spark.read.parquet(str(prepared_path))).collect()
    for name, fn in engines.items():
        if name != "native_spark_sql":
            _verify_udf_parity(reference, fn(spark.read.parquet(str(prepared_path))).collect())

    rows = []
    for repeat, name in trials(tuple(engines), args.repeats, args.seed):
        label = f"UDF {name}, trial {repeat}"
        spark.sparkContext.setJobGroup(label, label)
        start = time.perf_counter()
        stmt = engines[name](spark.read.parquet(str(prepared_path)))
        result = stmt.collect()
        elapsed = time.perf_counter() - start
        _verify_udf_parity(reference, result)
        if repeat == 1:
            plan = stmt._jdf.queryExecution().executedPlan().toString()
            (args.output_dir / f"udf_plan_{name}.txt").write_text(plan + "\n", encoding="utf-8")
        rows.append(
            {
                "engine": name,
                "trial": repeat,
                "frames": args.udf_frames,
                "groups": len(result),
                "elapsed_s": elapsed,
                "frames_per_s": args.udf_frames / elapsed,
            }
        )
        save_results(
            args.output_dir,
            "udf_comparison",
            rows,
            ("engine",),
            ("groups", "elapsed_s", "frames_per_s"),
        )


def _prepare_skewed_dataset(spark, silver_dir: Path, work: Path, max_droid_frames: int) -> dict:
    """Build a realistic cross-dataset skewed Silver pool preserving extreme dataset imbalance."""
    out_dir = work / "aqe_skewed_input"
    out_dir.mkdir()
    counts = {}
    for ds_name, limit in (("pusht", None), ("taco_play", None), ("droid_1_0_1", max_droid_frames)):
        part_dir = silver_dir / f"dataset_name={ds_name}"
        files = sorted(part_dir.glob("*.parquet"))
        if not files:
            continue
        avail = sum(pq.ParquetFile(p).metadata.num_rows for p in files)
        take = avail if limit is None else min(avail, limit)
        copy_parquet_prefix(files, out_dir / f"dataset_name={ds_name}", take)
        counts[ds_name] = take
    if len(counts) < 2:
        raise ValueError(f"Need at least 2 datasets in {silver_dir} for skew benchmark, found {counts}")
    return counts


def _aqe_skew_workload(spark, input_dir: Path) -> DataFrame:
    """Skewed dataset+task SortMergeJoin + skewed dataset aggregation under default 200 partitions."""
    frames = spark.read.parquet(str(input_dir))
    # Build a dataset-level stats table and force SortMergeJoin (no broadcast) to expose skew + 200-partition shuffle
    ds_stats = frames.groupBy("dataset_name").agg(
        F.avg("speed").alias("ds_avg_speed"),
        F.avg("jerk").alias("ds_avg_jerk"),
        F.count("*").alias("ds_total_frames"),
    )
    joined = frames.join(ds_stats, on="dataset_name", how="inner")
    return joined.groupBy("dataset_name", "episode_index").agg(
        F.count("*").alias("ep_frames"),
        F.avg(F.col("speed") - F.col("ds_avg_speed")).alias("mean_centered_speed"),
        F.max(F.col("jerk") / F.greatest(F.col("ds_avg_jerk"), F.lit(1e-6))).alias("max_rel_jerk"),
    )


def _inspect_aqe_plan(stmt: DataFrame, plan_text: str) -> tuple[int, int]:
    """Read actual executed AQEShuffleRead count and final partition count safely."""
    import re
    aqe_reads = len(re.findall(r"AQEShuffleRead", plan_text))
    # Walk Java plan safely (never use hasattr on Py4J JavaObject!)
    partition_counts: list[int] = []
    try:
        root = stmt._jdf.queryExecution().executedPlan()
        if "AdaptiveSparkPlan" in root.nodeName():
            root = root.executedPlan()

        def walk(node):
            name = node.nodeName()
            if "AQEShuffleRead" in name or "Exchange" in name:
                metrics = node.metrics()
                if metrics.contains("numPartitions"):
                    partition_counts.append(int(metrics.apply("numPartitions").value()))
            children = node.children().iterator()
            while children.hasNext():
                walk(children.next())

        walk(root)
    except Exception:
        pass
    final_parts = partition_counts[0] if partition_counts else 0
    return aqe_reads, final_parts


def run_aqe_benchmark(spark, args, work: Path) -> None:
    counts = _prepare_skewed_dataset(spark, args.silver_dir, work, args.aqe_droid_frames)
    total_frames = sum(counts.values())
    skew_ratio = max(counts.values()) / max(min(counts.values()), 1)
    input_dir = work / "aqe_skewed_input"

    (args.output_dir / "aqe_skew_sample.json").write_text(
        json.dumps(
            {
                "dataset_frames": counts,
                "total_frames": total_frames,
                "max_to_min_skew_ratio": round(skew_ratio, 2),
                "initial_shuffle_partitions": args.aqe_shuffle_partitions,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    modes = ("aqe_off", "aqe_on_coalesce_skew", "aqe_on_full")

    def configure(mode: str) -> None:
        spark.conf.set("spark.sql.shuffle.partitions", str(args.aqe_shuffle_partitions))
        spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")
        if mode == "aqe_off":
            spark.conf.set("spark.sql.adaptive.enabled", "false")
            spark.conf.set("spark.sql.adaptive.coalescePartitions.enabled", "false")
            spark.conf.set("spark.sql.adaptive.skewJoin.enabled", "false")
            spark.conf.set("spark.sql.adaptive.autoBroadcastJoinThreshold", "-1")
        elif mode == "aqe_on_coalesce_skew":
            spark.conf.set("spark.sql.adaptive.enabled", "true")
            spark.conf.set("spark.sql.adaptive.coalescePartitions.enabled", "true")
            spark.conf.set("spark.sql.adaptive.skewJoin.enabled", "true")
            spark.conf.set("spark.sql.adaptive.autoBroadcastJoinThreshold", "-1")
            spark.conf.set("spark.sql.adaptive.advisoryPartitionSizeInBytes", "16777216")
        else:
            spark.conf.set("spark.sql.adaptive.enabled", "true")
            spark.conf.set("spark.sql.adaptive.coalescePartitions.enabled", "true")
            spark.conf.set("spark.sql.adaptive.skewJoin.enabled", "true")
            spark.conf.set("spark.sql.adaptive.autoBroadcastJoinThreshold", "10485760")
            spark.conf.set("spark.sql.adaptive.advisoryPartitionSizeInBytes", "16777216")

    # Warm-up & verify exact row count parity
    configure("aqe_off")
    ref_count = _aqe_skew_workload(spark, input_dir).count()
    for mode in modes[1:]:
        configure(mode)
        cnt = _aqe_skew_workload(spark, input_dir).count()
        if cnt != ref_count:
            raise AssertionError(f"AQE episode count mismatch for {mode}: {cnt} vs {ref_count}")

    rows = []
    for repeat, mode in trials(modes, args.repeats, args.seed):
        configure(mode)
        label = f"AQE {mode}, trial {repeat}"
        spark.sparkContext.setJobGroup(label, label)
        start = time.perf_counter()
        stmt = _aqe_skew_workload(spark, input_dir)
        ep_rows = stmt.collect()
        elapsed = time.perf_counter() - start
        ep_count = len(ep_rows)
        if ep_count != ref_count:
            raise AssertionError(f"AQE row count mismatch: {ep_count} vs {ref_count}")
        plan = stmt._jdf.queryExecution().executedPlan().toString()
        aqe_reads, final_parts = _inspect_aqe_plan(stmt, plan)
        if final_parts == 0:
            final_parts = args.aqe_shuffle_partitions
        if repeat == 1:
            (args.output_dir / f"aqe_plan_{mode}.txt").write_text(plan + "\n", encoding="utf-8")
        rows.append(
            {
                "mode": mode,
                "trial": repeat,
                "total_frames": total_frames,
                "initial_shuffle_partitions": args.aqe_shuffle_partitions,
                "final_partitions": final_parts,
                "aqe_shuffle_reads": aqe_reads,
                "episodes": ep_count,
                "elapsed_s": elapsed,
                "frames_per_s": total_frames / elapsed,
            }
        )
        save_results(
            args.output_dir,
            "aqe_skew",
            rows,
            ("mode",),
            ("initial_shuffle_partitions", "final_partitions", "aqe_shuffle_reads", "elapsed_s", "frames_per_s"),
        )


def main():
    cli = parser(__doc__)
    cli.set_defaults(output_dir=Path("outputs/stage5_extensions"))
    cli.add_argument("--mode", choices=("udf", "aqe", "all"), default="all")
    cli.add_argument("--udf-frames", type=positive_int, default=500_000)
    cli.add_argument("--aqe-droid-frames", type=positive_int, default=2_000_000)
    cli.add_argument("--aqe-shuffle-partitions", type=positive_int, default=200)
    args = cli.parse_args()
    spark = start_spark(args, f"udf_aqe_{args.mode}", adaptive=True)
    try:
        with tempfile.TemporaryDirectory(prefix="udf-aqe-", dir=args.work_dir) as work:
            if args.mode in ("udf", "all"):
                run_udf_benchmark(spark, args, Path(work))
            if args.mode in ("aqe", "all"):
                run_aqe_benchmark(spark, args, Path(work))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
