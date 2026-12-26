"""Unit tests for Stage 5 extension benchmarks and advanced MLlib analytics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pyspark.sql import functions as F
from pyspark.sql import types as T

from src.benchmarks.bench_udf_and_aqe import (
    _compute_native_sql,
    _compute_pandas_udf,
    _compute_python_udf,
    _verify_udf_parity,
)
from src.spark_jobs.job5_mllib_advanced import (
    ENHANCED_EXTRA_FEATURE_COLS,
    build_kmeans_features,
    compute_nmi_and_purity,
    extract_enhanced_episode_features,
)
from src.spark_jobs.spark_session import build_spark_session


@pytest.fixture(scope="module")
def spark():
    session = build_spark_session(
        app_name="test-stage5-extensions",
        master="local[2]",
        driver_memory="1g",
        shuffle_partitions=4,
    )
    yield session
    session.stop()


def test_udf_engines_numerical_parity(spark) -> None:
    rows = [
        ("taco_play", 1, 0.5, 0.2, 10.0, 0, [0.1, -0.2, 0.3]),
        ("taco_play", 1, 0.0, 0.0, 0.0, 1, [0.001, 0.0, 0.0]),
        ("droid_1_0_1", 2, 1.2, -0.8, 300.0, 0, [0.5, 0.5, -0.5]),
        ("droid_1_0_1", 2, 0.3, 0.1, 25.0, 0, None),
    ]
    schema = T.StructType(
        [
            T.StructField("dataset_name", T.StringType(), False),
            T.StructField("task_index", T.IntegerType(), False),
            T.StructField("speed", T.DoubleType(), False),
            T.StructField("accel", T.DoubleType(), False),
            T.StructField("jerk", T.DoubleType(), False),
            T.StructField("is_idle", T.IntegerType(), False),
            T.StructField("action_vec", T.ArrayType(T.DoubleType()), True),
        ]
    )
    df = spark.createDataFrame(rows, schema=schema)
    ref = _compute_native_sql(df).collect()
    pd_res = _compute_pandas_udf(df).collect()
    py_res = _compute_python_udf(df).collect()
    _verify_udf_parity(ref, pd_res)
    _verify_udf_parity(ref, py_res)


def test_compute_nmi_and_purity_extremes() -> None:
    # Perfectly separated by dataset => NMI = 1.0, purity = 1.0, pusht_isolation = 100%
    pure_pairs = [(0, "pusht")] * 10 + [(1, "droid_1_0_1")] * 10
    m_pure = compute_nmi_and_purity(pure_pairs)
    assert m_pure["nmi_cluster_dataset"] == 1.0
    assert m_pure["dataset_purity"] == 1.0
    assert m_pure["pusht_isolation_pct"] == 100.0

    # Perfectly mixed => NMI = 0.0, pusht_isolation = 0%
    mixed_pairs = [(0, "pusht"), (0, "droid_1_0_1"), (1, "pusht"), (1, "droid_1_0_1")] * 5
    m_mixed = compute_nmi_and_purity(mixed_pairs)
    assert m_mixed["nmi_cluster_dataset"] == 0.0
    assert m_mixed["pusht_isolation_pct"] == 0.0


def test_per_dataset_zscore_removes_coordinate_scale_shift(spark) -> None:
    # PushT is 100x scale vs DROID; per-dataset Z-score should align both to mean ~0
    rows = []
    for i in range(20):
        rows.append(("pusht", i, 100 + i, 100.0 + i, 10.0, 5000.0 + 50 * i, 0.05, 0.01, 1000.0 + 10 * i, 100.0))
        rows.append(("droid_1_0_1", i, 100 + i, 1.0 + 0.01 * i, 0.1, 50.0 + 0.5 * i, 0.05, 0.01, 1.0 + 0.01 * i, 0.01))
    cols = [
        "dataset_name", "episode_index", "ep_len", "mean_speed", "std_speed",
        "p95_jerk", "idle_ratio", "spike_ratio", "path_length", "bbox_volume",
    ]
    df = spark.createDataFrame(rows, cols)
    out = build_kmeans_features(df, "per_dataset_log_zscore")
    means = out.groupBy("dataset_name").agg(F.avg("z_mean_speed").alias("m")).collect()
    for r in means:
        assert abs(float(r["m"])) < 1e-6


def test_extract_enhanced_episode_features_geometry_and_gripper(spark) -> None:
    # Episode 0: straight line along X from 0->1 with 2 gripper toggles
    rows = []
    for i in range(6):
        x = i * 0.2
        grip = 1.0 if i in (2, 3) else 0.0
        rows.append(("droid_1_0_1", 0, i, 0, True, x, 0.0, 0.1 * i, grip, 0.2 if i > 0 else 0.0, 1.0, 10.0, 0, 0))
    schema = [
        "dataset_name", "episode_index", "frame_index", "task_index", "is_episode_successful",
        "ee_x", "ee_y", "ee_z", "gripper", "ee_step_dist", "speed", "jerk", "is_idle", "is_spike",
    ]
    df = spark.createDataFrame(rows, schema)
    ep = extract_enhanced_episode_features(df).collect()[0]
    for col in ENHANCED_EXTRA_FEATURE_COLS:
        assert col in ep.asDict()
    assert ep["gripper_toggle_count"] == 2
    assert ep["gripper_range"] == pytest.approx(1.0)
    assert ep["z_span"] == pytest.approx(0.5)
    assert ep["net_displacement"] == pytest.approx(float(np.sqrt(1.0**2 + 0.5**2)), rel=1e-4)
