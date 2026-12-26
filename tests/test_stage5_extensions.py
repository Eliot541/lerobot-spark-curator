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
from src.spark_jobs.job6_vla_extension import build_quality_comparison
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


def test_libero_plus_declarative_config_valid() -> None:
    from src.ingest.download_lerobot import build_allow_patterns, load_dataset_config

    cfg = load_dataset_config(Path("config/datasets.yaml"))
    assert "libero_plus" in cfg["datasets"]
    spec = cfg["datasets"]["libero_plus"]
    assert spec["fps"] == 20
    assert spec["columns"]["ee_pos_indices"] == [0, 1, 2]
    assert spec["columns"]["gripper_index"] == 6
    patterns = build_allow_patterns(spec)
    assert any("parquet" in p for p in patterns)
    assert all("video" not in p.lower() for p in patterns)


@pytest.mark.parametrize("already_in_baseline", [False, True])
def test_libero_plus_counted_once(already_in_baseline: bool) -> None:
    metrics = {
        "gold_episode_pct": 100.0, "silver_episode_pct": 0.0, "reject_episode_pct": 0.0,
        "mean_quality_score": 90.0, "mean_s_smooth": 90.0, "mean_s_active": 90.0,
        "mean_s_integrity": 90.0, "mean_s_duration": 90.0,
        "mean_idle_ratio": 0.0, "mean_spike_ratio": 0.0,
    }
    baseline = [{**metrics, "dataset_name": "pusht", "total_episodes": 2, "total_frames": 30}]
    libero = {**metrics, "dataset_name": "libero_plus", "total_episodes": 3, "total_frames": 60}
    if already_in_baseline:
        baseline.append({**libero, "total_episodes": 1, "total_frames": 10})

    rows, totals = build_quality_comparison(baseline, libero)

    assert [row["dataset_name"] for row in rows] == ["pusht", "libero_plus"]
    assert rows[1]["total_frames"] == 60
    assert totals == {"total_datasets": 2, "total_frames": 90, "total_episodes": 5}


def test_producer_late_event_injection() -> None:
    import random
    from datetime import datetime, timezone
    from src.streaming.telemetry_producer import build_batch_records

    pool = [
        {
            "dataset_name": "stanford_hydra_dataset",
            "episode_index": 0,
            "frame_index": i,
            "task_index": 0,
            "ee_x": 0.1,
            "ee_y": 0.2,
            "ee_z": 0.3,
            "speed": 0.5,
            "jerk": 15.0,
            "is_idle": 0,
        }
        for i in range(10)
    ]
    t0 = datetime(2026, 12, 26, 12, 0, 10, tzinfo=timezone.utc)
    recs, _, _ = build_batch_records(
        pool,
        cursor=0,
        batch_size=10,
        robot_ids=["r1", "r2"],
        rng=random.Random(42),
        inject_anomaly_prob=0.0,
        base_time=t0,
        late_event_ratio=0.4,
        late_within_watermark_sec=3.5,
        late_beyond_watermark_sec=8.5,
    )
    tags = [r["injected_fault"] for r in recs]
    assert tags.count("late_within_wm") == 2
    assert tags.count("late_beyond_wm") == 2
    assert tags.count("none") == 6


def test_watermark_exact_accept_and_drop(spark, tmp_path: Path) -> None:
    from src.benchmarks.bench_streaming_stress_watermark import run_single_watermark_experiment
    from src.spark_jobs.job4_streaming_monitor import load_yaml

    cfg = load_yaml(Path("config/thresholds.yaml"))["streaming"]
    res_2s = run_single_watermark_experiment(
        spark, watermark_sec=2, base_cfg=cfg, root=tmp_path / "wm2", events_per_group_batch=10
    )
    assert res_2s["ontime_0s_accept_pct"] == 100.0
    assert res_2s["late_mod_accept_pct"] == 0.0
    assert res_2s["late_sev_accept_pct"] == 0.0

    res_5s = run_single_watermark_experiment(
        spark, watermark_sec=5, base_cfg=cfg, root=tmp_path / "wm5", events_per_group_batch=10
    )
    assert res_5s["ontime_0s_accept_pct"] == 100.0
    assert res_5s["late_mod_accept_pct"] == 100.0
    assert res_5s["late_sev_accept_pct"] == 0.0
    assert res_5s["spark_rows_dropped_by_watermark"] > 0


def test_extract_enhanced_episode_features_prefix_early_warning(spark) -> None:
    # 10-frame episode: first 5 frames smooth & active, last 5 frames idle with gripper toggle
    rows = []
    for i in range(10):
        x = 0.1 * i if i < 5 else 0.4
        grip = 1.0 if i == 7 else 0.0
        idle = 0 if i < 5 else 1
        rows.append(("droid_1_0_1", 0, i, 0, False, x, 0.0, 0.0, grip, 0.1 if 0 < i < 5 else 0.0, 1.0 if i < 5 else 0.0, 5.0, idle, 0))
    schema = [
        "dataset_name", "episode_index", "frame_index", "task_index", "is_episode_successful",
        "ee_x", "ee_y", "ee_z", "gripper", "ee_step_dist", "speed", "jerk", "is_idle", "is_spike",
    ]
    df = spark.createDataFrame(rows, schema)
    ep_half = extract_enhanced_episode_features(df, prefix_ratio=0.5).collect()[0]
    ep_full = extract_enhanced_episode_features(df, prefix_ratio=1.0).collect()[0]

    assert ep_half["ep_len"] == 5
    assert ep_half["idle_ratio"] == pytest.approx(0.0)
    assert ep_half["gripper_toggle_count"] == 0
    assert ep_full["ep_len"] == 10
    assert ep_full["idle_ratio"] == pytest.approx(0.5)
    assert ep_full["gripper_toggle_count"] == 2


def test_what_if_simulator_exact_job2_rounding_and_normalization() -> None:
    import pandas as pd
    from dashboard.stage5_panel import compute_what_if_metrics, normalize_weights

    assert normalize_weights(0.0, 0.0, 0.0, 0.0) == (0.35, 0.30, 0.20, 0.15)
    nw = normalize_weights(2.0, 2.0, 1.0, 0.0)
    assert sum(nw) == pytest.approx(1.0)

    # Boundary row: 0.35*74.28 + 0.30*90.0 + 0.20*100.0 + 0.15*46.66 = 79.997 -> rounds to 80.00 (Gold)
    df = pd.DataFrame(
        [
            {"episode_index": 1, "s_smooth": 74.28, "s_active": 90.0, "s_integrity": 100.0, "s_duration": 46.66, "is_episode_successful": False},
            {"episode_index": 2, "s_smooth": 95.0, "s_active": 95.0, "s_integrity": 100.0, "s_duration": 100.0, "is_episode_successful": True},
            {"episode_index": 3, "s_smooth": 50.0, "s_active": 40.0, "s_integrity": 80.0, "s_duration": 50.0, "is_episode_successful": False},
        ]
    )
    res = compute_what_if_metrics(df, (0.35, 0.30, 0.20, 0.15), gold_threshold=80.0)
    assert res["gold_episodes"] == 2
    assert res["non_gold_episodes"] == 1
    assert res["non_gold_failures_caught"] == 1
    assert res["failure_capture_recall_pct"] == 50.0
