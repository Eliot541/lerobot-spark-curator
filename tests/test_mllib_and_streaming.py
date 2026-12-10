"""Unit tests for Spark Job 3 (MLlib clustering & classification) and Job 4 (Structured Streaming)."""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from pyspark.sql import functions as F

from src.spark_jobs.job3_mllib_analysis import (
    RAW_FEATURE_COLS,
    prepare_ml_features,
    run_classification_benchmark,
    run_kmeans_sweep,
)
from src.spark_jobs.job4_streaming_monitor import run_streaming_monitor
from src.spark_jobs.spark_session import build_spark_session
from src.streaming.telemetry_producer import build_batch_records, write_batch_atomic


@pytest.fixture(scope="module")
def spark():
    session = build_spark_session(
        app_name="test-mllib-and-streaming",
        master="local[2]",
        driver_memory="2g",
        shuffle_partitions=4,
    )
    yield session
    session.stop()


def test_job3_mllib_clustering_and_classification(spark) -> None:
    rng = random.Random(42)
    rows = []
    ep_id = 0
    # Cluster 0: Smooth active Gold episodes
    for _ in range(35):
        rows.append(
            (
                "synth_ds",
                ep_id,
                0,
                "pick",
                rng.randint(150, 220),
                rng.uniform(0.8, 1.2),
                rng.uniform(0.1, 0.2),
                rng.uniform(5.0, 15.0),
                rng.uniform(0.0, 0.05),
                rng.uniform(0.0, 0.01),
                rng.uniform(1.5, 2.5),
                rng.uniform(0.05, 0.12),
                rng.uniform(86.0, 96.0),
                "Gold",
                "healthy",
                True,
            )
        )
        ep_id += 1

    # Cluster 1: High-idle hesitation Silver episodes
    for _ in range(30):
        rows.append(
            (
                "synth_ds",
                ep_id,
                0,
                "pick",
                rng.randint(250, 350),
                rng.uniform(0.05, 0.15),
                rng.uniform(0.02, 0.06),
                rng.uniform(2.0, 6.0),
                rng.uniform(0.55, 0.85),
                rng.uniform(0.0, 0.01),
                rng.uniform(0.2, 0.5),
                rng.uniform(0.005, 0.02),
                rng.uniform(62.0, 74.0),
                "Silver",
                "high_idle_ratio",
                False,
            )
        )
        ep_id += 1

    # Cluster 2: Short / high-jerk Reject episodes
    for _ in range(25):
        rows.append(
            (
                "synth_ds",
                ep_id,
                1,
                "place",
                rng.randint(8, 14),
                rng.uniform(4.0, 7.0),
                rng.uniform(1.5, 3.0),
                rng.uniform(400.0, 900.0),
                rng.uniform(0.05, 0.15),
                rng.uniform(0.10, 0.25),
                rng.uniform(0.3, 0.7),
                rng.uniform(0.001, 0.01),
                rng.uniform(35.0, 55.0),
                "Reject",
                "high_jerk_spikes",
                False,
            )
        )
        ep_id += 1

    cols = [
        "dataset_name",
        "episode_index",
        "task_index",
        "task_desc",
        "ep_len",
        "mean_speed",
        "std_speed",
        "p95_jerk",
        "idle_ratio",
        "spike_ratio",
        "path_length",
        "bbox_volume",
        "quality_score",
        "quality_tier",
        "primary_issue",
        "is_episode_successful",
    ]
    ep_df = spark.createDataFrame(rows, cols)
    feat_df, _ = prepare_ml_features(ep_df)
    assert "pca_x" in feat_df.columns and "pca_y" in feat_df.columns

    clustered_df, sweep, profiles, best_k = run_kmeans_sweep(feat_df, k_values=[3, 4], seed=42)
    assert best_k in (3, 4)
    assert len(sweep) == 2
    assert max(s["silhouette_score"] for s in sweep) > 0.3
    assert sum(p["episode_count"] for p in profiles) == 90
    assert "cluster_label" in clustered_df.columns

    cls_metrics, best_preds = run_classification_benchmark(
        feat_df=feat_df,
        task_name="unit_test_non_gold",
        label_expr=F.when(F.col("quality_tier") != F.lit("Gold"), F.lit(1.0)).otherwise(F.lit(0.0)),
        feature_names=RAW_FEATURE_COLS,
        seed=42,
    )
    assert len(cls_metrics) == 2
    assert best_preds is not None
    for m in cls_metrics:
        assert m["accuracy"] >= 0.85
        assert m["macro_f1"] >= 0.85
        cm = m["confusion_matrix"]
        assert (cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"]) == m["test_samples"]
    rf_rec = next(m for m in cls_metrics if m["model"] == "RandomForest")
    assert len(rf_rec["feature_importances"]) == len(RAW_FEATURE_COLS)


def test_producer_and_job4_streaming_alerts(spark, tmp_path: Path) -> None:
    thresholds = yaml.safe_load(Path("config/thresholds.yaml").read_text(encoding="utf-8"))
    stream_cfg = thresholds["streaming"]

    # Build a tiny replay pool directly
    pool = [
        {
            "dataset_name": "synth_stream",
            "episode_index": 0,
            "frame_index": i,
            "task_index": 0,
            "ee_x": 0.1 * i,
            "ee_y": 0.0,
            "ee_z": 0.3,
            "speed": 0.5,
            "jerk": 10.0,
            "is_idle": 0,
        }
        for i in range(40)
    ]

    stream_in = tmp_path / "stream_input"
    alerts_dir = tmp_path / "gold" / "stream_alerts"
    metrics_dir = tmp_path / "gold" / "stream_metrics"
    ckpt_dir = tmp_path / "checkpoints" / "stream_monitor"

    base_t = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)
    rng = random.Random(7)

    # Batch 1: normal frames
    recs1, cur, _ = build_batch_records(pool, 0, 20, ["franka-01", "ur5-01"], rng, 0.0, base_t)
    write_batch_atomic(recs1, stream_in, 1)

    # Batch 2: explicit jitter spike on franka-01 + stall on ur5-01
    recs2, _, _ = build_batch_records(
        pool, cur, 20, ["franka-01", "ur5-01"], rng, 0.0, base_t + timedelta(seconds=1)
    )
    for r in recs2:
        if r["robot_id"] == "franka-01":
            r["jerk"] = 1800.0
        elif r["robot_id"] == "ur5-01":
            r["speed"] = 0.0
            r["jerk"] = 0.0
            r["is_idle"] = 1
    write_batch_atomic(recs2, stream_in, 2)

    summary = run_streaming_monitor(
        spark=spark,
        stream_input_dir=stream_in,
        alerts_dir=alerts_dir,
        metrics_dir=metrics_dir,
        checkpoint_dir=ckpt_dir,
        streaming_cfg=stream_cfg,
        available_now=True,
        clean_start=True,
    )

    assert summary["total_input_rows"] == 40
    assert summary["total_alerts"] >= 2
    assert summary["avg_batch_duration_ms"] > 0

    alerts_df = spark.read.parquet(str(alerts_dir))
    reasons = {r["alert_reason"] for r in alerts_df.select("alert_reason").distinct().collect()}
    assert "high_jerk_spike" in reasons
    assert "telemetry_stall" in reasons

    live_jsonl = alerts_dir.parent / "stream_alerts_live.jsonl"
    assert live_jsonl.exists()
    lines = [json.loads(line) for line in live_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) >= 2
