"""Unit tests and Streamlit AppTest verification for the 5-page dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dashboard.app import build_3d_trajectory_figure, build_waveform_figure
from dashboard.data_loader import (
    DashboardPaths,
    list_spark_ui_screenshots,
    load_all_benchmarks,
    load_episode_catalog,
    load_episode_trajectory,
    load_stream_alerts,
    load_stream_metrics,
)
from dashboard.prepare_cache import build_dashboard_cache


def test_prepare_cache_and_data_loader_roundtrip(tmp_path: Path) -> None:
    silver_dir = tmp_path / "data" / "silver" / "dataset_name=mini_bot"
    gold_clusters = tmp_path / "data" / "gold" / "mllib_clusters" / "dataset_name=mini_bot"
    gold_metrics = tmp_path / "data" / "gold" / "stream_metrics"
    cache_dir = tmp_path / "data" / "dashboard_cache"
    silver_dir.mkdir(parents=True)
    gold_clusters.mkdir(parents=True)
    gold_metrics.mkdir(parents=True)

    # Synthetic Silver frames for 2 episodes
    frames = []
    for ep in (0, 1):
        for f in range(10):
            frames.append(
                {
                    "episode_index": ep,
                    "frame_index": f,
                    "task_index": 0,
                    "task_desc": "pick cube",
                    "timestamp": 0.1 * f,
                    "fps": 10.0,
                    "ee_x": 0.1 * f,
                    "ee_y": 0.05 * f,
                    "ee_z": 0.2 + 0.02 * f,
                    "gripper": 0.5,
                    "speed": 1.0 if ep == 0 else 0.0,
                    "accel": 0.1,
                    "jerk": 5.0 if ep == 0 else 950.0,
                    "is_time_break": 0,
                    "is_idle": 0 if ep == 0 else 1,
                    "is_spike": 0 if ep == 0 else 1,
                }
            )
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(frames)), silver_dir / "part-000.parquet")

    # Synthetic Gold mllib_clusters catalog
    catalog = pd.DataFrame(
        [
            {
                "episode_index": 0,
                "task_index": 0,
                "task_desc": "pick cube",
                "ep_len": 10,
                "mean_speed": 1.0,
                "std_speed": 0.1,
                "p95_jerk": 5.0,
                "idle_ratio": 0.0,
                "spike_ratio": 0.0,
                "path_length": 1.2,
                "bbox_volume": 0.05,
                "quality_score": 92.5,
                "quality_tier": "Gold",
                "primary_issue": "healthy",
                "is_episode_successful": True,
                "cluster_id": 0,
                "cluster_label": "Standard Smooth Manipulation",
                "pca_x": -0.5,
                "pca_y": 0.2,
            },
            {
                "episode_index": 1,
                "task_index": 0,
                "task_desc": "pick cube",
                "ep_len": 10,
                "mean_speed": 0.0,
                "std_speed": 0.0,
                "p95_jerk": 950.0,
                "idle_ratio": 1.0,
                "spike_ratio": 1.0,
                "path_length": 0.0,
                "bbox_volume": 0.0,
                "quality_score": 41.0,
                "quality_tier": "Reject",
                "primary_issue": "high_idle_ratio",
                "is_episode_successful": False,
                "cluster_id": 1,
                "cluster_label": "High-Idle Hesitation",
                "pca_x": 1.8,
                "pca_y": -0.9,
            },
        ]
    )
    pq.write_table(pa.Table.from_pandas(catalog), gold_clusters / "part-000.parquet")

    sm = pd.DataFrame(
        [
            {
                "window_start": "2026-12-10T05:00:00",
                "window_end": "2026-12-10T05:00:02",
                "robot_id": "franka-01",
                "dataset_name": "mini_bot",
                "frame_count": 20,
                "mean_speed": 0.5,
                "max_jerk": 950.0,
                "mean_jerk": 120.0,
                "idle_ratio": 0.2,
                "alert_level": "WARNING",
                "alert_reason": "high_jerk_spike",
            }
        ]
    )
    pq.write_table(pa.Table.from_pandas(sm), gold_metrics / "part-000.parquet")
    (tmp_path / "data" / "gold" / "stream_alerts_live.jsonl").write_text(
        json.dumps(sm.iloc[0].to_dict()) + "\n", encoding="utf-8"
    )

    stats = build_dashboard_cache(
        silver_dir=tmp_path / "data" / "silver",
        gold_dir=tmp_path / "data" / "gold",
        cache_dir=cache_dir,
        top_k=1,
        bottom_k=1,
        mid_k=1,
    )
    assert stats["catalog_episodes"] == 2
    assert stats["sample_episodes"] == 2
    assert stats["sample_frames"] == 20
    assert stats["stream_alert_rows"] == 1

    # Verify fallback mode when full silver/gold are absent
    fallback_root = tmp_path / "fallback_repo"
    (fallback_root / "data").mkdir(parents=True)
    (fallback_root / "data" / "dashboard_cache").mkdir()
    for p in cache_dir.iterdir():
        (fallback_root / "data" / "dashboard_cache" / p.name).write_bytes(p.read_bytes())

    fb_paths = DashboardPaths(repo_root=fallback_root)
    assert fb_paths.data_mode_label() == "Cached Real Data Extract"
    cat_df = load_episode_catalog(fb_paths)
    assert len(cat_df) == 2

    traj_df = load_episode_trajectory(fb_paths, "mini_bot", 1)
    assert len(traj_df) == 10
    fig3d = build_3d_trajectory_figure(traj_df, "Reject Ep #1", color_metric="jerk")
    assert len(fig3d.data) >= 4  # line + start + end + spikes/idle
    fig_wave = build_waveform_figure(traj_df, "Waveforms")
    assert len(fig_wave.data) >= 2

    assert len(load_stream_alerts(fb_paths)) == 1
    assert len(load_stream_metrics(fb_paths)) == 1


def test_repo_benchmarks_and_spark_ui_assets_present() -> None:
    paths = DashboardPaths(repo_root=Path("."))
    b = load_all_benchmarks(paths)
    for key in ("storage", "partitioning", "cache", "shuffle", "scaling", "streaming"):
        assert not b[key].empty, f"Expected non-empty Stage 4 benchmark CSV for {key}"
    shots = list_spark_ui_screenshots(paths)
    assert len(shots) >= 5


def test_streamlit_app_renders_without_exception() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=45)
    at.run()
    assert not at.exception, f"Dashboard raised exception: {at.exception}"
    assert len(at.tabs) == 5
