"""Unit tests for Spark Job 1 (ETL & Kinematics) and Spark Job 2 (Episode Quality Scoring)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from src.spark_jobs.job1_etl_clean import (
    clean_and_compute_kinematics,
    run_etl_for_dataset,
    standardize_bronze_df,
)
from src.spark_jobs.job2_quality_scoring import (
    export_curated_gold_frames,
    score_episodes,
    summarize_by_dataset,
)
from src.spark_jobs.spark_session import build_spark_session


@pytest.fixture(scope="module")
def spark():
    session = build_spark_session(
        app_name="test-etl-and-scoring",
        master="local[2]",
        driver_memory="2g",
        shuffle_partitions=4,
    )
    yield session
    session.stop()


@pytest.fixture(scope="module")
def thresholds():
    return yaml.safe_load(Path("config/thresholds.yaml").read_text(encoding="utf-8"))


def _write_synthetic_bronze(root: Path, name: str, rows: list[dict]) -> dict:
    ds_dir = root / name
    (ds_dir / "meta").mkdir(parents=True, exist_ok=True)
    (ds_dir / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)

    info = {"codebase_version": "v3.0", "fps": 10}
    (ds_dir / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")

    tasks_df = pd.DataFrame({"task_index": [0]}, index=pd.Index(["pick up cube"], name="task"))
    pq.write_table(pa.Table.from_pandas(tasks_df), ds_dir / "meta" / "tasks.parquet")

    table = pa.table(
        {
            "episode_index": pa.array([r["episode_index"] for r in rows], type=pa.int64()),
            "frame_index": pa.array([r["frame_index"] for r in rows], type=pa.int64()),
            "timestamp": pa.array([r["timestamp"] for r in rows], type=pa.float32()),
            "task_index": pa.array([r["task_index"] for r in rows], type=pa.int64()),
            "observation.state": pa.array([r["state"] for r in rows], type=pa.list_(pa.float32())),
            "action": pa.array([r["action"] for r in rows], type=pa.list_(pa.float32())),
        }
    )
    pq.write_table(table, ds_dir / "data" / "chunk-000" / "file-000.parquet")

    return {
        "repo_id": f"lerobot/{name}",
        "fps": 10,
        "columns": {
            "state_col": "observation.state",
            "action_col": "action",
            "ee_pos_col": "observation.state",
            "ee_pos_indices": [0, 1, 2],
            "gripper_col": "observation.state",
            "gripper_index": 3,
            "success_col": None,
        },
    }


def test_job1_cleaning_funnel_and_exact_kinematics(spark, thresholds, tmp_path: Path) -> None:
    # Build episode 0 with constant velocity v = 1.0 along x (dt=0.1s, step=0.1) + corrupt & duplicate rows
    rows = []
    for i in range(20):
        x = round(0.1 * i, 6)
        rows.append(
            {
                "episode_index": 0,
                "frame_index": i,
                "timestamp": round(0.1 * i, 6),
                "task_index": 0,
                "state": [x, 0.0, 0.2, 1.0],
                "action": [x, 0.0, 0.2, 1.0],
            }
        )
    # Duplicate frame
    rows.append(dict(rows[5]))
    # NaN in action
    rows.append(
        {
            "episode_index": 0,
            "frame_index": 20,
            "timestamp": 2.0,
            "task_index": 0,
            "state": [2.0, 0.0, 0.2, 1.0],
            "action": [float("nan"), 0.0, 0.2, 1.0],
        }
    )
    # Inf in state
    rows.append(
        {
            "episode_index": 0,
            "frame_index": 21,
            "timestamp": 2.1,
            "task_index": 0,
            "state": [float("inf"), 0.0, 0.2, 1.0],
            "action": [2.1, 0.0, 0.2, 1.0],
        }
    )
    # Empty action vector
    rows.append(
        {
            "episode_index": 0,
            "frame_index": 22,
            "timestamp": 2.2,
            "task_index": 0,
            "state": [2.2, 0.0, 0.2, 1.0],
            "action": [],
        }
    )

    # Episode 1: completely idle + timestamp break at frame 3
    for i in range(16):
        ts = round(0.1 * i, 6)
        if i >= 3:
            ts = round(ts + 2.0, 6)  # jump > 5 / 10 = 0.5s
        rows.append(
            {
                "episode_index": 1,
                "frame_index": i,
                "timestamp": ts,
                "task_index": 0,
                "state": [0.5, 0.5, 0.5, 0.0],
                "action": [0.5, 0.5, 0.5, 0.0],
            }
        )

    spec = _write_synthetic_bronze(tmp_path / "raw", "synth_kin", rows)
    raw_df = spark.read.parquet(str(tmp_path / "raw" / "synth_kin" / "data" / "**" / "*.parquet"))
    std_df = standardize_bronze_df(spark, raw_df, "synth_kin", spec, [(0, "pick up cube")])
    silver_df, funnel = clean_and_compute_kinematics(std_df, thresholds)

    assert funnel["raw_frames"] == 40
    assert funnel["dropped_corrupt_frames"] == 3
    assert funnel["dropped_duplicate_frames"] == 1
    assert funnel["after_dedup_frames"] == 36

    ep0_rows = silver_df.filter("episode_index = 0").orderBy("frame_index").collect()
    assert len(ep0_rows) == 20
    assert ep0_rows[0]["task_desc"] == "pick up cube"
    # Constant velocity check on frame 5: speed ~= 1.0, accel ~= 0.0, jerk ~= 0.0
    assert math.isclose(ep0_rows[5]["action_delta_l2"], 0.1, rel_tol=1e-4)
    assert math.isclose(ep0_rows[5]["speed"], 1.0, rel_tol=1e-3)
    assert ep0_rows[5]["accel"] < 1e-3
    assert ep0_rows[5]["jerk"] < 1e-3
    assert ep0_rows[5]["is_idle"] == 0
    assert ep0_rows[5]["is_time_break"] == 0

    ep1_rows = silver_df.filter("episode_index = 1").orderBy("frame_index").collect()
    assert len(ep1_rows) == 16
    assert ep1_rows[3]["is_time_break"] == 1
    assert sum(r["is_idle"] for r in ep1_rows) == 15  # all frames after frame 0 are stationary
    for r in ep1_rows:
        assert math.isfinite(r["speed"]) and math.isfinite(r["accel"]) and math.isfinite(r["jerk"])


def test_job1_and_job2_end_to_end_scoring_and_gold_export(spark, thresholds, tmp_path: Path) -> None:
    rows = []
    # Episodes 0..5: healthy smooth 30-frame trajectories
    for ep in range(6):
        for i in range(30):
            t = round(0.1 * i, 6)
            x = 0.02 * i
            y = 0.01 * i
            z = 0.3 + 0.005 * i
            rows.append(
                {
                    "episode_index": ep,
                    "frame_index": i,
                    "timestamp": t,
                    "task_index": 0,
                    "state": [x, y, z, 0.5],
                    "action": [x, y, z, 0.5],
                }
            )

    # Episode 6: severely idle (27/30 frames static) -> should score noticeably lower than healthy
    for i in range(30):
        t = round(0.1 * i, 6)
        x = 0.02 * min(i, 3)
        rows.append(
            {
                "episode_index": 6,
                "frame_index": i,
                "timestamp": t,
                "task_index": 0,
                "state": [x, 0.0, 0.3, 0.5],
                "action": [x, 0.0, 0.3, 0.5],
            }
        )

    # Episode 7: truncated (< 15 frames) + broken timestamps + heavy idle -> Reject (< 60)
    for i in range(8):
        ts = round(0.1 * i + (3.0 if i in (2, 5) else 0.0), 6)
        rows.append(
            {
                "episode_index": 7,
                "frame_index": i,
                "timestamp": ts,
                "task_index": 0,
                "state": [0.1, 0.1, 0.3, 0.0],
                "action": [0.1, 0.1, 0.3, 0.0],
            }
        )

    raw_dir = tmp_path / "raw"
    silver_dir = tmp_path / "silver"
    gold_dir = tmp_path / "gold"
    spec = _write_synthetic_bronze(raw_dir, "synth_bot", rows)

    etl_res = run_etl_for_dataset(spark, "synth_bot", spec, thresholds, raw_dir, silver_dir)
    assert etl_res["silver_episodes"] == 8
    assert etl_res["short_episodes"] == 1

    # Verify standard Hive partition discovery restores `dataset_name`
    silver_df = spark.read.parquet(str(silver_dir))
    assert "dataset_name" in silver_df.columns
    assert silver_df.count() == 218

    scored_df = score_episodes(silver_df, thresholds)
    scores = {r["episode_index"]: r for r in scored_df.collect()}
    assert len(scores) == 8

    for r in scores.values():
        assert 0.0 <= r["quality_score"] <= 100.0
        assert r["quality_tier"] in ("Gold", "Silver", "Reject")

    assert scores[0]["quality_tier"] == "Gold"
    assert scores[0]["quality_score"] > scores[6]["quality_score"] > scores[7]["quality_score"]
    assert scores[7]["quality_tier"] == "Reject"
    assert scores[6]["primary_issue"] == "high_idle_ratio"

    summary = summarize_by_dataset(scored_df).collect()[0]
    assert summary["total_episodes"] == 8
    assert summary["gold_episodes"] == 6
    assert summary["reject_episodes"] >= 1

    exported = export_curated_gold_frames(spark, silver_dir, scored_df, gold_dir / "curated_gold_frames", ["synth_bot"])
    assert exported == 6 * 30
