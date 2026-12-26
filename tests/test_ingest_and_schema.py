"""Unit tests for dataset configuration, video-free download guards, schema inspection, and Spark factory."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.ingest.datasets import select_dataset_names
from src.ingest.download_lerobot import build_allow_patterns, load_dataset_config
from src.ingest.inspect_schema import inspect_dataset
from src.spark_jobs.spark_session import build_spark_session


def test_datasets_yaml_loads_and_forbids_videos() -> None:
    cfg = load_dataset_config(Path("config/datasets.yaml"))
    assert "datasets" in cfg
    assert len(cfg["datasets"]) >= 5
    for name, spec in cfg["datasets"].items():
        patterns = build_allow_patterns(spec)
        assert any("parquet" in p for p in patterns), f"{name} missing parquet pattern"
        assert all("video" not in p.lower() for p in patterns)


def test_dataset_selection_keeps_extensions_opt_in() -> None:
    datasets = load_dataset_config(Path("config/datasets.yaml"))["datasets"]
    assert select_dataset_names(datasets, None) == [
        "pusht", "berkeley_autolab_ur5", "taco_play", "stanford_hydra_dataset",
        "austin_sirius_dataset", "droid_1_0_1",
    ]
    assert select_dataset_names(datasets, "berkeley_cable_routing") == ["berkeley_cable_routing"]
    assert select_dataset_names(datasets, "libero_plus") == ["libero_plus"]
    assert select_dataset_names(datasets, "pusht, libero_plus,pusht") == ["pusht", "libero_plus"]
    with pytest.raises(KeyError, match="missing_dataset"):
        select_dataset_names(datasets, "pusht,missing_dataset")


def test_build_allow_patterns_rejects_video_pattern() -> None:
    bad_spec = {"download": {"allow_patterns": ["videos/**/*.mp4", "meta/*"]}}
    with pytest.raises(ValueError, match="Video pattern is forbidden"):
        build_allow_patterns(bad_spec)


def _write_synthetic_lerobot_dataset(root: Path, name: str = "mini_bot") -> Path:
    ds_dir = root / name
    (ds_dir / "meta").mkdir(parents=True)
    (ds_dir / "data" / "chunk-000").mkdir(parents=True)

    info = {
        "codebase_version": "v3.0",
        "fps": 10,
        "total_episodes": 2,
        "total_frames": 4,
        "total_tasks": 1,
        "features": {
            "observation.state": {"dtype": "float32", "shape": [4]},
            "action": {"dtype": "float32", "shape": [4]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "timestamp": {"dtype": "float32", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
        },
    }
    (ds_dir / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")

    tasks_df = pd.DataFrame({"task_index": [0]}, index=pd.Index(["pick up cube"], name="task"))
    pq.write_table(pa.Table.from_pandas(tasks_df), ds_dir / "meta" / "tasks.parquet")

    data_table = pa.table(
        {
            "episode_index": pa.array([0, 0, 1, 1], type=pa.int64()),
            "frame_index": pa.array([0, 1, 0, 1], type=pa.int64()),
            "timestamp": pa.array([0.0, 0.1, 0.0, 0.1], type=pa.float32()),
            "task_index": pa.array([0, 0, 0, 0], type=pa.int64()),
            "observation.state": pa.array(
                [[0.1, 0.2, 0.3, 1.0], [0.2, 0.2, 0.3, 1.0], [0.0, 0.1, 0.2, 0.0], [0.0, 0.2, 0.2, 0.0]],
                type=pa.list_(pa.float32()),
            ),
            "action": pa.array(
                [[0.1, 0.0, 0.0, 1.0], [0.1, 0.0, 0.0, 1.0], [0.0, 0.1, 0.0, 0.0], [0.0, 0.1, 0.0, 0.0]],
                type=pa.list_(pa.float32()),
            ),
        }
    )
    pq.write_table(data_table, ds_dir / "data" / "chunk-000" / "file-000.parquet")
    return ds_dir


def test_inspect_dataset_validates_and_catches_oob(tmp_path: Path) -> None:
    _write_synthetic_lerobot_dataset(tmp_path, "mini_bot")
    spec = {
        "repo_id": "lerobot/mini_bot",
        "role": "unit_test",
        "robot_type": "sim",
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
    report = inspect_dataset("mini_bot", spec, tmp_path)
    assert report["status"] == "VALID"
    assert report["downloaded_episodes"] == 2
    assert report["downloaded_frames"] == 4

    # Out-of-bounds gripper index must raise ValueError
    bad_spec = json.loads(json.dumps(spec))
    bad_spec["columns"]["gripper_index"] = 99
    with pytest.raises(ValueError, match="out of bounds"):
        inspect_dataset("mini_bot", bad_spec, tmp_path)


def test_spark_session_factory_reads_synthetic_parquet(tmp_path: Path) -> None:
    ds_dir = _write_synthetic_lerobot_dataset(tmp_path, "mini_bot")
    spark = build_spark_session(
        app_name="test-spark-factory",
        master="local[2]",
        driver_memory="2g",
        shuffle_partitions=4,
    )
    try:
        df = spark.read.parquet(str(ds_dir / "data" / "chunk-000" / "file-000.parquet"))
        assert df.count() == 4
        assert set(["episode_index", "frame_index", "timestamp", "observation.state", "action"]).issubset(
            set(df.columns)
        )
    finally:
        spark.stop()
