"""Data loading utilities for the LeRobot-Spark-Curator Streamlit dashboard.

Automatically uses the full local/VM Silver & Gold Parquet data lake when present,
and transparently falls back to the real-data showcase cache (`data/dashboard_cache/`)
so the 5-page interactive 3D dashboard runs both on the GCP VM and locally.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.dataset as ds


@dataclass(frozen=True)
class DashboardPaths:
    repo_root: Path

    @property
    def data_dir(self) -> Path:
        return self.repo_root / "data"

    @property
    def silver_dir(self) -> Path:
        return self.data_dir / "silver"

    @property
    def gold_dir(self) -> Path:
        return self.data_dir / "gold"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "dashboard_cache"

    @property
    def outputs_dir(self) -> Path:
        return self.repo_root / "outputs"

    @property
    def benchmarks_dir(self) -> Path:
        return self.outputs_dir / "benchmarks"

    @property
    def spark_ui_dir(self) -> Path:
        return self.outputs_dir / "figures" / "spark_ui"

    def has_full_silver(self) -> bool:
        return self.silver_dir.exists() and any(self.silver_dir.glob("dataset_name=*/*.parquet"))

    def has_full_gold_clusters(self) -> bool:
        clusters_dir = self.gold_dir / "mllib_clusters"
        return clusters_dir.exists() and any(clusters_dir.glob("dataset_name=*/*.parquet"))

    def data_mode_label(self) -> str:
        if self.has_full_silver() and self.has_full_gold_clusters():
            return "Full Silver/Gold Data Lake"
        if (self.cache_dir / "episode_catalog.parquet").exists():
            return "Cached Real Data Extract"
        return "Outputs-Only Summary Mode"


def load_json_safe(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv_safe(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_episode_catalog(paths: DashboardPaths) -> pd.DataFrame:
    """Load all 21,679 episode quality + MLlib cluster + PCA records."""
    if paths.has_full_gold_clusters():
        tbl = ds.dataset(str(paths.gold_dir / "mllib_clusters"), format="parquet", partitioning="hive").to_table()
        df = tbl.to_pandas()
        df["dataset_name"] = df["dataset_name"].astype(str)
        return df

    cached = paths.cache_dir / "episode_catalog.parquet"
    if cached.exists():
        df = pd.read_parquet(cached)
        df["dataset_name"] = df["dataset_name"].astype(str)
        return df

    return pd.DataFrame()


def list_available_trajectory_episodes(paths: DashboardPaths, dataset_name: str) -> set[int] | None:
    """Return None if full Silver is available (all episodes queryable), else set of cached episode IDs."""
    part_dir = paths.silver_dir / f"dataset_name={dataset_name}"
    if part_dir.exists() and any(part_dir.glob("*.parquet")):
        return None

    cached = paths.cache_dir / "sample_trajectories.parquet"
    if cached.exists():
        tbl = ds.dataset(str(cached), format="parquet").to_table(
            columns=["dataset_name", "episode_index"],
            filter=ds.field("dataset_name") == dataset_name,
        )
        return {int(x) for x in tbl.column("episode_index").unique().to_pylist()}
    return set()


def load_episode_trajectory(
    paths: DashboardPaths,
    dataset_name: str,
    episode_index: int,
) -> pd.DataFrame:
    """Load frame-level 3D coordinates and kinematics for a single episode."""
    cols = [
        "episode_index",
        "frame_index",
        "task_index",
        "task_desc",
        "timestamp",
        "fps",
        "ee_x",
        "ee_y",
        "ee_z",
        "gripper",
        "speed",
        "accel",
        "jerk",
        "is_time_break",
        "is_idle",
        "is_spike",
    ]

    part_dir = paths.silver_dir / f"dataset_name={dataset_name}"
    if part_dir.exists() and any(part_dir.glob("*.parquet")):
        part_ds = ds.dataset(str(part_dir), format="parquet")
        use_cols = [c for c in cols if c in part_ds.schema.names]
        tbl = part_ds.to_table(columns=use_cols, filter=ds.field("episode_index") == int(episode_index))
        df = tbl.to_pandas()
        if not df.empty:
            df = df.sort_values("frame_index").reset_index(drop=True)
        return df

    cached = paths.cache_dir / "sample_trajectories.parquet"
    if cached.exists():
        cache_ds = ds.dataset(str(cached), format="parquet")
        use_cols = [c for c in cols if c in cache_ds.schema.names]
        tbl = cache_ds.to_table(
            columns=use_cols,
            filter=(ds.field("dataset_name") == dataset_name) & (ds.field("episode_index") == int(episode_index)),
        )
        df = tbl.to_pandas()
        if not df.empty:
            df = df.sort_values("frame_index").reset_index(drop=True)
        return df

    return pd.DataFrame()


def load_stream_alerts(paths: DashboardPaths, max_rows: int = 200) -> pd.DataFrame:
    """Load real-time or snapshotted Structured Streaming alerts."""
    candidates = [
        paths.gold_dir / "stream_alerts_live.jsonl",
        paths.cache_dir / "stream_alerts_live.jsonl",
    ]
    for src in candidates:
        if src.exists():
            records = []
            with src.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
            if records:
                df = pd.DataFrame(records)
                if "window_end" in df.columns:
                    df = df.sort_values(["window_end", "max_jerk"], ascending=[False, False])
                return df.head(max_rows).reset_index(drop=True)

    alerts_pq = paths.gold_dir / "stream_alerts"
    if alerts_pq.exists() and any(alerts_pq.glob("*.parquet")):
        df = ds.dataset(str(alerts_pq), format="parquet").to_table().to_pandas()
        if "window_end" in df.columns:
            df = df.sort_values(["window_end", "max_jerk"], ascending=[False, False])
        return df.head(max_rows).reset_index(drop=True)

    return pd.DataFrame()


def load_stream_metrics(paths: DashboardPaths) -> pd.DataFrame:
    """Load Structured Streaming window telemetry metrics."""
    live_dir = paths.gold_dir / "stream_metrics"
    if live_dir.exists() and any(live_dir.glob("*.parquet")):
        df = ds.dataset(str(live_dir), format="parquet").to_table().to_pandas()
        if "window_end" in df.columns:
            df = df.sort_values(["window_end", "robot_id"]).reset_index(drop=True)
        return df

    cached = paths.cache_dir / "stream_metrics.parquet"
    if cached.exists():
        df = pd.read_parquet(cached)
        if "window_end" in df.columns:
            df = df.sort_values(["window_end", "robot_id"]).reset_index(drop=True)
        return df

    return pd.DataFrame()


def load_all_benchmarks(paths: DashboardPaths) -> dict[str, pd.DataFrame]:
    """Load all Stage 4 Spark benchmark summary CSVs."""
    bdir = paths.benchmarks_dir
    return {
        "storage": load_csv_safe(bdir / "storage_format_summary.csv"),
        "partitioning": load_csv_safe(bdir / "partitioning_summary.csv"),
        "cache": load_csv_safe(bdir / "cache_summary.csv"),
        "shuffle": load_csv_safe(bdir / "shuffle_summary.csv"),
        "scaling": load_csv_safe(bdir / "etl_scaling_summary.csv"),
        "streaming": load_csv_safe(bdir / "streaming_latency_summary.csv"),
        "streaming_batches": load_csv_safe(bdir / "streaming_batch_progress.csv"),
    }


def list_spark_ui_screenshots(paths: DashboardPaths) -> list[tuple[str, Path]]:
    """Return ordered list of captured real Spark Web UI screenshots."""
    ui_dir = paths.spark_ui_dir
    if not ui_dir.exists():
        return []
    titles = {
        "storage_format_live_jobs.png": "Experiment 1 — Storage Format Jobs (Spark Web UI)",
        "partitioning_live_sql.png": "Experiment 2 — Partition Pruning & Pushdown SQL Plan",
        "cache_shuffle_live_jobs.png": "Experiment 3a — Cache & Shuffle Partitions Jobs",
        "etl_scaling_live_jobs.png": "Experiment 3b — 100k–3M Frame ETL Scaling Jobs",
        "streaming_latency_live_query.png": "Experiment 4 — Structured Streaming Query Execution",
    }
    items: list[tuple[str, Path]] = []
    for fname, label in titles.items():
        fpath = ui_dir / fname
        if fpath.exists():
            items.append((label, fpath))
    for extra in sorted(ui_dir.glob("*.png")):
        if extra.name not in titles:
            items.append((extra.stem.replace("_", " ").title(), extra))
    return items
