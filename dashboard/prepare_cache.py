"""Build a compact real-data showcase cache for local/offline Streamlit dashboard execution.

Extracts from the full Silver and Gold Parquet layers:
1. `episode_catalog.parquet`: all episode-level quality + MLlib cluster + PCA records.
2. `sample_trajectories.parquet`: frame-level 3D trajectories & kinematics for the top-K
   highest-scoring Gold episodes and bottom-K lowest-scoring Silver/Reject episodes per dataset.
3. `stream_metrics.parquet` and `stream_alerts_live.jsonl`: snapshot of real Structured Streaming outputs.
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

LOGGER = logging.getLogger(__name__)

TRAJ_COLS = [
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


def build_dashboard_cache(
    silver_dir: Path,
    gold_dir: Path,
    cache_dir: Path,
    top_k: int = 8,
    bottom_k: int = 8,
    mid_k: int = 4,
) -> dict[str, int]:
    """Extract compact real Parquet/JSONL artifacts from full Silver & Gold layers."""
    cache_dir.mkdir(parents=True, exist_ok=True)

    clusters_dir = gold_dir / "mllib_clusters"
    if not clusters_dir.exists():
        raise FileNotFoundError(f"Missing Gold MLlib clusters directory: {clusters_dir}")

    # 1. Export full 21,679-episode catalog (compact ~1.5 MB)
    catalog_ds = ds.dataset(str(clusters_dir), format="parquet", partitioning="hive")
    catalog_df = catalog_ds.to_table().to_pandas()
    catalog_df["dataset_name"] = catalog_df["dataset_name"].astype(str)
    catalog_out = cache_dir / "episode_catalog.parquet"
    catalog_df.to_parquet(catalog_out, index=False, compression="snappy")
    LOGGER.info("Wrote episode catalog (%d episodes) -> %s", len(catalog_df), catalog_out)

    # 2. Pick real high-score Gold, mid-tier Silver, and low-score Reject/Silver episodes per dataset
    traj_frames: list[pd.DataFrame] = []
    selected_episode_count = 0

    for ds_name, group in catalog_df.groupby("dataset_name", sort=True):
        part_dir = silver_dir / f"dataset_name={ds_name}"
        if not part_dir.exists():
            LOGGER.warning("Skipping %s: missing Silver partition %s", ds_name, part_dir)
            continue

        sorted_g = group.sort_values(["quality_score", "episode_index"], ascending=[False, True])
        top_eps = sorted_g.head(top_k)["episode_index"].tolist()
        bottom_eps = sorted_g.tail(bottom_k)["episode_index"].tolist()

        silver_tier = sorted_g[sorted_g["quality_tier"] == "Silver"]
        mid_eps = silver_tier.head(mid_k)["episode_index"].tolist() if not silver_tier.empty else []

        target_eps = sorted({int(e) for e in (top_eps + bottom_eps + mid_eps)})
        if not target_eps:
            continue

        part_ds = ds.dataset(str(part_dir), format="parquet")
        available_cols = [c for c in TRAJ_COLS if c in part_ds.schema.names]
        tbl = part_ds.to_table(
            columns=available_cols,
            filter=ds.field("episode_index").isin(target_eps),
        )
        pdf = tbl.to_pandas()
        pdf.insert(0, "dataset_name", str(ds_name))
        pdf = pdf.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
        traj_frames.append(pdf)
        selected_episode_count += len(target_eps)
        LOGGER.info("Extracted %d sample episodes (%d frames) for %s", len(target_eps), len(pdf), ds_name)

    if not traj_frames:
        raise RuntimeError(f"No sample trajectories extracted from {silver_dir}")

    all_traj = pd.concat(traj_frames, ignore_index=True)
    traj_out = cache_dir / "sample_trajectories.parquet"
    pq.write_table(pa.Table.from_pandas(all_traj, preserve_index=False), traj_out, compression="snappy")
    LOGGER.info("Wrote sample trajectories (%d episodes, %d frames) -> %s", selected_episode_count, len(all_traj), traj_out)

    # 3. Snapshot real Structured Streaming metrics & live alerts if present
    stream_metrics_dir = gold_dir / "stream_metrics"
    stream_metrics_rows = 0
    if stream_metrics_dir.exists() and list(stream_metrics_dir.glob("*.parquet")):
        sm_df = ds.dataset(str(stream_metrics_dir), format="parquet").to_table().to_pandas()
        sm_df.to_parquet(cache_dir / "stream_metrics.parquet", index=False, compression="snappy")
        stream_metrics_rows = len(sm_df)
        LOGGER.info("Snapshotted %d stream metrics rows -> %s", stream_metrics_rows, cache_dir / "stream_metrics.parquet")

    live_alerts_src = gold_dir / "stream_alerts_live.jsonl"
    live_alerts_lines = 0
    if live_alerts_src.exists():
        shutil.copy2(live_alerts_src, cache_dir / "stream_alerts_live.jsonl")
        live_alerts_lines = sum(1 for line in live_alerts_src.read_text(encoding="utf-8").splitlines() if line.strip())
        LOGGER.info("Snapshotted %d live stream alerts -> %s", live_alerts_lines, cache_dir / "stream_alerts_live.jsonl")

    return {
        "catalog_episodes": len(catalog_df),
        "sample_episodes": selected_episode_count,
        "sample_frames": len(all_traj),
        "stream_metrics_rows": stream_metrics_rows,
        "stream_alert_rows": live_alerts_lines,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build compact real-data cache for Streamlit dashboard.")
    parser.add_argument("--silver-dir", type=Path, default=Path("data/silver"))
    parser.add_argument("--gold-dir", type=Path, default=Path("data/gold"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/dashboard_cache"))
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--bottom-k", type=int, default=8)
    parser.add_argument("--mid-k", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    stats = build_dashboard_cache(
        silver_dir=args.silver_dir,
        gold_dir=args.gold_dir,
        cache_dir=args.cache_dir,
        top_k=args.top_k,
        bottom_k=args.bottom_k,
        mid_k=args.mid_k,
    )
    LOGGER.info("Dashboard cache ready: %s", stats)


if __name__ == "__main__":
    main()
