"""Video-free LeRobot dataset downloader using huggingface_hub.

Downloads only tabular Parquet trajectories (`data/**/*.parquet`) and metadata
(`meta/*`), explicitly excluding video and image directories.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import yaml
from huggingface_hub import snapshot_download

LOGGER = logging.getLogger(__name__)

DEFAULT_IGNORE_PATTERNS = [
    "videos/*",
    "videos/**/*",
    "images/*",
    "images/**/*",
    "*.mp4",
    "*.avi",
    "*.mkv",
    "*.png",
    "*.jpg",
]


def load_dataset_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict) or "datasets" not in data:
        raise ValueError(f"Invalid dataset config at {config_path}: missing 'datasets' key.")
    return data


def build_allow_patterns(dataset_spec: dict[str, Any]) -> list[str]:
    download_cfg = dataset_spec.get("download", {}) or {}
    patterns = list(download_cfg.get("allow_patterns") or ["meta/*", "meta/**/*", "data/**/*.parquet"])
    for pat in patterns:
        lower = pat.lower()
        if "video" in lower or lower.endswith((".mp4", ".avi", ".mkv")):
            raise ValueError(f"Video pattern is forbidden in video-free downloader: {pat}")
    return patterns


def download_single_dataset(
    name: str,
    spec: dict[str, Any],
    output_dir: Path,
    max_workers: int = 4,
    dry_run: bool = False,
) -> dict[str, Any]:
    repo_id = spec["repo_id"]
    allow_patterns = build_allow_patterns(spec)
    target_dir = output_dir / name

    if dry_run:
        LOGGER.info("[DRY-RUN] %s (%s) -> %s | allow=%s", name, repo_id, target_dir, allow_patterns)
        return {
            "dataset": name,
            "repo_id": repo_id,
            "target_dir": str(target_dir),
            "allow_patterns": allow_patterns,
            "dry_run": True,
        }

    target_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Downloading %s (%s) into %s ...", name, repo_id, target_dir)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(target_dir),
        allow_patterns=allow_patterns,
        ignore_patterns=DEFAULT_IGNORE_PATTERNS,
        max_workers=max_workers,
    )

    parquet_files = sorted(target_dir.glob("data/**/*.parquet"))
    max_parquet = (spec.get("download") or {}).get("max_parquet_files")
    if max_parquet is not None and len(parquet_files) > int(max_parquet):
        raise RuntimeError(
            f"Dataset {name} downloaded {len(parquet_files)} parquet files, exceeding configured max_parquet_files={max_parquet}."
        )

    total_bytes = sum(p.stat().st_size for p in parquet_files)
    meta_files = sorted(target_dir.glob("meta/**/*"))
    meta_file_count = sum(1 for p in meta_files if p.is_file())
    LOGGER.info(
        "Completed %s: %d data parquet files (%.2f MB), %d meta files.",
        name,
        len(parquet_files),
        total_bytes / (1024 * 1024),
        meta_file_count,
    )
    return {
        "dataset": name,
        "repo_id": repo_id,
        "target_dir": str(target_dir),
        "parquet_files": len(parquet_files),
        "parquet_mb": round(total_bytes / (1024 * 1024), 2),
        "meta_files": meta_file_count,
        "dry_run": False,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download video-free LeRobot Parquet datasets.")
    parser.add_argument("--config", type=Path, default=Path("config/datasets.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--datasets",
        type=str,
        default=None,
        help="Comma-separated dataset keys from config (default: all configured datasets).",
    )
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    cfg = load_dataset_config(args.config)
    all_datasets: dict[str, Any] = cfg["datasets"]

    if args.datasets:
        selected = [k.strip() for k in args.datasets.split(",") if k.strip()]
        unknown = [k for k in selected if k not in all_datasets]
        if unknown:
            raise KeyError(f"Unknown dataset keys: {unknown}. Available: {list(all_datasets.keys())}")
    else:
        selected = list(all_datasets.keys())

    summaries = []
    for name in selected:
        summaries.append(
            download_single_dataset(
                name=name,
                spec=all_datasets[name],
                output_dir=args.output_dir,
                max_workers=args.max_workers,
                dry_run=args.dry_run,
            )
        )

    if not args.dry_run:
        total_mb = sum(s["parquet_mb"] for s in summaries)
        total_files = sum(s["parquet_files"] for s in summaries)
        LOGGER.info("All downloads finished: %d datasets, %d parquet files, %.2f MB total.", len(summaries), total_files, total_mb)


if __name__ == "__main__":
    main()
