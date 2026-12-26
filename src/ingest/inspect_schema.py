"""Inspect and validate downloaded LeRobot datasets against config/datasets.yaml.

Reads `meta/info.json`, `meta/tasks.parquet` (or legacy `meta/tasks.jsonl`), and
Parquet file footers/schemas to verify every configured column and vector index
before Spark ETL execution.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import yaml

from src.ingest.datasets import select_dataset_names

LOGGER = logging.getLogger(__name__)


def _load_tasks_summary(meta_dir: Path) -> tuple[int, list[str]]:
    tasks_pq = meta_dir / "tasks.parquet"
    if tasks_pq.exists():
        table = pq.read_table(tasks_pq)
        df = table.to_pandas()
        # In LeRobot v3.0, task descriptions may be stored either in a 'task' column or in the DataFrame index.
        if "task" in df.columns:
            tasks = [str(v) for v in df["task"].tolist()]
        else:
            tasks = [str(v) for v in df.index.tolist()]
        return len(tasks), tasks[:5]

    tasks_jsonl = meta_dir / "tasks.jsonl"
    if tasks_jsonl.exists():
        tasks = []
        with tasks_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                tasks.append(str(row.get("task", row)))
        return len(tasks), tasks[:5]

    return 0, []


def _validate_vector_index(
    dataset_name: str,
    col_name: str,
    idx: int,
    features: dict[str, Any],
    parquet_columns: set[str],
) -> None:
    if col_name not in parquet_columns:
        raise ValueError(f"[{dataset_name}] Mapped column '{col_name}' missing from Parquet schema.")
    if col_name in features:
        shape = features[col_name].get("shape") or []
        dim = int(shape[0]) if shape else 1
        if idx < 0 or idx >= dim:
            raise ValueError(
                f"[{dataset_name}] Index {idx} out of bounds for column '{col_name}' with shape {shape}."
            )


def inspect_dataset(name: str, spec: dict[str, Any], raw_dir: Path) -> dict[str, Any]:
    ds_dir = raw_dir / name
    meta_dir = ds_dir / "meta"
    info_path = meta_dir / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"[{name}] Missing metadata file: {info_path}")

    with info_path.open("r", encoding="utf-8") as fh:
        info = json.load(fh)

    parquet_files = sorted(ds_dir.glob("data/**/*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"[{name}] No data parquet files found under {ds_dir / 'data'}")

    sample_pf = pq.ParquetFile(parquet_files[0])
    parquet_columns = set(sample_pf.schema_arrow.names)
    features: dict[str, Any] = info.get("features", {})

    # Validate required core LeRobot columns
    for req_col in ("episode_index", "frame_index", "timestamp", "task_index"):
        if req_col not in parquet_columns:
            raise ValueError(f"[{name}] Required column '{req_col}' missing from {parquet_files[0]}.")

    # Validate configured column mappings
    col_cfg = spec["columns"]
    for key in ("state_col", "action_col", "ee_pos_col"):
        col_name = col_cfg[key]
        if col_name not in parquet_columns:
            raise ValueError(f"[{name}] Configured {key}='{col_name}' missing from Parquet columns.")

    ee_indices = col_cfg["ee_pos_indices"]
    if not isinstance(ee_indices, list) or len(ee_indices) != 3:
        raise ValueError(f"[{name}] ee_pos_indices must be a 3-element list [x_idx, y_idx, z_idx|null].")
    for idx in ee_indices:
        if idx is not None:
            _validate_vector_index(name, col_cfg["ee_pos_col"], int(idx), features, parquet_columns)

    if col_cfg.get("gripper_col") is not None:
        g_col = col_cfg["gripper_col"]
        g_idx = col_cfg.get("gripper_index")
        if g_idx is None:
            if g_col not in parquet_columns:
                raise ValueError(f"[{name}] Configured gripper_col='{g_col}' missing from Parquet columns.")
        else:
            _validate_vector_index(name, g_col, int(g_idx), features, parquet_columns)

    if col_cfg.get("success_col") is not None and col_cfg["success_col"] not in parquet_columns:
        raise ValueError(f"[{name}] Configured success_col='{col_cfg['success_col']}' missing from Parquet columns.")

    if int(info.get("fps", -1)) != int(spec["fps"]):
        raise ValueError(f"[{name}] Configured fps={spec['fps']} mismatches meta/info.json fps={info.get('fps')}.")

    # Count actual downloaded rows, bytes, and unique episodes across downloaded Parquet files
    downloaded_rows = 0
    downloaded_bytes = 0
    unique_episodes: set[int] = set()
    for pf_path in parquet_files:
        downloaded_bytes += pf_path.stat().st_size
        pf = pq.ParquetFile(pf_path)
        downloaded_rows += pf.metadata.num_rows
        ep_col = pq.read_table(pf_path, columns=["episode_index"]).column("episode_index")
        unique_episodes.update(int(x) for x in ep_col.unique().to_pylist())

    task_count, sample_tasks = _load_tasks_summary(meta_dir)
    state_shape = (features.get(col_cfg["state_col"]) or {}).get("shape")
    action_shape = (features.get(col_cfg["action_col"]) or {}).get("shape")
    ee_shape = (features.get(col_cfg["ee_pos_col"]) or {}).get("shape")

    return {
        "dataset_name": name,
        "repo_id": spec["repo_id"],
        "role": spec.get("role"),
        "robot_type": spec.get("robot_type"),
        "codebase_version": info.get("codebase_version"),
        "fps": info.get("fps"),
        "meta_total_episodes": info.get("total_episodes"),
        "meta_total_frames": info.get("total_frames"),
        "meta_total_tasks": info.get("total_tasks", task_count),
        "downloaded_parquet_files": len(parquet_files),
        "downloaded_parquet_mb": round(downloaded_bytes / (1024 * 1024), 2),
        "downloaded_episodes": len(unique_episodes),
        "downloaded_frames": downloaded_rows,
        "state_col": col_cfg["state_col"],
        "state_shape": state_shape,
        "action_col": col_cfg["action_col"],
        "action_shape": action_shape,
        "ee_pos_col": col_cfg["ee_pos_col"],
        "ee_pos_shape": ee_shape,
        "ee_pos_indices": ee_indices,
        "gripper_col": col_cfg.get("gripper_col"),
        "gripper_index": col_cfg.get("gripper_index"),
        "success_col": col_cfg.get("success_col"),
        "sample_tasks": sample_tasks,
        "status": "VALID",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate downloaded LeRobot schemas.")
    parser.add_argument("--config", type=Path, default=Path("config/datasets.yaml"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--datasets", type=str, default=None,
        help="Comma-separated dataset keys (default: datasets with include_by_default enabled).",
    )
    parser.add_argument("--report-out", type=Path, default=Path("outputs/schema_report.json"))
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    all_datasets: dict[str, Any] = cfg["datasets"]

    selected = select_dataset_names(all_datasets, args.datasets)

    results = []
    for name in selected:
        res = inspect_dataset(name=name, spec=all_datasets[name], raw_dir=args.raw_dir)
        results.append(res)
        LOGGER.info(
            "[VALID] %-24s | fps=%2s | files=%2d | %7.2f MB | episodes=%6d | frames=%9d | ee=%s%s",
            res["dataset_name"],
            res["fps"],
            res["downloaded_parquet_files"],
            res["downloaded_parquet_mb"],
            res["downloaded_episodes"],
            res["downloaded_frames"],
            res["ee_pos_col"],
            res["ee_pos_indices"],
        )

    summary = {
        "total_datasets": len(results),
        "total_parquet_files": sum(r["downloaded_parquet_files"] for r in results),
        "total_parquet_mb": round(sum(r["downloaded_parquet_mb"] for r in results), 2),
        "total_downloaded_episodes": sum(r["downloaded_episodes"] for r in results),
        "total_downloaded_frames": sum(r["downloaded_frames"] for r in results),
        "datasets": results,
    }

    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        with args.report_out.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False)
        LOGGER.info("Saved schema inventory report to %s", args.report_out)

    LOGGER.info(
        "TOTAL: %d datasets | %d parquet files | %.2f MB | %d episodes | %d frames",
        summary["total_datasets"],
        summary["total_parquet_files"],
        summary["total_parquet_mb"],
        summary["total_downloaded_episodes"],
        summary["total_downloaded_frames"],
    )


if __name__ == "__main__":
    main()
