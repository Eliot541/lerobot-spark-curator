"""Real-time robot telemetry JSON micro-batch replay simulator.

Reads real Silver Parquet trajectory frames and emits atomic JSONL micro-batches
into `data/stream_input/` at a configurable event rate (rows/sec) across multiple
simulated robots, with optional deterministic fault injection (jitter spikes and
communication stalls) for live alerting demos and latency benchmarking.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

LOGGER = logging.getLogger(__name__)

DEFAULT_ROBOT_IDS = ["franka-01", "franka-02", "ur5-01", "franka-03"]
READ_COLS = [
    "episode_index",
    "frame_index",
    "task_index",
    "ee_x",
    "ee_y",
    "ee_z",
    "speed",
    "jerk",
    "is_idle",
]


def load_replay_pool(
    silver_dir: Path,
    datasets: list[str] | None = None,
    max_rows_per_dataset: int = 10000,
) -> list[dict[str, Any]]:
    """Load a compact in-memory replay pool of real Silver trajectory frames."""
    pool: list[dict[str, Any]] = []
    if datasets:
        part_dirs = [silver_dir / f"dataset_name={ds}" for ds in datasets]
    else:
        part_dirs = sorted(p for p in silver_dir.glob("dataset_name=*") if p.is_dir())

    for part_dir in part_dirs:
        if not part_dir.exists():
            continue
        ds_name = part_dir.name.split("dataset_name=", 1)[-1]
        pq_files = sorted(part_dir.glob("*.parquet"))
        loaded_ds = 0
        for pf in pq_files:
            if loaded_ds >= max_rows_per_dataset:
                break
            table = pq.read_table(pf, columns=READ_COLS)
            remaining = max_rows_per_dataset - loaded_ds
            if table.num_rows > remaining:
                table = table.slice(0, remaining)
            rows = table.to_pylist()
            for r in rows:
                r["dataset_name"] = ds_name
                pool.append(r)
            loaded_ds += len(rows)

    if not pool:
        raise FileNotFoundError(f"No Silver Parquet frames found under {silver_dir}")
    return pool


def build_batch_records(
    pool: list[dict[str, Any]],
    cursor: int,
    batch_size: int,
    robot_ids: list[str],
    rng: random.Random,
    inject_anomaly_prob: float,
    base_time: datetime | None = None,
    late_event_ratio: float = 0.0,
    late_within_watermark_sec: float = 3.5,
    late_beyond_watermark_sec: float = 8.5,
) -> tuple[list[dict[str, Any]], int, str]:
    """Build one JSONL micro-batch of telemetry events with optional fault & late-event injection."""
    now = base_time or datetime.now(timezone.utc)
    event_ts_str = now.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    within_ts_str = (now - timedelta(seconds=late_within_watermark_sec)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    beyond_ts_str = (now - timedelta(seconds=late_beyond_watermark_sec)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    fault_mode = "none"
    fault_robot = None
    if inject_anomaly_prob > 0.0 and rng.random() < inject_anomaly_prob:
        fault_mode = rng.choice(["jitter_spike", "comm_stall"])
        fault_robot = rng.choice(robot_ids)

    records: list[dict[str, Any]] = []
    pool_len = len(pool)
    n_late_total = int(round(batch_size * max(0.0, min(1.0, late_event_ratio))))
    n_late_within = n_late_total // 2
    n_late_beyond = n_late_total - n_late_within

    for i in range(batch_size):
        src = pool[(cursor + i) % pool_len]
        robot_id = robot_ids[i % len(robot_ids)]

        speed = float(src.get("speed") or 0.0)
        jerk = float(src.get("jerk") or 0.0)
        is_idle = int(src.get("is_idle") or 0)
        injected = "none"
        rec_ts = event_ts_str

        if i < n_late_within:
            rec_ts = within_ts_str
            injected = "late_within_wm"
        elif i < n_late_within + n_late_beyond:
            rec_ts = beyond_ts_str
            injected = "late_beyond_wm"

        if fault_robot is not None and robot_id == fault_robot:
            if fault_mode == "jitter_spike":
                jerk = round(rng.uniform(900.0, 2200.0), 3)
                speed = round(max(speed, rng.uniform(4.0, 12.0)), 4)
                is_idle = 0
                injected = "jitter_spike" if injected == "none" else f"{injected}+jitter_spike"
            elif fault_mode == "comm_stall":
                speed = 0.0
                jerk = 0.0
                is_idle = 1
                injected = "comm_stall" if injected == "none" else f"{injected}+comm_stall"

        records.append(
            {
                "robot_id": robot_id,
                "dataset_name": str(src["dataset_name"]),
                "episode_index": int(src["episode_index"]),
                "frame_index": int(src["frame_index"]),
                "task_index": int(src["task_index"]),
                "event_time": rec_ts,
                "ee_x": round(float(src["ee_x"]), 5),
                "ee_y": round(float(src["ee_y"]), 5),
                "ee_z": round(float(src["ee_z"]), 5),
                "speed": round(speed, 5),
                "jerk": round(jerk, 4),
                "is_idle": is_idle,
                "injected_fault": injected,
            }
        )

    next_cursor = (cursor + batch_size) % pool_len
    return records, next_cursor, fault_mode


def write_batch_atomic(records: list[dict[str, Any]], output_dir: Path, batch_idx: int) -> Path:
    """Atomically write a JSONL batch file so Spark Structured Streaming never reads partial writes."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = output_dir / f".tmp_batch_{batch_idx:06d}.json"
    final_path = output_dir / f"batch_{batch_idx:06d}.json"
    with tmp_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
    os.replace(tmp_path, final_path)
    return final_path


def run_producer(
    silver_dir: Path,
    output_dir: Path,
    datasets: list[str] | None = None,
    rate_rows_per_sec: int = 1000,
    batch_interval_sec: float = 0.5,
    num_batches: int = 20,
    robot_ids: list[str] | None = None,
    inject_anomaly_prob: float = 0.2,
    late_event_ratio: float = 0.0,
    late_within_watermark_sec: float = 3.5,
    late_beyond_watermark_sec: float = 8.5,
    clean_start: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Replay Silver frames into output_dir at the configured target rate."""
    if clean_start and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    robots = robot_ids or list(DEFAULT_ROBOT_IDS)
    pool = load_replay_pool(silver_dir=silver_dir, datasets=datasets)
    rng = random.Random(seed)
    batch_size = max(1, int(round(rate_rows_per_sec * batch_interval_sec)))

    cursor = 0
    total_rows = 0
    fault_batches = {"jitter_spike": 0, "comm_stall": 0, "none": 0}
    t0 = time.perf_counter()

    for b_idx in range(1, num_batches + 1):
        t_batch = time.perf_counter()
        records, cursor, fault_mode = build_batch_records(
            pool=pool,
            cursor=cursor,
            batch_size=batch_size,
            robot_ids=robots,
            rng=rng,
            inject_anomaly_prob=inject_anomaly_prob,
            late_event_ratio=late_event_ratio,
            late_within_watermark_sec=late_within_watermark_sec,
            late_beyond_watermark_sec=late_beyond_watermark_sec,
        )
        write_batch_atomic(records, output_dir, b_idx)
        total_rows += len(records)
        fault_batches[fault_mode] = fault_batches.get(fault_mode, 0) + 1

        if b_idx < num_batches and batch_interval_sec > 0:
            elapsed_batch = time.perf_counter() - t_batch
            sleep_sec = batch_interval_sec - elapsed_batch
            if sleep_sec > 0:
                time.sleep(sleep_sec)

    elapsed = max(time.perf_counter() - t0, 1e-6)
    summary = {
        "batches_emitted": num_batches,
        "batch_size": batch_size,
        "total_rows_emitted": total_rows,
        "target_rate_rows_per_sec": rate_rows_per_sec,
        "actual_rate_rows_per_sec": round(total_rows / elapsed, 2),
        "fault_batches": fault_batches,
        "elapsed_sec": round(elapsed, 2),
    }
    LOGGER.info(
        "Producer finished: %d batches, %d rows in %.2fs (actual %.1f rows/s, faults=%s)",
        num_batches,
        total_rows,
        elapsed,
        summary["actual_rate_rows_per_sec"],
        fault_batches,
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay Silver trajectories as JSON telemetry micro-batches.")
    parser.add_argument("--silver-dir", type=Path, default=Path("data/silver"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/stream_input"))
    parser.add_argument("--datasets", type=str, default="stanford_hydra_dataset,berkeley_autolab_ur5")
    parser.add_argument("--rate-rows-per-sec", type=int, default=1000)
    parser.add_argument("--batch-interval-sec", type=float, default=0.5)
    parser.add_argument("--num-batches", type=int, default=20)
    parser.add_argument("--inject-anomaly-prob", type=float, default=0.25)
    parser.add_argument("--late-event-ratio", type=float, default=0.0)
    parser.add_argument("--late-within-watermark-sec", type=float, default=3.5)
    parser.add_argument("--late-beyond-watermark-sec", type=float, default=8.5)
    parser.add_argument("--clean-start", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()] if args.datasets else None
    run_producer(
        silver_dir=args.silver_dir,
        output_dir=args.output_dir,
        datasets=datasets,
        rate_rows_per_sec=args.rate_rows_per_sec,
        batch_interval_sec=args.batch_interval_sec,
        num_batches=args.num_batches,
        inject_anomaly_prob=args.inject_anomaly_prob,
        late_event_ratio=args.late_event_ratio,
        late_within_watermark_sec=args.late_within_watermark_sec,
        late_beyond_watermark_sec=args.late_beyond_watermark_sec,
        clean_start=args.clean_start,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
