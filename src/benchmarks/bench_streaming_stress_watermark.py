"""Stage 5 Extension Benchmark 3: Streaming Saturation Knee & Event-Time Watermark Verification.

Closes the two remaining Structured Streaming research gaps noted in Stage 4:
  1. Mode `saturation`: High-load throughput & latency stress test across
     [5,000, 15,000, 30,000, 50,000] rows/s using pre-serialized JSONL templates so the
     producer never bottlenecks before Spark, exposing the 4-core VM saturation ceiling,
     micro-batch queue buildup, delivery-to-completion latency knee, and drain time surge.
  2. Mode `watermark`: Controlled Event-Time Out-of-Order & Watermark Semantics sweep over
     watermark_delay in {"2 seconds", "5 seconds", "10 seconds"} using the production
     `build_monitoring_query_df` (2s window, 1s slide). Injects exact known counts of
     on-time (0s delay), moderate-late (3.5s delay), and severe-late (8.5s delay) events,
     verifying exact acceptance/drop percentages and Spark state-store memory trade-offs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean

import numpy as np
from pyspark.sql import functions as F

from src.benchmarks.bench_streaming_latency import summarize_batches
from src.benchmarks.common import (
    int_list,
    parser,
    positive_int,
    save_results,
    start_spark,
    trials,
    write_csv,
)
from src.spark_jobs.job4_streaming_monitor import (
    TELEMETRY_SCHEMA,
    build_monitoring_query_df,
    load_yaml,
    run_streaming_monitor,
)
from src.streaming.telemetry_producer import DEFAULT_ROBOT_IDS, load_replay_pool


# ---------------------------------------------------------------------------
# Experiment 3A: High-Load Saturation Knee Benchmark
# ---------------------------------------------------------------------------

def _prebuild_json_templates(pool: list[dict], seed: int) -> list[str]:
    """Pre-serialize base JSON payloads with a placeholder timestamp for ultra-fast publishing."""
    rng = random.Random(seed)
    templates: list[str] = []
    for i, src in enumerate(pool):
        robot_id = DEFAULT_ROBOT_IDS[i % len(DEFAULT_ROBOT_IDS)]
        speed = float(src.get("speed") or 0.0)
        jerk = float(src.get("jerk") or 0.0)
        is_idle = int(src.get("is_idle") or 0)
        injected = "none"
        if i % 16 == 0:
            jerk = round(rng.uniform(900.0, 2000.0), 2)
            injected = "jitter_spike"
        rec = {
            "robot_id": robot_id,
            "dataset_name": str(src["dataset_name"]),
            "episode_index": int(src["episode_index"]),
            "frame_index": int(src["frame_index"]),
            "task_index": int(src["task_index"]),
            "event_time": "__TS__",
            "ee_x": round(float(src["ee_x"]), 5),
            "ee_y": round(float(src["ee_y"]), 5),
            "ee_z": round(float(src["ee_z"]), 5),
            "speed": round(speed, 5),
            "jerk": round(jerk, 4),
            "is_idle": is_idle,
            "injected_fault": injected,
        }
        templates.append(json.dumps(rec, separators=(",", ":")))
    return templates


def _fast_replay(
    templates: list[str],
    input_dir: Path,
    batch_frames: int,
    files: int,
    interval: float,
) -> list[float]:
    """Emit atomic JSONL files up to 50,000+ rows/s without Python per-row dict overhead."""
    n_tpl = len(templates)
    schedule = time.monotonic()
    published: list[float] = []
    cursor = 0

    for index in range(files):
        ts_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        end = cursor + batch_frames
        if end <= n_tpl:
            chunk = "\n".join(templates[cursor:end]) + "\n"
        else:
            parts = []
            rem = batch_frames
            pos = cursor
            while rem > 0:
                take = min(rem, n_tpl - pos)
                parts.extend(templates[pos : pos + take])
                rem -= take
                pos = (pos + take) % n_tpl
            chunk = "\n".join(parts) + "\n"
        cursor = end % n_tpl
        payload = chunk.replace("__TS__", ts_str)

        tmp_path = input_dir / f".tmp_batch_{index:06d}.json"
        final_path = input_dir / f"batch_{index:06d}.json"
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, final_path)
        published.append(time.time())

        if index + 1 < files:
            time.sleep(max(0.0, schedule + (index + 1) * interval - time.monotonic()))

    return published


def _run_saturation_trial(spark, args, templates: list[str], rate: int, repeat: int, root: Path):
    interval = args.file_interval_ms / 1000.0
    batch_frames = max(1, round(rate * interval))
    expected = batch_frames * args.files
    ingress = root / "input"
    ingress.mkdir(parents=True)
    cfg = load_yaml(args.thresholds_config)["streaming"]
    label = f"Saturation {rate} rows/s, trial {repeat}"
    spark.sparkContext.setJobGroup(label, label)

    with ThreadPoolExecutor(max_workers=1) as executor:
        def feed():
            deadline = time.monotonic() + 30
            while not spark.streams.active:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Streaming query did not register")
                time.sleep(0.1)
            return _fast_replay(templates, ingress, batch_frames, args.files, interval)

        producer = executor.submit(feed)
        run = run_streaming_monitor(
            spark=spark,
            stream_input_dir=ingress,
            alerts_dir=root / "alerts",
            metrics_dir=root / "metrics",
            checkpoint_dir=root / "checkpoint",
            streaming_cfg=cfg,
            trigger_interval="1 second",
            duration_sec=args.drain_timeout,
            max_files_per_trigger=args.max_files_per_trigger,
            expected_input_rows=expected,
            query_name=f"sat-{rate}-trial-{repeat}",
        )
        published = producer.result()

    batches = summarize_batches(run["progress"], published, batch_frames, rate, repeat)
    input_rates = [
        b["input_rows_per_sec"]
        for b in batches[1:]
        if math.isfinite(b["input_rows_per_sec"]) and b["input_rows_per_sec"] > 0
    ]
    total_batch_ms = max(sum(b["batch_duration_ms"] for b in batches), 1)
    row = {
        "target_rows_per_s": rate,
        "trial": repeat,
        "published_rows": expected,
        "consumed_rows": run["total_input_rows"],
        "non_empty_batches": len(batches),
        "producer_rows_per_s": (expected - batch_frames) / max(published[-1] - published[0], 1e-6),
        "spark_input_rows_per_s": mean(input_rates) if input_rates else 0.0,
        "spark_processed_rows_per_s": expected * 1000.0 / total_batch_ms,
        "spark_batch_duration_ms": mean(b["batch_duration_ms"] for b in batches),
        "delivery_to_completion_ms": sum(
            b["num_input_rows"] * b["delivery_to_completion_ms"] for b in batches
        ) / expected,
        "max_delivery_to_completion_ms": max(b["max_delivery_to_completion_ms"] for b in batches),
        "max_backlog_files": max(b["backlog_files_at_completion"] for b in batches),
        "drain_s": batches[-1]["elapsed_after_last_publish_s"],
    }
    return row, batches


def run_saturation_benchmark(spark, args, work: Path) -> None:
    pool = load_replay_pool(args.silver_dir, ["stanford_hydra_dataset", "berkeley_autolab_ur5"])
    templates = _prebuild_json_templates(pool, args.seed)
    sat_root = work / "saturation"
    sat_root.mkdir(parents=True)

    # Warm-up Spark JVM & stateful sink
    warmup_args = argparse.Namespace(**{**vars(args), "files": min(args.files, 6)})
    _run_saturation_trial(spark, warmup_args, templates, min(args.rates), 0, sat_root / "warmup")

    rows: list[dict] = []
    all_batches: list[dict] = []
    for repeat, rate in trials(args.rates, args.repeats, args.seed):
        row, b_rows = _run_saturation_trial(spark, args, templates, rate, repeat, sat_root / f"r{rate}-t{repeat}")
        rows.append(row)
        all_batches.extend(b_rows)
        print(
            f"[SAT] rate={rate:>6} t={repeat} | prod={row['producer_rows_per_s']:.0f}/s "
            f"| spark_proc={row['spark_processed_rows_per_s']:.0f}/s | batch={row['spark_batch_duration_ms']:.0f}ms "
            f"| d2c={row['delivery_to_completion_ms']:.0f}ms | backlog={row['max_backlog_files']} | drain={row['drain_s']:.2f}s",
            flush=True,
        )
        write_csv(args.output_dir / "streaming_saturation_batches.csv", all_batches)
        save_results(
            args.output_dir,
            "streaming_saturation",
            rows,
            ("target_rows_per_s",),
            (
                "producer_rows_per_s",
                "spark_input_rows_per_s",
                "spark_processed_rows_per_s",
                "spark_batch_duration_ms",
                "delivery_to_completion_ms",
                "max_delivery_to_completion_ms",
                "max_backlog_files",
                "drain_s",
                "published_rows",
                "consumed_rows",
            ),
        )


# ---------------------------------------------------------------------------
# Experiment 3B: Controlled Out-of-Order & Watermark Semantics Verification
# ---------------------------------------------------------------------------

def _make_wm_event(robot_id: str, event_dt: datetime, idx: int, fault_tag: str) -> dict:
    return {
        "robot_id": robot_id,
        "dataset_name": "stanford_hydra_dataset",
        "episode_index": 0,
        "frame_index": idx,
        "task_index": 0,
        "event_time": event_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "ee_x": 0.1,
        "ee_y": 0.2,
        "ee_z": 0.3,
        "speed": 0.5,
        "jerk": 20.0,
        "is_idle": 0,
        "injected_fault": fault_tag,
    }


def run_single_watermark_experiment(
    spark,
    watermark_sec: int,
    base_cfg: dict,
    root: Path,
    events_per_group_batch: int = 100,
) -> dict:
    """Verify exact acceptance/drop rates for 0s, 3.5s, and 8.5s delayed events under watermark_sec.

    Uses `maxFilesPerTrigger=1` with `availableNow` stepping OR deterministic 1-file-per-batch
    ingestion so Spark advances the watermark cleanly between batches:
      - Batches 0..4 (T = 0, 2, 4, 6, 8s): emit on-time events to establish watermark.
      - Batches 5..9 (T = 10, 12, 14, 16, 18s): emit on-time (T), moderate-late (T_prev - 3.5s),
        and severe-late (T_prev - 8.5s) events, where T_prev = T - 2s is the previous batch's max time.
      - Batches 10..17 (T = 20..34s): emit on-time events to flush all open windows cleanly
        in `outputMode("append")` so every finalized window is emitted exactly once.
    """
    ingress = root / "input"
    out_dir = root / "out"
    ckpt = root / "checkpoint"
    ingress.mkdir(parents=True)

    cfg = dict(base_cfg)
    cfg["watermark_delay"] = f"{watermark_sec} seconds"
    t0 = datetime(2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc)

    sent_counts = {"ontime_0s": 0, "late_5_2s": 0, "late_9_5s": 0}
    total_batches = 18
    base_mtime = time.time() - 60.0
    for b in range(total_batches):
        t_curr = t0 + timedelta(seconds=2 * b)
        records = [
            _make_wm_event("sim-ontime-0s", t_curr, b * 1000 + i, "none")
            for i in range(events_per_group_batch)
        ]
        sent_counts["ontime_0s"] += events_per_group_batch

        if 5 <= b <= 9:
            t_prev = t0 + timedelta(seconds=2 * (b - 1))
            t_late_mod = t_prev - timedelta(seconds=5.2)
            t_late_sev = t_prev - timedelta(seconds=9.5)
            records.extend(
                _make_wm_event("sim-late-5.2s", t_late_mod, b * 1000 + 200 + i, "late_within_wm")
                for i in range(events_per_group_batch)
            )
            records.extend(
                _make_wm_event("sim-late-9.5s", t_late_sev, b * 1000 + 400 + i, "late_beyond_wm")
                for i in range(events_per_group_batch)
            )
            sent_counts["late_5_2s"] += events_per_group_batch
            sent_counts["late_9_5s"] += events_per_group_batch

        path = ingress / f"batch_{b:04d}.json"
        with path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
        # Guarantee strictly monotonic mtime so Spark FileStreamSource reads batches in exact 0..17 order
        os.utime(path, (base_mtime + b, base_mtime + b))

    raw_stream = (
        spark.readStream.schema(TELEMETRY_SCHEMA)
        .option("maxFilesPerTrigger", "1")
        .option("latestFirst", "false")
        .json(str(ingress))
    )
    monitored = build_monitoring_query_df(raw_stream, cfg)

    query = (
        monitored.writeStream.outputMode("append")
        .format("parquet")
        .option("path", str(out_dir))
        .option("checkpointLocation", str(ckpt))
        .trigger(availableNow=True)
        .queryName(f"wm-verify-{watermark_sec}s")
        .start()
    )
    query.awaitTermination(timeout=120)

    # Extract Spark's official state-operator counters (peak state rows + rows dropped by watermark)
    peak_state_rows = 0
    total_dropped_by_wm = 0
    for prog in query.recentProgress:
        for sop in prog.get("stateOperators") or []:
            peak_state_rows = max(peak_state_rows, int(sop.get("numRowsTotal") or 0))
            total_dropped_by_wm += int(sop.get("numRowsDroppedByWatermark") or 0)

    # Read emitted finalized windows (each accepted event belongs to 2 sliding windows: 2s width / 1s slide)
    accepted = {"sim-ontime-0s": 0, "sim-late-5.2s": 0, "sim-late-9.5s": 0}
    if out_dir.exists() and list(out_dir.glob("*.parquet")):
        emitted_df = spark.read.parquet(str(out_dir))
        for r in emitted_df.groupBy("robot_id").agg(F.sum("frame_count").alias("fc")).collect():
            # Divide by 2 because 2s window / 1s slide maps every accepted event into 2 consecutive windows
            accepted[str(r["robot_id"])] = int(r["fc"]) // 2

    emitted_ontime_window_max = t0 + timedelta(seconds=2 * 9)
    ontime_injected_sent = 10 * events_per_group_batch
    ontime_injected_acc = 0
    if out_dir.exists() and list(out_dir.glob("*.parquet")):
        emitted_df = spark.read.parquet(str(out_dir))
        row_ot_exact = (
            emitted_df.filter(
                (F.col("robot_id") == "sim-ontime-0s")
                & (F.col("window_start") <= F.lit(emitted_ontime_window_max))
                & ((F.unix_timestamp("window_start") % 2) == 0)
            )
            .agg(F.sum("frame_count").alias("fc"))
            .collect()[0]
        )
        ontime_injected_acc = int(row_ot_exact["fc"] or 0)

    return {
        "watermark_delay_s": watermark_sec,
        "ontime_0s_sent": ontime_injected_sent,
        "ontime_0s_accepted": ontime_injected_acc,
        "ontime_0s_accept_pct": round(100.0 * ontime_injected_acc / ontime_injected_sent, 2),
        "late_mod_sent": sent_counts["late_5_2s"],
        "late_mod_accepted": accepted["sim-late-5.2s"],
        "late_mod_accept_pct": round(100.0 * accepted["sim-late-5.2s"] / sent_counts["late_5_2s"], 2),
        "late_sev_sent": sent_counts["late_9_5s"],
        "late_sev_accepted": accepted["sim-late-9.5s"],
        "late_sev_accept_pct": round(100.0 * accepted["sim-late-9.5s"] / sent_counts["late_9_5s"], 2),
        "spark_rows_dropped_by_watermark": total_dropped_by_wm,
        "peak_state_store_rows": peak_state_rows,
    }


def run_watermark_verification(spark, args, work: Path) -> None:
    cfg = load_yaml(args.thresholds_config)["streaming"]
    wm_root = work / "watermark"
    wm_root.mkdir(parents=True)

    wm_rows = []
    for wm_sec in args.watermarks:
        res = run_single_watermark_experiment(
            spark,
            watermark_sec=wm_sec,
            base_cfg=cfg,
            root=wm_root / f"wm-{wm_sec}s",
            events_per_group_batch=args.wm_events_per_batch,
        )
        wm_rows.append(res)
        print(
            f"[WM {wm_sec:>2}s] ontime={res['ontime_0s_accept_pct']}% "
            f"| late_mod(5.2s)={res['late_mod_accept_pct']}% | late_sev(9.5s)={res['late_sev_accept_pct']}% "
            f"| spark_dropped={res['spark_rows_dropped_by_watermark']} | peak_state_rows={res['peak_state_store_rows']}",
            flush=True,
        )

    write_csv(args.output_dir / "streaming_watermark_verification.csv", wm_rows)
    (args.output_dir / "streaming_watermark_report.json").write_text(
        json.dumps({"results": wm_rows}, indent=2) + "\n", encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Experiment 3C: Sustained Stability & High-Percentile (P50/P95/P99) Drift
# ---------------------------------------------------------------------------

def _run_sustained_trial(
    spark,
    args,
    templates: list[str],
    rate: int,
    root: Path,
) -> tuple[dict, list[dict]]:
    """Run a sustained streaming trial recording exact per-batch elapsed time and Spark state rows."""
    interval = args.file_interval_ms / 1000.0
    batch_frames = max(1, round(rate * interval))
    n_files = args.sustained_files
    expected = batch_frames * n_files
    ingress = root / "input"
    metrics_dir = root / "metrics"
    alerts_dir = root / "alerts"
    ckpt_dir = root / "checkpoint"
    for d in (ingress, metrics_dir, alerts_dir, ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)
    cfg = load_yaml(args.thresholds_config)["streaming"]
    label = f"Sustained {rate} rows/s ({n_files} files)"
    spark.sparkContext.setJobGroup(label, label)

    raw_stream = (
        spark.readStream.schema(TELEMETRY_SCHEMA)
        .option("maxFilesPerTrigger", str(args.max_files_per_trigger))
        .json(str(ingress))
    )
    monitored_df = build_monitoring_query_df(raw_stream, cfg)

    def _sink_batch(batch_df, batch_id: int) -> None:
        cached = batch_df.withColumn("batch_id", F.lit(int(batch_id))).cache()
        try:
            if cached.count() == 0:
                return
            cached.write.mode("append").parquet(str(metrics_dir))
            alerts_df = cached.filter(F.col("alert_level") != F.lit("NORMAL"))
            if alerts_df.count() > 0:
                alerts_df.write.mode("append").parquet(str(alerts_dir))
        finally:
            cached.unpersist()

    progress_by_id: dict[int, dict] = {}
    state_by_id: dict[int, int] = {}

    def _poll_progress(q) -> None:
        for p in q.recentProgress:
            bid = int(p.get("batchId", -1))
            if bid < 0:
                continue
            n_in = int(p.get("numInputRows") or 0)
            sops = p.get("stateOperators") or []
            s_rows = sum(int(s.get("numRowsTotal") or 0) for s in sops)
            if n_in > 0 or bid not in progress_by_id:
                dur = p.get("durationMs") or {}
                progress_by_id[bid] = {
                    "batch_id": bid,
                    "timestamp": p.get("timestamp", ""),
                    "num_input_rows": n_in,
                    "input_rows_per_sec": float(p.get("inputRowsPerSecond") or 0.0),
                    "processed_rows_per_sec": float(p.get("processedRowsPerSecond") or 0.0),
                    "batch_duration_ms": int(p.get("batchDuration") or dur.get("triggerExecution") or 0),
                    "trigger_execution_ms": int(dur.get("triggerExecution") or 0),
                }
                state_by_id[bid] = s_rows

    query = (
        monitored_df.writeStream.outputMode("update")
        .option("checkpointLocation", str(ckpt_dir))
        .foreachBatch(_sink_batch)
        .trigger(processingTime="1 second")
        .queryName(f"sustained-{rate}")
        .start()
    )

    with ThreadPoolExecutor(max_workers=1) as executor:
        def feed():
            deadline = time.monotonic() + 30
            while not query.isActive:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Streaming query did not activate")
                time.sleep(0.1)
            return _fast_replay(templates, ingress, batch_frames, n_files, interval)

        producer = executor.submit(feed)
        t0 = time.perf_counter()
        try:
            while query.isActive and (time.perf_counter() - t0) < args.sustained_drain_timeout:
                _poll_progress(query)
                consumed = sum(r["num_input_rows"] for r in progress_by_id.values())
                if consumed >= expected:
                    break
                time.sleep(0.25)
            query.stop()
            query.awaitTermination(timeout=15)
        finally:
            _poll_progress(query)
            if query.isActive:
                query.stop()
        published = producer.result()

    prog_rows = [progress_by_id[k] for k in sorted(progress_by_id.keys())]
    total_consumed = sum(r["num_input_rows"] for r in prog_rows)
    batches = summarize_batches(prog_rows, published, batch_frames, rate, 1)
    t_pub_start = published[0]
    t_pub_end = published[-1]

    enriched_batches: list[dict] = []
    for idx, b in enumerate(batches):
        bid = int(b["batch_id"])
        start_ts = datetime.fromisoformat(str(b["timestamp"]).replace("Z", "+00:00")).timestamp()
        completion_ts = start_ts + float(b["batch_duration_ms"]) / 1000.0
        elapsed_from_start_s = round(max(0.0, completion_ts - t_pub_start), 3)
        enriched = dict(b)
        enriched["batch_seq"] = idx + 1
        enriched["elapsed_from_start_s"] = elapsed_from_start_s
        enriched["state_rows_total"] = state_by_id.get(bid, 0)
        enriched["phase"] = "steady_publish" if completion_ts <= t_pub_end else "post_publish_drain"
        enriched_batches.append(enriched)

    d2c_arr = np.array([float(b["delivery_to_completion_ms"]) for b in enriched_batches], dtype=np.float64)
    batch_ms_arr = np.array([float(b["batch_duration_ms"]) for b in enriched_batches], dtype=np.float64)
    state_arr = np.array([int(b["state_rows_total"]) for b in enriched_batches], dtype=np.int64)
    mid = max(1, len(enriched_batches) // 2)
    first_half_ms = float(np.mean(d2c_arr[:mid]))
    second_half_ms = float(np.mean(d2c_arr[mid:])) if len(d2c_arr) > mid else first_half_ms
    total_batch_ms = max(float(np.sum(batch_ms_arr)), 1.0)

    summary = {
        "target_rows_per_s": rate,
        "publish_files": n_files,
        "publish_duration_s": round(t_pub_end - t_pub_start, 2),
        "published_rows": expected,
        "consumed_rows": int(total_consumed),
        "non_empty_batches": len(enriched_batches),
        "producer_rows_per_s": round((expected - batch_frames) / max(t_pub_end - t_pub_start, 1e-6), 1),
        "spark_processed_rows_per_s": round(expected * 1000.0 / total_batch_ms, 1),
        "batch_duration_p50_ms": round(float(np.percentile(batch_ms_arr, 50)), 1),
        "batch_duration_p95_ms": round(float(np.percentile(batch_ms_arr, 95)), 1),
        "d2c_mean_ms": round(float(np.mean(d2c_arr)), 1),
        "d2c_p50_ms": round(float(np.percentile(d2c_arr, 50)), 1),
        "d2c_p95_ms": round(float(np.percentile(d2c_arr, 95)), 1),
        "d2c_p99_ms": round(float(np.percentile(d2c_arr, 99)), 1),
        "d2c_max_ms": round(float(np.max(d2c_arr)), 1),
        "first_half_d2c_mean_ms": round(first_half_ms, 1),
        "second_half_d2c_mean_ms": round(second_half_ms, 1),
        "latency_drift_ratio": round(second_half_ms / max(first_half_ms, 1e-6), 3),
        "peak_backlog_files": int(max(b["backlog_files_at_completion"] for b in enriched_batches)),
        "drain_s": round(float(enriched_batches[-1]["elapsed_after_last_publish_s"]), 2),
        "mean_state_rows": round(float(np.mean(state_arr)), 1),
        "peak_state_rows": int(np.max(state_arr)),
    }
    return summary, enriched_batches


def run_sustained_stability(spark, args, work: Path) -> None:
    pool = load_replay_pool(args.silver_dir, ["stanford_hydra_dataset", "berkeley_autolab_ur5"])
    templates = _prebuild_json_templates(pool, args.seed)
    sus_root = work / "sustained"
    sus_root.mkdir(parents=True)

    # Thorough JVM + Catalyst + stateful Parquet sink warm-up before timed sustained trials
    warmup_args = argparse.Namespace(**{**vars(args), "sustained_files": 20})
    _run_sustained_trial(spark, warmup_args, templates, min(args.sustained_rates), sus_root / "warmup")
    shutil.rmtree(sus_root / "warmup", ignore_errors=True)

    summaries: list[dict] = []
    all_batches: list[dict] = []
    for rate in args.sustained_rates:
        run_dir = sus_root / f"sus-{rate}"
        summary, batches = _run_sustained_trial(spark, args, templates, rate, run_dir)
        shutil.rmtree(run_dir, ignore_errors=True)
        summaries.append(summary)
        all_batches.extend(batches)
        print(
            f"[SUSTAINED {rate:>6}/s] pub={summary['publish_duration_s']}s rows={summary['consumed_rows']}/{summary['published_rows']} "
            f"| d2c P50={summary['d2c_p50_ms']:.0f}ms P95={summary['d2c_p95_ms']:.0f}ms P99={summary['d2c_p99_ms']:.0f}ms "
            f"| drift={summary['latency_drift_ratio']:.2f}x | backlog={summary['peak_backlog_files']} "
            f"| drain={summary['drain_s']:.2f}s | peak_state={summary['peak_state_rows']}",
            flush=True,
        )
        write_csv(args.output_dir / "streaming_sustained_summary.csv", summaries)
        write_csv(args.output_dir / "streaming_sustained_batches.csv", all_batches)


def main():
    cli = parser(__doc__)
    cli.set_defaults(output_dir=Path("outputs/stage5_extensions"), shuffle_partitions=4, driver_memory="6g")
    cli.add_argument("--mode", choices=("saturation", "watermark", "sustained", "all"), default="all")
    cli.add_argument("--rates", type=int_list, default=[5000, 25000, 75000, 150000])
    cli.add_argument("--sustained-rates", type=int_list, default=[25000, 120000])
    cli.add_argument("--sustained-files", type=positive_int, default=100)
    cli.add_argument("--sustained-drain-timeout", type=positive_int, default=300)
    cli.add_argument("--watermarks", type=int_list, default=[2, 5, 10])
    cli.add_argument("--wm-events-per-batch", type=positive_int, default=100)
    cli.add_argument("--file-interval-ms", type=positive_int, default=500)
    cli.add_argument("--files", type=positive_int, default=20)
    cli.add_argument("--drain-timeout", type=positive_int, default=180)
    cli.add_argument("--max-files-per-trigger", type=positive_int, default=4)
    cli.add_argument("--thresholds-config", type=Path, default=Path("config/thresholds.yaml"))
    args = cli.parse_args()

    spark = start_spark(args, f"streaming_stress_{args.mode}", adaptive=False)
    try:
        with tempfile.TemporaryDirectory(prefix="stream-stress-", dir=args.work_dir) as work:
            if args.mode in ("watermark", "all"):
                run_watermark_verification(spark, args, Path(work))
            if args.mode in ("saturation", "all"):
                run_saturation_benchmark(spark, args, Path(work))
            if args.mode == "sustained":
                run_sustained_stability(spark, args, Path(work))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
