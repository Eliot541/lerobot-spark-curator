"""Stage 5 Extension Job 6: Plug-and-Play VLA Dataset (LIBERO-Plus) Onboarding & Sim-vs-Real Audit.

Demonstrates zero-core-code extensibility of the Bronze -> Silver -> Gold Spark platform:
  1. Validates `/srv/lerobot/v1/raw/libero_plus` (2.24M frames, 14,347 episodes, 40 tasks, 20 Hz)
     via the unmodified `src.ingest.inspect_schema.inspect_dataset` against the new declarative
     entry in `config/datasets.yaml`.
  2. Executes the unmodified production `job1_etl_clean.run_etl_for_dataset` and
     `job2_quality_scoring.score_episodes` to produce full cleaning funnel and quality tiers.
  3. Compares kinematic, physical, and quality distributions between VLA Benchmark (`libero_plus`)
     and Real-Robot Teleoperation (`droid_1_0_1` + baseline 6 datasets), including scale-aware
     gripper actuation transitions and trajectory straightness efficiency.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import tempfile
import time
from pathlib import Path
from typing import Any

import yaml
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from src.ingest.inspect_schema import inspect_dataset
from src.spark_jobs.job1_etl_clean import run_etl_for_dataset
from src.spark_jobs.job2_quality_scoring import score_episodes, summarize_by_dataset
from src.spark_jobs.spark_session import build_spark_session

LOGGER = logging.getLogger(__name__)


def summarize_vla_kinematics(silver_df: DataFrame, dataset_label: str) -> dict[str, Any]:
    """Compute scale-aware physical & kinematic profile for cross-domain (Sim/VLA vs Real) comparison."""
    # Scale-aware gripper toggle threshold: 5% of dataset P99-P01 gripper span so both
    # normalized [0,1] grippers (DROID) and meter-unit [0,0.04m] Franka fingers (LIBERO) compare fairly.
    q_bounds = silver_df.approxQuantile("gripper", [0.01, 0.99], 0.005)
    g_span = max(float(q_bounds[1] - q_bounds[0]), 1e-4) if len(q_bounds) == 2 else 1.0
    toggle_eps = 0.05 * g_span

    ep_win = Window.partitionBy("dataset_name", "episode_index").orderBy("frame_index")
    ep_full = ep_win.rowsBetween(Window.unboundedPreceding, Window.unboundedFollowing)

    ep_df = (
        silver_df.withColumn("_prev_g", F.lag("gripper", 1).over(ep_win))
        .withColumn(
            "_g_toggle",
            F.when(
                F.col("gripper").isNotNull()
                & F.col("_prev_g").isNotNull()
                & (F.abs(F.col("gripper") - F.col("_prev_g")) > F.lit(toggle_eps)),
                F.lit(1),
            ).otherwise(F.lit(0)),
        )
        .withColumn("_sx", F.first("ee_x").over(ep_full))
        .withColumn("_sy", F.first("ee_y").over(ep_full))
        .withColumn("_sz", F.first("ee_z").over(ep_full))
        .withColumn("_ex", F.last("ee_x").over(ep_full))
        .withColumn("_ey", F.last("ee_y").over(ep_full))
        .withColumn("_ez", F.last("ee_z").over(ep_full))
        .groupBy("dataset_name", "episode_index")
        .agg(
            F.count("*").alias("ep_len"),
            F.mean("speed").alias("mean_speed"),
            F.percentile_approx("jerk", 0.95, 1000).alias("p95_jerk"),
            F.mean("is_idle").alias("idle_ratio"),
            F.mean("is_spike").alias("spike_ratio"),
            F.sum("ee_step_dist").alias("path_length"),
            (F.max("ee_z") - F.min("ee_z")).alias("z_span"),
            F.first("_sx").alias("_sx"),
            F.first("_sy").alias("_sy"),
            F.first("_sz").alias("_sz"),
            F.first("_ex").alias("_ex"),
            F.first("_ey").alias("_ey"),
            F.first("_ez").alias("_ez"),
            F.sum("_g_toggle").alias("gripper_toggles"),
        )
        .withColumn(
            "net_displacement",
            F.sqrt(
                F.pow(F.col("_ex") - F.col("_sx"), 2)
                + F.pow(F.col("_ey") - F.col("_sy"), 2)
                + F.pow(F.col("_ez") - F.col("_sz"), 2)
            ),
        )
        .withColumn(
            "straightness_ratio",
            F.least(F.lit(1.0), F.col("net_displacement") / F.greatest(F.col("path_length"), F.lit(1e-6))),
        )
    )

    agg = (
        ep_df.agg(
            F.count("*").alias("episodes"),
            F.round(F.mean("ep_len"), 1).alias("mean_ep_len"),
            F.round(F.percentile_approx("ep_len", 0.5, 1000), 1).alias("median_ep_len"),
            F.round(F.mean("mean_speed"), 4).alias("mean_speed"),
            F.round(F.percentile_approx("p95_jerk", 0.5, 1000), 2).alias("median_p95_jerk"),
            F.round(F.mean("idle_ratio") * 100.0, 2).alias("mean_idle_pct"),
            F.round(F.mean("spike_ratio") * 100.0, 2).alias("mean_spike_pct"),
            F.round(F.mean("path_length"), 4).alias("mean_path_length_m"),
            F.round(F.mean("net_displacement"), 4).alias("mean_net_disp_m"),
            F.round(F.mean("straightness_ratio"), 4).alias("mean_straightness"),
            F.round(F.mean("z_span"), 4).alias("mean_z_span_m"),
            F.round(F.mean("gripper_toggles"), 2).alias("mean_gripper_toggles"),
        )
        .collect()[0]
        .asDict()
    )
    agg["dataset_name"] = dataset_label
    agg["gripper_span_p99_p01"] = round(g_span, 5)
    agg["gripper_toggle_eps"] = round(toggle_eps, 5)
    return agg


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", type=Path, default=Path("/srv/lerobot/v1/raw"))
    p.add_argument("--datasets-config", type=Path, default=Path("config/datasets.yaml"))
    p.add_argument("--thresholds-config", type=Path, default=Path("config/thresholds.yaml"))
    p.add_argument("--baseline-quality-json", type=Path, default=Path("outputs/quality_summary.json"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/stage5_extensions"))
    p.add_argument("--work-dir", type=Path, default=Path("/tmp"))
    p.add_argument("--master", default="local[4]")
    p.add_argument("--driver-memory", default="6g")
    p.add_argument("--shuffle-partitions", type=int, default=16)
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    with args.datasets_config.open("r", encoding="utf-8") as fh:
        ds_cfg = yaml.safe_load(fh)
    with args.thresholds_config.open("r", encoding="utf-8") as fh:
        thresholds = yaml.safe_load(fh)

    if "libero_plus" not in ds_cfg["datasets"]:
        raise KeyError("libero_plus not found in datasets.yaml")

    t0 = time.perf_counter()

    # 1. Schema validation using unmodified Stage 1 inspector
    schema_check = inspect_dataset("libero_plus", ds_cfg["datasets"]["libero_plus"], args.raw_dir)
    if schema_check.get("status") != "VALID":
        raise RuntimeError(f"libero_plus schema check failed: {schema_check}")
    LOGGER.info(
        "[VLA] Schema check PASSED for libero_plus: %d parquet files (%s frames, %s episodes), fps=%s",
        schema_check.get("downloaded_parquet_files", 0),
        schema_check.get("downloaded_frames", 0),
        schema_check.get("downloaded_episodes", 0),
        schema_check.get("fps"),
    )

    spark = build_spark_session(
        app_name="LeRobot-Stage5-VLA-LiberoPlus",
        master=args.master,
        driver_memory=args.driver_memory,
        shuffle_partitions=args.shuffle_partitions,
    )
    try:
        with tempfile.TemporaryDirectory(prefix="vla-libero-", dir=args.work_dir) as tmp:
            silver_dir = Path(tmp) / "silver"
            silver_dir.mkdir()

            # 2. Unmodified Job 1 ETL on libero_plus (full 2.24M frames, 14,347 episodes)
            libero_funnel = run_etl_for_dataset(
                spark=spark,
                dataset_name="libero_plus",
                spec=ds_cfg["datasets"]["libero_plus"],
                raw_dir=args.raw_dir,
                silver_dir=silver_dir,
                thresholds=thresholds,
            )
            LOGGER.info("[VLA] Job 1 ETL finished on libero_plus: %s", libero_funnel)

            # 3. Unmodified Job 2 Quality Scoring on libero_plus Silver
            libero_silver = spark.read.parquet(str(silver_dir)).filter(F.col("dataset_name") == "libero_plus")
            scored_libero = score_episodes(libero_silver, thresholds).cache()
            libero_q_summary = summarize_by_dataset(scored_libero).collect()[0].asDict()
            issue_rows = [
                r.asDict()
                for r in scored_libero.groupBy("quality_tier", "primary_issue")
                .agg(F.count("*").alias("episodes"))
                .orderBy("quality_tier", F.desc("episodes"))
                .collect()
            ]
            scored_libero.unpersist()

            # 4. Physical / Kinematic profile on libero_plus AND real-robot droid_1_0_1 (for apples-to-apples Sim vs Real comparison)
            libero_kin = summarize_vla_kinematics(libero_silver, "libero_plus")
            LOGGER.info("[VLA] libero_plus kinematic profile: %s", libero_kin)

            # Also build DROID Silver sample (first 4 shards ~1.3M frames, or full droid from /srv/lerobot/v1/raw) for scale-aware comparison
            droid_kin = None
            if (args.raw_dir / "droid_1_0_1").exists():
                LOGGER.info("[VLA] Running Job 1 ETL on droid_1_0_1 from shared raw dir for exact Sim-vs-Real comparison...")
                run_etl_for_dataset(
                    spark=spark,
                    dataset_name="droid_1_0_1",
                    spec=ds_cfg["datasets"]["droid_1_0_1"],
                    raw_dir=args.raw_dir,
                    silver_dir=silver_dir,
                    thresholds=thresholds,
                )
                droid_silver = spark.read.parquet(str(silver_dir)).filter(F.col("dataset_name") == "droid_1_0_1")
                droid_kin = summarize_vla_kinematics(droid_silver, "droid_1_0_1")
                LOGGER.info("[VLA] droid_1_0_1 kinematic profile: %s", droid_kin)

        # Merge quality comparison table (6 baseline datasets + new libero_plus)
        baseline_q = json.loads(args.baseline_quality_json.read_text(encoding="utf-8"))
        q_rows = []
        for ds in baseline_q["datasets"]:
            q_rows.append(
                {
                    "dataset_name": ds["dataset_name"],
                    "domain": "2D Sim" if ds["dataset_name"] == "pusht" else "Real-Robot Teleop",
                    "total_episodes": ds["total_episodes"],
                    "total_frames": ds["total_frames"],
                    "gold_episode_pct": ds["gold_episode_pct"],
                    "silver_episode_pct": ds["silver_episode_pct"],
                    "reject_episode_pct": ds["reject_episode_pct"],
                    "mean_quality_score": ds["mean_quality_score"],
                    "mean_s_smooth": ds["mean_s_smooth"],
                    "mean_s_active": ds["mean_s_active"],
                    "mean_s_integrity": ds["mean_s_integrity"],
                    "mean_s_duration": ds["mean_s_duration"],
                    "mean_idle_ratio": ds["mean_idle_ratio"],
                    "mean_spike_ratio": ds["mean_spike_ratio"],
                }
            )
        q_rows.append(
            {
                "dataset_name": "libero_plus",
                "domain": "VLA Benchmark (New)",
                "total_episodes": int(libero_q_summary["total_episodes"]),
                "total_frames": int(libero_q_summary["total_frames"]),
                "gold_episode_pct": float(libero_q_summary["gold_episode_pct"]),
                "silver_episode_pct": float(libero_q_summary["silver_episode_pct"]),
                "reject_episode_pct": float(libero_q_summary["reject_episode_pct"]),
                "mean_quality_score": float(libero_q_summary["mean_quality_score"]),
                "mean_s_smooth": float(libero_q_summary["mean_s_smooth"]),
                "mean_s_active": float(libero_q_summary["mean_s_active"]),
                "mean_s_integrity": float(libero_q_summary["mean_s_integrity"]),
                "mean_s_duration": float(libero_q_summary["mean_s_duration"]),
                "mean_idle_ratio": float(libero_q_summary["mean_idle_ratio"]),
                "mean_spike_ratio": float(libero_q_summary["mean_spike_ratio"]),
            }
        )
        _write_csv(args.output_dir / "vla_quality_comparison.csv", q_rows)

        sim_vs_real_rows = [libero_kin] + ([droid_kin] if droid_kin is not None else [])
        _write_csv(args.output_dir / "vla_sim_vs_real_kinematics.csv", sim_vs_real_rows)

        # Sanitize schema_check paths before saving
        schema_clean = {k: v for k, v in schema_check.items() if "path" not in k.lower()}
        total_combined_frames = int(baseline_q["total_frames"]) + int(libero_q_summary["total_frames"])
        total_combined_episodes = int(baseline_q["total_episodes"]) + int(libero_q_summary["total_episodes"])

        report = {
            "dataset_name": "libero_plus",
            "zero_core_code_changes": True,
            "schema_validation": schema_clean,
            "etl_funnel": libero_funnel,
            "quality_summary": libero_q_summary,
            "issue_breakdown": issue_rows,
            "sim_vs_real_kinematics": sim_vs_real_rows,
            "expanded_platform_totals": {
                "total_datasets": 7,
                "total_frames": total_combined_frames,
                "total_episodes": total_combined_episodes,
            },
            "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        (args.output_dir / "vla_libero_plus_report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        LOGGER.info(
            "[VLA] Completed cleanly in %.2fs | Combined platform: 7 datasets, %d frames, %d episodes",
            report["total_elapsed_sec"],
            total_combined_frames,
            total_combined_episodes,
        )
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
