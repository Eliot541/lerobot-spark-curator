"""Build the Berkeley Cable Routing screening report without touching baseline partitions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.ingest.inspect_schema import inspect_dataset
from src.spark_jobs.job1_etl_clean import load_yaml, run_etl_for_dataset
from src.spark_jobs.job2_quality_scoring import score_episodes
from src.spark_jobs.spark_session import build_spark_session

DATASET = "berkeley_cable_routing"
COLUMNS = (
    "episode_index", "quality_tier", "quality_score", "primary_issue", "ep_len",
    "duration_sec", "idle_ratio", "spike_ratio", "time_break_ratio",
    "s_smooth", "s_active", "s_integrity", "s_duration",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/cable_screening"))
    parser.add_argument("--datasets-config", type=Path, default=Path("config/datasets.yaml"))
    parser.add_argument("--thresholds-config", type=Path, default=Path("config/thresholds.yaml"))
    parser.add_argument("--master", default="local[2]")
    args = parser.parse_args()
    spec = load_yaml(args.datasets_config)["datasets"][DATASET]
    thresholds = load_yaml(args.thresholds_config)
    schema = inspect_dataset(DATASET, spec, args.raw_dir)
    if (
        schema["status"] != "VALID"
        or schema["downloaded_episodes"] != schema["meta_total_episodes"]
        or schema["downloaded_frames"] != schema["meta_total_frames"]
    ):
        raise ValueError("Expected a complete Berkeley Cable Routing snapshot")

    spark = build_spark_session(
        app_name="cable-screening", master=args.master, driver_memory="2g", shuffle_partitions=4,
        extra_configs={"spark.ui.enabled": "false"},
    )
    try:
        with TemporaryDirectory(prefix="cable-screening-") as tmp:
            silver = Path(tmp) / "silver"
            funnel = run_etl_for_dataset(spark, DATASET, spec, thresholds, args.raw_dir, silver)
            frames = spark.read.parquet(str(silver))
            episodes = score_episodes(frames, thresholds).select(*COLUMNS).orderBy("episode_index").toPandas()
    finally:
        spark.stop()

    if (
        episodes.empty or not episodes.episode_index.is_unique
        or len(episodes) != funnel["silver_episodes"]
        or episodes.ep_len.sum() != funnel["silver_frames"]
        or not episodes.quality_score.between(0, 100).all()
    ):
        raise ValueError("Episode scores do not reconcile with cleaned frames")
    summary = {
        "dataset_name": DATASET,
        "repo_id": spec["repo_id"],
        "fps": spec["fps"],
        "raw_frames": funnel["raw_frames"],
        "scored_frames": funnel["silver_frames"],
        "scored_episodes": len(episodes),
        "min_episode_frames": thresholds["cleaning"]["min_episode_frames"],
        "tiers": thresholds["quality_scoring"]["tiers"],
        "tier_counts": episodes.quality_tier.value_counts().to_dict(),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    episodes.round(6).to_csv(args.output_dir / "episodes.csv", index=False, lineterminator="\n")
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
