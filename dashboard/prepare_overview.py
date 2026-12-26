"""Build the first seven episode extracts. Job 7 supplies dataset eight directly."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from dashboard.overview import episode_columns, load_overview
from src.spark_jobs.job1_etl_clean import run_etl_for_dataset, load_yaml
from src.spark_jobs.job2_quality_scoring import score_episodes
from src.spark_jobs.spark_session import build_spark_session


def score_libero(raw_dir: Path) -> pd.DataFrame:
    spec = load_yaml(Path("config/datasets.yaml"))["datasets"]["libero_plus"]
    thresholds = load_yaml(Path("config/thresholds.yaml"))
    spark = build_spark_session(app_name="libero-overview", master="local[4]", driver_memory="6g",
                                shuffle_partitions=16, extra_configs={"spark.ui.enabled": "false"})
    try:
        with TemporaryDirectory(prefix="overview-libero-") as tmp:
            silver = Path(tmp) / "silver"
            funnel = run_etl_for_dataset(spark, "libero_plus", spec, thresholds, raw_dir, silver)
            print(funnel, flush=True)
            scored = score_episodes(spark.read.parquet(str(silver)), thresholds)
            return scored.select("dataset_name", "episode_index", "ep_len", "quality_score", "quality_tier",
                                 "idle_frames", "spike_frames", "primary_issue").toPandas()
    finally:
        spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("data/gold/episode_quality"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--libero-scores", type=Path, help="Reuse a Job 2 LIBERO-Plus CSV")
    args = parser.parse_args()
    baseline = episode_columns(pd.read_parquet(args.baseline))
    libero = pd.read_csv(args.libero_scores) if args.libero_scores else score_libero(args.raw_dir)
    if baseline.dataset_name.nunique() != 6 or set(libero.dataset_name) != {"libero_plus"}:
        raise ValueError("Expected the six original datasets and LIBERO-Plus")
    scores = pd.concat([baseline, episode_columns(libero)]).sort_values(["dataset_name", "episode_index"])
    output = Path("outputs/overview/episodes_1_7.csv.gz")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        candidate = Path(tmp) / output.name
        scores.to_csv(candidate, index=False, compression={"method": "gzip", "mtime": 0})
        rows, _ = load_overview(Path("outputs"), candidate)
        candidate.replace(output)
    print(f"{len(rows):,} episodes, {rows.ep_len.sum():,} frames including cable routing")


if __name__ == "__main__":
    main()
