"""Join the published episode scores without modifying the six-dataset experiments."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from dashboard.cable_panel import load_cable_report

TIERS = ("Gold", "Silver", "Reject")
COLUMNS = ["dataset_name", "episode_index", "ep_len", "quality_score", "quality_tier",
           "idle_frames", "spike_frames", "is_episode_successful"]


def episode_columns(rows: pd.DataFrame) -> pd.DataFrame:
    """Recover integer flag counts from the compact cache and Job 7 ratios."""
    rows = rows.copy()
    for flag in ("idle", "spike"):
        if f"{flag}_frames" not in rows:
            rows[f"{flag}_frames"] = (rows[f"{flag}_ratio"] * rows.ep_len).round().astype("int64")
    if "is_episode_successful" not in rows:
        rows["is_episode_successful"] = pd.NA
    rows["is_episode_successful"] = rows.is_episode_successful.astype("boolean")
    return rows[COLUMNS]


def validate_scores(rows: pd.DataFrame) -> None:
    expected = np.select([rows.quality_score >= 80, rows.quality_score >= 60], TIERS[:2], default=TIERS[2])
    if (rows.empty or rows.duplicated(["dataset_name", "episode_index"]).any()
            or rows[COLUMNS[:-1]].isna().any().any() or not rows.ep_len.gt(0).all()
            or not rows.quality_score.between(0, 100).all() or not rows.quality_tier.eq(expected).all()
            or not rows.idle_frames.between(0, rows.ep_len).all()
            or not rows.spike_frames.between(0, rows.ep_len).all()):
        raise ValueError("Invalid or duplicate overview scores")


def load_overview(outputs: Path, snapshot: Path | None = None) -> tuple[pd.DataFrame, dict[str, int]]:
    scores = pd.read_csv(snapshot or outputs / "overview/episodes_1_7.csv.gz",
                         dtype={"is_episode_successful": "boolean"})
    cable, report = load_cable_report(outputs / "cable_screening")
    cable = episode_columns(cable.assign(dataset_name=report["dataset_name"]))
    rows = pd.concat([scores, cable], ignore_index=True)
    validate_scores(rows)

    # Raw counts precede deduplication. Never infer them from scored episode lengths.
    baseline = json.loads((outputs / "cleaning_funnel.json").read_text(encoding="utf-8"))
    libero = json.loads((outputs / "stage5_extensions/vla_libero_plus_report.json").read_text(encoding="utf-8"))
    funnels = [*baseline["datasets"], libero["etl_funnel"]]
    raw = {f["dataset_name"]: f["raw_frames"] for f in funnels}
    raw[report["dataset_name"]] = report["raw_frames"]
    totals = rows.groupby("dataset_name")[["ep_len", "idle_frames", "spike_frames"]].sum()
    if len(raw) != 8 or set(totals.index) != set(raw):
        raise ValueError("Overview requires eight distinct datasets")
    for f in funnels:
        if totals.loc[f["dataset_name"]].tolist() != [f["silver_frames"], f["idle_frames"], f["spike_frames"]]:
            raise ValueError(f"Frame totals disagree for {f['dataset_name']}")
    for flag in ("idle", "spike"):
        rows[f"{flag}_ratio"] = rows[f"{flag}_frames"] / rows.ep_len
    return rows, raw


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    groups = rows.groupby("dataset_name")
    summary = groups.agg(
        total_episodes=("episode_index", "size"), total_frames=("ep_len", "sum"),
        mean_quality_score=("quality_score", "mean"), mean_idle_ratio=("idle_ratio", "mean"),
        mean_spike_ratio=("spike_ratio", "mean"),
    )
    counts = groups.quality_tier.value_counts().unstack(fill_value=0)
    for tier in TIERS:
        summary[f"{tier.lower()}_episode_pct"] = counts.get(tier, 0) * 100 / summary.total_episodes
    return summary.reset_index()
