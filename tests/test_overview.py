"""Reconcile the eight-dataset dashboard with the published Spark reports."""

import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.overview import TIERS, load_overview, summarize, validate_scores

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"


def test_eight_dataset_snapshot_matches_spark_reports():
    rows, raw = load_overview(OUTPUTS)
    assert len(raw) == 8
    assert sum(raw.values()) == rows.ep_len.sum() == 7_797_421
    assert len(rows) == 37_673
    assert rows.quality_tier.value_counts().to_dict() == {"Gold": 35861, "Silver": 1717, "Reject": 95}
    assert rows.loc[rows.quality_tier == "Gold", "ep_len"].sum() == 7_612_487
    assert (rows.idle_frames.sum(), rows.spike_frames.sum()) == (284990, 77735)
    baseline = json.loads((OUTPUTS / "quality_summary.json").read_text())
    libero = json.loads((OUTPUTS / "stage5_extensions/vla_libero_plus_report.json").read_text())
    assert len(baseline["datasets"]) == 6
    assert (baseline["total_frames"], baseline["total_episodes"]) == (5_517_057, 21679)
    for report in [*baseline["datasets"], libero["quality_summary"]]:
        group = rows[rows.dataset_name == report["dataset_name"]]
        assert len(group) == report["total_episodes"]
        assert group.ep_len.sum() == report["total_frames"]
        assert group.quality_score.mean() == pytest.approx(report["mean_quality_score"], abs=0.005)
        for tier in TIERS:
            assert group.quality_tier.eq(tier).sum() == report[f"{tier.lower()}_episodes"]
    single = summarize(rows[rows.dataset_name == "libero_plus"]).iloc[0]
    assert single.reject_episode_pct == 0
    assert single.gold_episode_pct == pytest.approx(100 * 14337 / 14347)


def test_reject_duplicate_or_wrong_tier():
    rows, _ = load_overview(OUTPUTS)
    sample = rows.iloc[:3].copy()
    sample["quality_score"] = [80, 60, 59.99]
    sample["quality_tier"] = list(TIERS)
    validate_scores(sample)
    with pytest.raises(ValueError):
        validate_scores(pd.concat([sample, sample]))
    with pytest.raises(ValueError):
        validate_scores(sample.assign(quality_tier="Gold"))


def test_overview_filters_leave_benchmarks_independent():
    app = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=60).run()
    assert not app.exception
    assert len(app.multiselect(key="overview_datasets").options) == 8
    assert len(app.tabs[0].dataframe[0].value) == 8
    benchmark = app.tabs[4].info[0].value
    assert all(value in benchmark for value in ["5,517,057", "21,679", "66"])
    cable = "berkeley_cable_routing"
    for selected, values in [
        ([cable], ["42,328", "1,647", "1,306", "1,662", "465"]),
        ([cable, "libero_plus"], ["2,280,364", "15,994", "15,643", "5,954", "24,888"]),
        ([], ["7,797,421", "37,673", "35,861", "284,990", "77,735"]),
    ]:
        app.multiselect(key="overview_datasets").set_value(selected).run()
        assert not app.exception
        tab = app.tabs[0]
        assert [metric.value for metric in tab.metric] == values
        table = tab.dataframe[0].value
        assert set(table["数据集"]) == set(selected or app.multiselect(key="overview_datasets").options)
        assert "一级占比 (%)" in table
        charts = [json.loads(c.proto.spec) for c in tab.get("plotly_chart")]
        assert len(charts) == 4
        assert set(charts[1]["data"][0]["labels"]) == {"一级", "二级", "三级"}
        assert set(charts[2]["data"][0]["y"]) == set(table["数据集"])
        assert app.tabs[4].info[0].value == benchmark
        assert not selected or not tab.info
