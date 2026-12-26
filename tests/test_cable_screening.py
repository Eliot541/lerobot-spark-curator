"""Cable routing report integrity, threshold boundaries and interactive comparison."""

from pathlib import Path

import pandas as pd
import pytest

from dashboard.cable_panel import load_cable_report, screen_episodes

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "outputs" / "cable_screening"


def test_cable_snapshot_matches_original_gold_selection() -> None:
    df, report = load_cable_report(REPORT)
    assert report["dataset_name"] == "berkeley_cable_routing"
    assert len(df) == 1647 and df.ep_len.sum() == 42328
    assert df.short_episode.sum() == 261
    kept, review = screen_episodes(df, report["tiers"]["gold_min_score"], False)
    assert (len(kept), kept.ep_len.sum(), len(review)) == (1306, 37081, 341)
    assert kept.quality_tier.eq("Gold").all()
    assert review.quality_tier.value_counts().to_dict() == {"Silver": 298, "Reject": 43}
    assert len(review.loc[~review.short_episode]) == 80
    assert kept.quality_score.mean() == pytest.approx(89.94537, abs=1e-5)
    assert set(kept.episode_index).isdisjoint(review.episode_index)
    assert kept.ep_len.sum() + review.ep_len.sum() == report["scored_frames"]


def test_cable_inclusive_cutoff_and_short_override() -> None:
    df = pd.DataFrame({"quality_score": [79.99, 80.0, 81.0], "short_episode": [False, False, True]})
    assert screen_episodes(df, 80, False)[0].index.tolist() == [1, 2]
    kept, review = screen_episodes(df, 80, True)
    assert kept.index.tolist() == [1]
    assert review.index.tolist() == [0, 2]


def test_cable_panel_controls_and_empty_selections() -> None:
    from streamlit.testing.v1 import AppTest

    def panel():
        from pathlib import Path
        from dashboard.cable_panel import render_cable_screening
        from dashboard.i18n import Translator

        render_cable_screening(Path.cwd(), Translator(zh=True))

    at = AppTest.from_function(panel, default_timeout=30).run()
    assert not at.exception
    assert at.metric[0].value == "1,306"
    comparison = at.dataframe[0].value
    assert comparison["筛选前"].tolist()[:4] == ["1,647", "42,328", "84.82", "261"]
    assert comparison["筛选后"].tolist()[:4] == ["1,306", "37,081", "89.95", "0"]
    assert len(at.dataframe[1].value) == 341

    at.slider(key="cable_threshold").set_value(60.0).run()
    assert at.metric[0].value == "1,604"
    at.checkbox(key="cable_exclude_short").check().run()
    assert at.metric[0].value == "1,386"
    assert len(at.dataframe[1].value) == 261
    at.radio(key="cable_list").set_value("kept").run()
    assert len(at.dataframe[1].value) == 1386
    at.slider(key="cable_threshold").set_value(100.0).run()
    assert not at.exception and at.metric[0].value == "0"
    assert at.dataframe[0].value["筛选后"].iloc[2] == "—"
    at.checkbox(key="cable_exclude_short").uncheck()
    at.slider(key="cable_threshold").set_value(0.0).run()
    assert not at.exception and at.metric[1].value == "0"
