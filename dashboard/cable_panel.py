"""Interactive screening of the isolated Berkeley Cable Routing episode scores."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.i18n import Translator


def load_cable_report(directory: Path) -> tuple[pd.DataFrame, dict]:
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    df = pd.read_csv(directory / "episodes.csv")
    if (
        df.empty
        or df.episode_index.isna().any()
        or not df.episode_index.is_unique
        or not df.quality_score.between(0, 100).all()
        or len(df) != summary["scored_episodes"]
        or df.ep_len.sum() != summary["scored_frames"]
        or df.quality_tier.value_counts().to_dict() != summary["tier_counts"]
    ):
        raise ValueError("Cable screening report and episode scores do not match")
    df["short_episode"] = df.ep_len < summary["min_episode_frames"]
    return df.sort_values(["quality_score", "episode_index"]), summary


def screen_episodes(
    df: pd.DataFrame, threshold: float, exclude_short: bool
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Route whole episodes to one list only. Preserve their original Spark tiers."""
    keep = df.quality_score >= threshold
    if exclude_short:
        keep &= ~df.short_episode
    return df.loc[keep], df.loc[~keep]


def _comparison(df: pd.DataFrame, kept: pd.DataFrame, minimum: int, t: Translator) -> pd.DataFrame:
    def values(rows: pd.DataFrame) -> list[str]:
        return [
            f"{len(rows):,}",
            f"{rows.ep_len.sum():,}",
            f"{rows.quality_score.mean():.2f}" if len(rows) else "—",
            f"{rows.short_episode.sum():,}",
            f"{rows.idle_ratio.mean():.2%}" if len(rows) else "—",
            f"{rows.spike_ratio.mean():.2%}" if len(rows) else "—",
        ]

    return pd.DataFrame({
        t("指标", "Metric"): [
            t("轨迹数", "Episodes"), t("帧数", "Frames"), t("平均质量分", "Mean score"),
            t(f"短轨迹（少于 {minimum} 帧）", f"Short episodes (< {minimum} frames)"),
            t("平均空闲帧占比", "Mean idle share"), t("平均尖峰帧占比", "Mean spike share"),
        ],
        t("筛选前", "Before"): values(df),
        t("筛选后", "After"): values(kept),
    })


def _distribution(kept: pd.DataFrame, review: pd.DataFrame, threshold: float, t: Translator) -> go.Figure:
    fig = go.Figure()
    bins = np.arange(0, 101, 5)
    for rows, label, color in (
        (review, t("待复核", "Review"), "#D97706"),
        (kept, t("保留", "Kept"), "#0D9488"),
    ):
        counts, _ = np.histogram(rows.quality_score, bins=bins)
        fig.add_bar(
            x=bins[:-1] + 2.5, y=counts, name=label, marker_color=color, width=4.5,
            customdata=[f"[{i}, {i+5}{']' if i == 95 else ')'}" for i in bins[:-1]],
            hovertemplate="%{customdata}<br>" + label + " %{y}<extra></extra>",
        )
    fig.add_vline(x=threshold, line_dash="dash", line_color="#64748B", line_width=2)
    fig.update_layout(
        barmode="stack", height=290, margin=dict(l=8, r=8, t=5, b=5),
        legend=dict(orientation="h", y=1.02, x=0),
        xaxis=dict(title=t("原始质量分", "Original quality score"), range=[0, 100], dtick=10),
        yaxis=dict(title=t("轨迹数", "Episodes"), rangemode="tozero"),
    )
    return fig


@st.fragment
def render_cable_screening(repo_root: Path, t: Translator) -> None:
    st.subheader(t("第 8 套数据 · 线缆布线轨迹筛选", "Dataset 8 · Cable routing screening"))
    try:
        df, report = load_cable_report(repo_root / "outputs" / "cable_screening")
    except (OSError, ValueError, KeyError, AttributeError):
        st.warning(t(
            "线缆筛选报告缺失或数据不一致，请重新运行 Job 7。",
            "The cable report is missing or inconsistent. Run Job 7 to rebuild it.",
        ))
        return

    minimum = report["min_episode_frames"]
    default = report["tiers"]["gold_min_score"]
    totals = report["tier_counts"]
    st.caption(
        f"Berkeley Cable Routing · {report['fps']} Hz　|　"
        + "　·　".join(f"{t.label(tier)} {totals.get(tier, 0):,}" for tier in ("Gold", "Silver", "Reject"))
        + t("　|　仅筛选本页数据，原始等级保持不变。", "　|　Filters apply only here. Original tiers stay fixed.")
    )
    score_col, short_col = st.columns([3, 2], vertical_alignment="center")
    with score_col:
        threshold = st.slider(
            t(f"最低保留分（含边界，一级起点为 {default:g} 分）", f"Minimum score, inclusive (Tier 1 starts at {default:g})"),
            0.0, 100.0, float(default), 1.0, key="cable_threshold",
        )
    with short_col:
        exclude_short = st.checkbox(
            t(f"少于 {minimum} 帧的轨迹一律送审", f"Always review episodes shorter than {minimum} frames"),
            key="cable_exclude_short",
        )

    kept, review = screen_episodes(df, threshold, exclude_short)
    for col, (label, value) in zip(st.columns(4), [
        (t("保留轨迹", "Kept episodes"), f"{len(kept):,}"),
        (t("待复核轨迹", "Review episodes"), f"{len(review):,}"),
        (t("轨迹保留率", "Episode retention"), f"{len(kept) / len(df):.2%}"),
        (t("帧保留率", "Frame retention"), f"{kept.ep_len.sum() / df.ep_len.sum():.2%}"),
    ]):
        col.metric(label, value, border=True)

    before, distribution = st.columns([1, 1.25], gap="medium")
    with before:
        st.markdown(t("#### 筛选前后对比", "#### Before and after"))
        st.dataframe(_comparison(df, kept, minimum, t), hide_index=True, width="stretch", height=288)
        st.caption(t("各项均值按轨迹等权计算。", "Each episode has equal weight in the means."))
    with distribution:
        st.markdown(t("#### 评分分布与保留门槛", "#### Scores and cutoff"))
        st.plotly_chart(_distribution(kept, review, threshold, t), width="stretch")
        st.caption(t("柱高表示筛选前的轨迹数，虚线表示当前门槛。", "Bar height shows the original count. The dashed line marks the cutoff."))

    n_short = int(review.short_episode.sum())
    st.markdown(t(
        f"待复核中有 **{n_short:,}** 条短轨迹，另有 **{len(review)-n_short:,}** 条达到最低帧数但评分不足。"
        "短轨迹的完整性分减半、时长分为零。低分不代表任务失败。",
        f"Review includes **{n_short:,}** short episodes and **{len(review)-n_short:,}** longer episodes below the cutoff. "
        "Short episodes get half the integrity score and zero duration points. Low scores do not imply task failure.",
    ))
    group = st.radio(
        t("查看轨迹清单", "Episode list"), ["review", "kept"],
        format_func=lambda key: t("待复核", "Review") if key == "review" else t("已保留", "Kept"),
        horizontal=True, key="cable_list",
    )
    rows = review if group == "review" else kept
    fields = ["episode_index", "quality_score", "quality_tier", "ep_len", "short_episode",
              "primary_issue", "idle_ratio", "spike_ratio"]
    st.dataframe(t.table(rows[fields], "quality_tier", "primary_issue"), hide_index=True, width="stretch", height=300)
    for col, (name, label, subset) in zip(st.columns(2), [
        ("review", t("下载待复核清单", "Download review list"), review),
        ("kept", t("下载保留清单", "Download kept list"), kept),
    ]):
        col.download_button(
            f"{label} · {len(subset):,} (CSV)", subset.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"cable_{name}_{threshold:g}_{'min' + str(minimum) if exclude_short else 'all'}.csv",
            mime="text/csv", disabled=subset.empty, on_click="ignore", key=f"download_cable_{name}",
        )
