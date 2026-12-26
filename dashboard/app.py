"""LeRobot-Spark-Curator Interactive 7-Page Streamlit + Plotly Dashboard.

Pages:
1. Data Panorama & Curation Overview
2. 3D Robot Trajectory Cleaning Comparison (Tier 1 vs Tiers 2 and 3)
3. Workspace Distribution & Spark MLlib Clustering/Classification Insights
4. Real-Time Telemetry Monitoring & Anomaly Alerting (Structured Streaming)
5. Spark System Performance Benchmark & Spark UI Gallery (4 Experiments)
6. Stage 5 Optimization Loop, Ablation Validation & Interactive Weight Tuning
7. Berkeley Cable Routing Screening
"""

from __future__ import annotations

import time
from inspect import signature
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from dashboard.cable_panel import render_cable_screening
from dashboard.data_loader import (
    DashboardPaths,
    list_available_trajectory_episodes,
    list_spark_ui_screenshots,
    load_all_benchmarks,
    load_csv_safe,
    load_episode_catalog,
    load_episode_trajectory,
    load_json_safe,
    load_stream_alerts,
    load_stream_metrics,
)
from dashboard.i18n import Translator
from dashboard.overview import TIERS, load_overview, summarize
from dashboard.stage5_panel import render_tab6_stage5

REPO_ROOT = Path(__file__).resolve().parent.parent
PATHS = DashboardPaths(repo_root=REPO_ROOT)
ENGLISH = Translator(zh=False)

TIER_COLORS = {
    "Gold": "#16a34a",
    "Silver": "#f59e0b",
    "Reject": "#dc2626",
}

ALERT_COLORS = {
    "CRITICAL": "#dc2626",
    "WARNING": "#f59e0b",
    "NORMAL": "#16a34a",
}


def _tier_colors(t: Translator) -> dict[str, str]:
    return {t.label(tier): color for tier, color in TIER_COLORS.items()}


@st.cache_data(show_spinner=False)
def _cached_static_reports() -> dict[str, Any]:
    return {
        "mllib": load_json_safe(PATHS.outputs_dir / "mllib_report.json"),
        "k_sweep": load_csv_safe(PATHS.outputs_dir / "mllib_kmeans_k_sweep.csv"),
        "cluster_profiles": load_csv_safe(PATHS.outputs_dir / "mllib_cluster_profiles.csv"),
        "cls_metrics": load_csv_safe(PATHS.outputs_dir / "mllib_classification_metrics.csv"),
        "stream_progress": load_csv_safe(PATHS.outputs_dir / "streaming_progress.csv"),
        "benchmarks": load_all_benchmarks(PATHS),
    }


@st.cache_data(show_spinner=False)
def _cached_overview() -> tuple[pd.DataFrame, dict[str, int]]:
    return load_overview(PATHS.outputs_dir)


@st.cache_data(show_spinner=False)
def _cached_episode_catalog() -> pd.DataFrame:
    return load_episode_catalog(PATHS)


@st.cache_data(show_spinner=False)
def _cached_trajectory(dataset_name: str, episode_index: int) -> pd.DataFrame:
    return load_episode_trajectory(PATHS, dataset_name, episode_index)


def build_3d_trajectory_figure(
    traj_df: pd.DataFrame,
    title: str,
    color_metric: str = "jerk",
    *,
    t: Translator = ENGLISH,
) -> go.Figure:
    """Create an interactive 3D end-effector trajectory plot with spike & idle overlays."""
    fig = go.Figure()
    if traj_df.empty:
        fig.update_layout(title=title + t("（暂无可用帧）", " (No frames available)"), height=440)
        return fig

    color_vals = traj_df[color_metric].astype(float) if color_metric in traj_df.columns else traj_df["frame_index"]
    cmax = float(np.nanpercentile(color_vals, 98)) if len(color_vals) > 5 else float(color_vals.max() or 1.0)
    cmax = max(cmax, 1e-6)

    fig.add_trace(
        go.Scatter3d(
            x=traj_df["ee_x"],
            y=traj_df["ee_y"],
            z=traj_df["ee_z"],
            mode="lines+markers",
            name=t("末端执行器轨迹", "EE Trajectory"),
            line={"color": color_vals, "colorscale": "Turbo", "cmin": 0.0, "cmax": cmax, "width": 5},
            marker={
                "size": 3,
                "color": color_vals,
                "colorscale": "Turbo",
                "cmin": 0.0,
                "cmax": cmax,
                "colorbar": {"title": t.label(color_metric), "len": 0.65, "thickness": 12},
            },
            customdata=np.stack(
                [traj_df["frame_index"], traj_df["speed"], traj_df["jerk"], traj_df["is_idle"], traj_df["is_spike"]],
                axis=-1,
            ),
            hovertemplate=t(
                "帧号 %{customdata[0]}<br>"
                "XYZ　(%{x:.3f}, %{y:.3f}, %{z:.3f})<br>"
                "速度 %{customdata[1]:.3f} | 加加速度 %{customdata[2]:.2f}<br>"
                "空闲 %{customdata[3]} | 尖峰 %{customdata[4]}<extra></extra>",
                "Frame %{customdata[0]}<br>"
                "XYZ: (%{x:.3f}, %{y:.3f}, %{z:.3f})<br>"
                "Speed: %{customdata[1]:.3f} | Jerk: %{customdata[2]:.2f}<br>"
                "Idle: %{customdata[3]} | Spike: %{customdata[4]}<extra></extra>",
            ),
        )
    )

    # Start & End markers
    fig.add_trace(
        go.Scatter3d(
            x=[traj_df["ee_x"].iloc[0]],
            y=[traj_df["ee_y"].iloc[0]],
            z=[traj_df["ee_z"].iloc[0]],
            mode="markers",
            name=t("起点", "Start"),
            marker={"size": 7, "color": "#16a34a", "symbol": "circle"},
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[traj_df["ee_x"].iloc[-1]],
            y=[traj_df["ee_y"].iloc[-1]],
            z=[traj_df["ee_z"].iloc[-1]],
            mode="markers",
            name=t("终点", "End"),
            marker={"size": 7, "color": "#2563eb", "symbol": "square"},
        )
    )

    # Highlight Jerk Spike frames
    spikes = traj_df[traj_df["is_spike"] == 1]
    if not spikes.empty:
        fig.add_trace(
            go.Scatter3d(
                x=spikes["ee_x"],
                y=spikes["ee_y"],
                z=spikes["ee_z"],
                mode="markers",
                name=t("加加速度尖峰", "Jerk Spikes") + f" ({len(spikes)})",
                marker={"size": 6, "color": "#dc2626", "symbol": "diamond", "line": {"color": "white", "width": 1}},
            )
        )

    # Highlight Idle / Stall frames
    idle = traj_df[traj_df["is_idle"] == 1]
    if not idle.empty:
        # Subsample dense idle overlays if episode has hundreds of idle frames
        idle_plot = idle.iloc[:: max(1, len(idle) // 120)]
        fig.add_trace(
            go.Scatter3d(
                x=idle_plot["ee_x"],
                y=idle_plot["ee_y"],
                z=idle_plot["ee_z"],
                mode="markers",
                name=t("空闲帧", "Idle Frames") + f" ({len(idle)})",
                marker={"size": 4, "color": "#f59e0b", "opacity": 0.65},
            )
        )

    fig.update_layout(
        title=title,
        height=460,
        margin={"l": 0, "r": 0, "t": 42, "b": 0},
        legend={"orientation": "h", "yanchor": "bottom", "y": 0.01, "xanchor": "left", "x": 0.01},
        scene={
            "xaxis_title": t("末端 X", "ee_x"),
            "yaxis_title": t("末端 Y", "ee_y"),
            "zaxis_title": t("末端 Z", "ee_z"),
            "aspectmode": "data",
        },
    )
    return fig


def build_waveform_figure(traj_df: pd.DataFrame, title: str, *, t: Translator = ENGLISH) -> go.Figure:
    """Create synchronized Speed & Jerk time-series plots with spike & idle markers."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=(
            t("动作速度 (||da|| / dt)", "Action Speed (||da|| / dt)"),
            t("加加速度 (|da/dt^2|)", "Kinematic Jerk (|da/dt^2|)"),
        ),
    )
    if traj_df.empty:
        fig.update_layout(title=title, height=340)
        return fig

    x_axis = traj_df["frame_index"]
    fig.add_trace(
        go.Scatter(
            x=x_axis, y=traj_df["speed"], mode="lines", name=t.label("speed"), line={"color": "#2563eb", "width": 2}
        ),
        row=1,
        col=1,
    )
    idle = traj_df[traj_df["is_idle"] == 1]
    if not idle.empty:
        fig.add_trace(
            go.Scatter(
                x=idle["frame_index"],
                y=idle["speed"],
                mode="markers",
                name=t("空闲", "Idle"),
                marker={"color": "#f59e0b", "size": 5, "opacity": 0.8},
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=x_axis, y=traj_df["jerk"], mode="lines", name=t.label("jerk"), line={"color": "#7c3aed", "width": 1.8}
        ),
        row=2,
        col=1,
    )
    spikes = traj_df[traj_df["is_spike"] == 1]
    if not spikes.empty:
        fig.add_trace(
            go.Scatter(
                x=spikes["frame_index"],
                y=spikes["jerk"],
                mode="markers",
                name=t("加加速度尖峰", "Jerk Spike"),
                marker={"color": "#dc2626", "size": 7, "symbol": "diamond"},
            ),
            row=2,
            col=1,
        )

    fig.update_xaxes(title_text=t("帧号", "Frame Index"), row=2, col=1)
    fig.update_layout(
        title=title,
        height=350,
        margin={"l": 10, "r": 10, "t": 42, "b": 10},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
    )
    return fig


def render_tab1_overview(
    episodes: pd.DataFrame, raw_frames: dict[str, int], selected_datasets: list[str], t: Translator
) -> None:
    if episodes.empty:
        st.error(t("概览数据缺失或不一致，请重新生成八套数据的评分汇总。",
                   "Overview scores are missing or inconsistent. Rebuild the eight-dataset overview."))
        return
    catalog_df = episodes[episodes.dataset_name.isin(selected_datasets)] if selected_datasets else episodes
    summary = summarize(catalog_df)
    total_frames = sum(raw_frames[name] for name in summary.dataset_name)
    total_eps = len(catalog_df)
    counts = catalog_df.quality_tier.value_counts().reindex(TIERS, fill_value=0)
    curated_gold_frames = catalog_df.loc[catalog_df.quality_tier == "Gold", "ep_len"].sum()
    idle_frames = catalog_df.idle_frames.sum()
    spike_frames = catalog_df.spike_frames.sum()

    st.subheader(t(f"数据概览与质量分析 · {len(summary)} 套数据集",
                   f"Overview and quality analysis · {len(summary)} datasets"))
    st.caption(t(
        "一级最好（≥ 80 分）　·　二级（60 分至不足 80 分）　·　三级（< 60 分）。侧栏筛选仅影响本页，清空选择可查看全部数据。",
        "Tier 1 is best (≥ 80) · Tier 2 (60 to < 80) · Tier 3 (< 60). The sidebar filter applies only here. Clear it to show all datasets.",
    ))
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(t("原始总帧数", "Raw frames"), f"{total_frames:,}")
    c2.metric(t("轨迹总数", "Total episodes"), f"{total_eps:,}")
    c3.metric(t("一级轨迹数", "Tier 1 episodes"), f"{counts['Gold']:,}",
              f"{counts['Gold'] / total_eps:.2%}", delta_color="off")
    c4.metric(t("空闲帧数", "Idle frames"), f"{idle_frames:,}",
              f"{idle_frames / catalog_df.ep_len.sum():.2%}", delta_color="off")
    c5.metric(t("加加速度尖峰帧数", "Jerk spikes"), f"{spike_frames:,}",
              f"{spike_frames / catalog_df.ep_len.sum():.2%}", delta_color="off")

    col_left, col_right = st.columns([1.15, 1.0])

    with col_left:
        # Curation funnel across frames
        funnel_df = pd.DataFrame(
            {
                "Stage": [
                    t("三级 · 原始帧", "Tier 3 · Raw frames"),
                    t("二级 · 清洗后帧", "Tier 2 · Cleaned frames"),
                    t("一级 · 精选帧", "Tier 1 · Curated frames"),
                ],
                "Frames": [
                    total_frames,
                    catalog_df.ep_len.sum(),
                    curated_gold_frames,
                ],
            }
        )
        fig_funnel = px.funnel(
            funnel_df,
            labels=t.labels,
            x="Frames",
            y="Stage",
            title=t("帧级数据清洗漏斗", "Frame-Level Data Curation Funnel"),
            color_discrete_sequence=["#2563eb"],
        )
        fig_funnel.update_layout(height=360, margin={"l": 10, "r": 10, "t": 40, "b": 10})
        st.plotly_chart(fig_funnel, width="stretch")

    with col_right:
        tier_df = pd.DataFrame({"Tier": TIERS, "Episodes": counts.to_numpy()})
        fig_pie = px.pie(
            t.categories(tier_df, "Tier"),
            labels=t.labels,
            names="Tier",
            values="Episodes",
            hole=0.45,
            color="Tier",
            color_discrete_map=_tier_colors(t),
            title=t(
                f"轨迹质量等级分布（共 {total_eps:,} 条）",
                f"Episode Quality Tier Distribution ({total_eps:,} Episodes)",
            ),
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        fig_pie.update_layout(height=360, margin={"l": 10, "r": 10, "t": 40, "b": 10})
        st.plotly_chart(fig_pie, width="stretch")

    st.caption(t(
        "漏斗按处理阶段统计帧数，一级精选帧来自评分达到 80 分的轨迹。质量分布按轨迹计数，每条轨迹只计入一个等级。",
        "The funnel counts frames at each step. Curated frames come from episodes scoring at least 80. Each episode belongs to exactly one quality tier.",
    ))
    col_a, col_b = st.columns(2)
    with col_a:
        melted = summary.melt(
            id_vars=["dataset_name"],
            value_vars=["gold_episode_pct", "silver_episode_pct", "reject_episode_pct"],
            var_name="Tier",
            value_name="Percentage",
        )
        melted["Tier"] = melted["Tier"].map(
            {"gold_episode_pct": "Gold", "silver_episode_pct": "Silver", "reject_episode_pct": "Reject"}
        )
        fig_stack = px.bar(
            t.categories(melted, "Tier"),
            labels=t.labels,
            y="dataset_name",
            x="Percentage",
            orientation="h",
            color="Tier",
            color_discrete_map=_tier_colors(t),
            barmode="stack",
            title=t("各数据集的质量等级占比 (%)", "Quality Tier Share by Dataset (%)"),
        )
        fig_stack.update_layout(height=380, yaxis_title="", xaxis_title=t("占比 (%)", "Share (%)"))
        st.plotly_chart(fig_stack, width="stretch")

    with col_b:
        fig_hist = px.histogram(
            t.categories(catalog_df, "quality_tier"),
            labels=t.labels,
            x="quality_score",
            color="quality_tier",
            nbins=40,
            color_discrete_map=_tier_colors(t),
            title=t("轨迹质量评分分布（0–100）", "Episode Quality Score Distribution (0–100)"),
        )
        fig_hist.update_xaxes(range=[0, 100])
        fig_hist.update_traces(
            hovertemplate=(
                "%{fullData.name}<br>"
                + t.label("quality_score")
                + " %{x}<br>"
                + t.label("Episodes")
                + " %{y}<extra></extra>"
            )
        )
        fig_hist.add_vline(
            x=80, line_dash="dash", line_color="#16a34a", annotation_text=t("一级 ≥ 80", "Tier 1 ≥ 80")
        )
        fig_hist.add_vline(
            x=60, line_dash="dash", line_color="#dc2626", annotation_text=t("二级 ≥ 60", "Tier 2 ≥ 60")
        )
        fig_hist.update_layout(
            height=380, xaxis_title=t("质量评分", "Quality Score"), yaxis_title=t.label("Episodes")
        )
        st.plotly_chart(fig_hist, width="stretch")

    st.markdown(t("#### 各数据集的质量与运动学指标", "#### Dataset quality and kinematics"))
    table = summary.copy()
    for flag in ("idle", "spike"):
        col = f"mean_{flag}_ratio"
        table[col] = table[col].map("{:.2%}".format)
    st.dataframe(t.table(table.round(2)), width="stretch", hide_index=True)

    # Highlight DROID real-world success validation
    if not catalog_df.empty:
        droid = catalog_df[
            (catalog_df["dataset_name"] == "droid_1_0_1") & (catalog_df["is_episode_successful"].notna())
        ]
        if not droid.empty:
            grp = droid.groupby("is_episode_successful").agg(
                episodes=("episode_index", "count"),
                mean_score=("quality_score", "mean"),
                mean_idle=("idle_ratio", "mean"),
                mean_len=("ep_len", "mean"),
            )
            if True in grp.index and False in grp.index:
                failed, success = grp.loc[False], grp.loc[True]
                multiple = failed.mean_idle / max(success.mean_idle, 1e-6)
                st.info(
                    t(
                        f"**DROID 无监督运动学验证（{int(grp.episodes.sum()):,} 条有标签轨迹）**　"
                        f"失败轨迹共 {int(failed.episodes):,} 条，平均空闲帧占比为 **{failed.mean_idle:.2%}**，"
                        f"是成功轨迹（**{success.mean_idle:.2%}**）的 **{multiple:.1f} 倍**。"
                        f"评分未使用成败标签，失败与成功轨迹的平均得分分别为 **{failed.mean_score:.2f}** 和 **{success.mean_score:.2f}**。",
                        f"**Unsupervised Kinematic Validation on DROID ({int(grp.episodes.sum()):,} labeled episodes)** — "
                        f"Failed trajectories ({int(failed.episodes):,}) have a mean idle ratio of **{failed.mean_idle:.2%}**, "
                        f"**{multiple:.1f}×** the rate for successful ones (**{success.mean_idle:.2%}**). "
                        f"Without using success labels, they score **{failed.mean_score:.2f}** vs **{success.mean_score:.2f}**.",
                    )
                )


def render_tab2_3d_comparison(catalog_df: pd.DataFrame, t: Translator) -> None:
    st.subheader(
        t(
            "末端执行器三维轨迹对比",
            "Interactive 3D End-Effector Trajectory Cleaning Comparison (Tier 1 vs Tiers 2 and 3)",
        )
    )
    if catalog_df.empty:
        st.warning(
            t(
                "未找到轨迹目录。请运行 `python -m dashboard.prepare_cache` 或挂载 `data/gold/mllib_clusters`。",
                "Episode catalog not found. Run `python -m dashboard.prepare_cache` or mount `data/gold/mllib_clusters`.",
            )
        )
        return

    all_datasets = sorted(catalog_df["dataset_name"].unique().tolist())
    # Default to a 3D dataset with clear Tier 1 vs Tiers 2 and 3 contrast
    default_ds = "droid_1_0_1" if "droid_1_0_1" in all_datasets else all_datasets[0]

    ctrl1, ctrl2 = st.columns([2, 1])
    with ctrl1:
        ds_name = st.selectbox(
            t("选择机器人数据集", "Select Robot Dataset"),
            all_datasets,
            index=all_datasets.index(default_ds),
            key="trajectory_dataset",
        )
    with ctrl2:
        color_metric = st.selectbox(
            t("三维轨迹着色指标", "3D Color Mapping"),
            ["jerk", "speed", "timestamp"],
            format_func=t.label,
            key="trajectory_color",
        )

    ds_cat = catalog_df[catalog_df["dataset_name"] == ds_name].copy()
    avail_eps = list_available_trajectory_episodes(PATHS, ds_name)
    if avail_eps is not None:
        ds_cat = ds_cat[ds_cat["episode_index"].isin(avail_eps)]
        st.caption(
            t(
                f"当前展示 `{ds_name}` 的 **{len(ds_cat)}** 条高分和低分真实轨迹样本。连接服务器上的完整 `data/silver/` 即可浏览全部轨迹。",
                f"Showing **{len(ds_cat)}** real curated high/low-score showcase episodes for `{ds_name}` "
                "(connect to full `data/silver/` on VM to browse all episodes).",
            )
        )

    if ds_cat.empty:
        st.warning(t(f"`{ds_name}` 暂无可用轨迹帧。", f"No trajectory frames available for `{ds_name}`."))
        return

    st.caption(t(
        "左右列表分别列出得分最高和最低的 25 条可用轨迹，实际等级以评分为准。三维图使用末端坐标，速度与加加速度由动作向量差分估算。",
        "Lists show up to 25 highest and lowest scores. Check the actual tier. Positions are end-effector coordinates, while speed and jerk use action differences.",
    ))
    sorted_high = ds_cat.sort_values(["quality_score", "episode_index"], ascending=[False, True])
    sorted_low = ds_cat.sort_values(["quality_score", "episode_index"], ascending=[True, True])

    def _fmt_ep(row: pd.Series) -> str:
        tier = t.label(row["quality_tier"])
        issue = t.label(row["primary_issue"])
        return (
            f"#{int(row['episode_index'])} | {tier} ({row['quality_score']:.1f}) | "
            f"{int(row['ep_len'])} {t('帧', 'frames')} | {t('空闲', 'Idle')} {row['idle_ratio']:.1%} | "
            f"{t('尖峰', 'Spikes')} {row['spike_ratio']:.2%} | {issue}"
        )

    def _comparison_column(options: pd.DataFrame, high: bool) -> None:
        labels = {int(row["episode_index"]): _fmt_ep(row) for _, row in options.head(25).iterrows()}
        if high:
            st.markdown(t("### 高分轨迹", "### Highest scores"))
            prompt = t("选择高分轨迹", "Select high-score episode")
        else:
            st.markdown(
                t("### 低分轨迹", "### Lowest scores")
            )
            prompt = t("选择低分轨迹", "Select Low-Score Episode")
        ep = st.selectbox(
            prompt,
            options=list(labels),
            format_func=labels.get,
            key="gold_ep_select" if high else "low_ep_select",
        )
        meta = ds_cat[ds_cat["episode_index"] == ep].iloc[0]
        tier = t.label(meta["quality_tier"])
        detail = tier if high else f"{tier} ({t.label(meta['primary_issue'])})"
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(t.label("Score"), f"{meta['quality_score']:.1f}", detail)
        m2.metric(t.label("Frames"), f"{int(meta['ep_len'])}")
        m3.metric(t("空闲帧占比", "Idle Ratio"), f"{meta['idle_ratio']:.1%}")
        m4.metric(t("加加速度 P95", "P95 Jerk"), f"{meta['p95_jerk']:.1f}")

        traj = _cached_trajectory(ds_name, int(ep))
        name = t(f"{tier}轨迹 #{ep}", f"{tier} Ep #{ep}")
        wave_title = t("速度与加加速度波形", "Speed & Jerk Waveforms")
        st.plotly_chart(
            build_3d_trajectory_figure(traj, f"{name} ({ds_name})", color_metric=color_metric, t=t),
            width="stretch",
        )
        st.plotly_chart(
            build_waveform_figure(traj, f"{name} — {wave_title}", t=t),
            width="stretch",
        )

    col_l, col_r = st.columns(2)
    with col_l:
        _comparison_column(sorted_high, high=True)
    with col_r:
        _comparison_column(sorted_low, high=False)


def render_tab3_mllib(reports: dict[str, Any], catalog_df: pd.DataFrame, t: Translator) -> None:
    st.subheader(
        t(
            "工作空间分布与 Spark MLlib 聚类和分类分析",
            "Workspace Distribution & Spark MLlib Clustering / Classification Insights",
        )
    )
    k_sweep = reports["k_sweep"]
    profiles = reports["cluster_profiles"]
    cls_metrics = reports["cls_metrics"]
    mllib_json = reports["mllib"]
    best_k = mllib_json.get("kmeans_best_k", 5)

    col1, col2 = st.columns([1.0, 1.3])
    with col1:
        if not k_sweep.empty:
            fig_k = make_subplots(specs=[[{"secondary_y": True}]])
            fig_k.add_trace(
                go.Scatter(
                    x=k_sweep["k"],
                    y=k_sweep["silhouette_score"],
                    mode="lines+markers+text",
                    text=[f"{v:.4f}" for v in k_sweep["silhouette_score"]],
                    textposition="top center",
                    name=t("轮廓系数", "Silhouette Score"),
                    line={"color": "#2563eb", "width": 3},
                    marker={"size": 9},
                ),
                secondary_y=False,
            )
            fig_k.add_trace(
                go.Bar(
                    x=k_sweep["k"],
                    y=k_sweep["training_cost_wssse"],
                    name=t("簇内误差平方和", "WSSSE Cost"),
                    opacity=0.25,
                    marker_color="#64748b",
                ),
                secondary_y=True,
            )
            fig_k.update_layout(
                title=t(f"K-Means 模型选择（最优 K = {best_k}）", f"K-Means Model Selection (Optimal K = {best_k})"),
                height=380,
                xaxis={"dtick": 1, "title": t("聚类数 (K)", "Number of Clusters (K)")},
            )
            fig_k.update_yaxes(title_text=t("轮廓系数", "Silhouette Score"), secondary_y=False)
            fig_k.update_yaxes(title_text="WSSSE", secondary_y=True)
            st.plotly_chart(fig_k, width="stretch")

    with col2:
        if not catalog_df.empty and "pca_x" in catalog_df.columns:
            color_by = st.radio(
                t("PCA 散点图着色依据", "PCA Scatter Color By"),
                ["cluster_label", "quality_tier", "dataset_name"],
                horizontal=True,
                key="pca_color_by",
                format_func=t.label,
            )
            sample_n = min(len(catalog_df), 4500)
            plot_df = catalog_df.sample(n=sample_n, random_state=42) if len(catalog_df) > sample_n else catalog_df
            fig_pca = px.scatter(
                t.categories(plot_df, "quality_tier", "cluster_label"),
                labels=t.labels,
                x="pca_x",
                y="pca_y",
                color=color_by,
                color_discrete_map=_tier_colors(t) if color_by == "quality_tier" else None,
                hover_data=["dataset_name", "episode_index", "quality_score", "idle_ratio", "spike_ratio"],
                opacity=0.65,
                title=t(
                    f"Spark MLlib PCA 二维投影（抽样 {sample_n:,} 条，共 {len(catalog_df):,} 条）",
                    f"Spark MLlib PCA 2D Projection ({sample_n:,} sampled / {len(catalog_df):,} episodes)",
                ),
            )
            fig_pca.update_traces(marker={"size": 5})
            fig_pca.update_layout(height=360, margin={"l": 10, "r": 10, "t": 42, "b": 10})
            st.plotly_chart(fig_pca, width="stretch")

    if not profiles.empty:
        st.markdown(
            t(
                f"#### K-Means 各簇运动特征（最优 K = {best_k}）",
                f"#### K-Means Cluster Physical Profiles (Optimal K={best_k})",
            )
        )
        st.dataframe(t.table(profiles, "semantic_label"), width="stretch", hide_index=True)

    if not catalog_df.empty:
        st.markdown(t("#### 各数据集的运动学特征分布", "#### Kinematic Feature Distributions Across Datasets"))
        feat_choice = st.selectbox(
            t("选择运动学指标", "Inspect Kinematic Distribution"),
            ["idle_ratio", "spike_ratio", "quality_score", "ep_len", "path_length"],
            format_func=t.label,
            key="kinematic_feature",
        )
        fig_box = px.box(
            catalog_df,
            labels=t.labels,
            x="dataset_name",
            y=feat_choice,
            color="dataset_name",
            points=False,
            title=t(
                f"各数据集的{t.label(feat_choice)}分布", f"Distribution of {t.label(feat_choice)} by Robot Dataset"
            ),
        )
        fig_box.update_layout(height=340, showlegend=False, xaxis_title="")
        st.plotly_chart(fig_box, width="stretch")

    # Supervised Classification comparison + Confusion Matrices + Feature Importances
    st.markdown(
        t("#### 监督分类 · 逻辑回归与随机森林", "#### Supervised Classification: Logistic Regression vs Random Forest")
    )
    st.caption(t("二、三级轨迹识别拟合评分规则，DROID 成败预测使用原始标签。此处展示原实验，标准化和类别权重使用了全样本统计。", "Tier 2 and 3 classifiers fit the scoring rule. DROID uses task outcomes. Original runs used full-sample scaling and class counts."))
    if not cls_metrics.empty:
        task_names = cls_metrics["task"].unique().tolist()
        selected_task = st.selectbox(
            t("选择分类任务", "Select Classification Task"), task_names, format_func=t.label, key="classification_task"
        )
        task_df = cls_metrics[cls_metrics["task"] == selected_task]

        c_left, c_mid, c_right = st.columns([1.2, 1.0, 1.1])
        with c_left:
            m_melt = task_df.melt(
                id_vars=["model"],
                value_vars=["accuracy", "macro_f1", "auc_roc"],
                var_name="Metric",
                value_name="Score",
            )
            fig_cls = px.bar(
                t.categories(m_melt, "Metric", "model"),
                labels=t.labels,
                x="Metric",
                y="Score",
                color="model",
                barmode="group",
                text_auto=".4f",
                title=t(f"模型对比（{t.label(selected_task)}）", f"Model Comparison ({t.label(selected_task)})"),
            )
            fig_cls.update_yaxes(range=[0.0, 1.08])
            fig_cls.update_layout(height=340)
            st.plotly_chart(fig_cls, width="stretch")

        with c_mid:
            rf_row = (
                task_df[task_df["model"] == "RandomForest"].iloc[0]
                if (task_df["model"] == "RandomForest").any()
                else task_df.iloc[0]
            )
            cm = np.array([[int(rf_row["tn"]), int(rf_row["fp"])], [int(rf_row["fn"]), int(rf_row["tp"])]])
            fig_cm = px.imshow(
                cm,
                labels={"x": t("预测类别", "Predicted"), "y": t("实际类别", "Actual"), "color": t.label("Episodes")},
                text_auto=True,
                x=[t("预测 0", "Pred 0"), t("预测 1", "Pred 1")],
                y=[t("实际 0", "True 0"), t("实际 1", "True 1")],
                color_continuous_scale="Blues",
                title=t(f"混淆矩阵（{t.label(rf_row['model'])}）", f"Confusion Matrix ({t.label(rf_row['model'])})"),
            )
            fig_cm.update_layout(height=340, coloraxis_showscale=False)
            st.plotly_chart(fig_cm, width="stretch")

        with c_right:
            cls_records = mllib_json.get("classification_results", [])
            rf_imp = next(
                (
                    r.get("feature_importances", {})
                    for r in cls_records
                    if r.get("task") == selected_task and r.get("model") == "RandomForest"
                ),
                {},
            )
            if rf_imp:
                imp_df = pd.DataFrame([{"Feature": k, "Importance": v} for k, v in rf_imp.items()]).sort_values(
                    "Importance", ascending=True
                )
                fig_imp = px.bar(
                    t.categories(imp_df, "Feature"),
                    labels=t.labels,
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    text_auto=".3f",
                    title=t("随机森林特征重要性", "RandomForest Feature Importances"),
                    color_discrete_sequence=["#0ea5e9"],
                )
                fig_imp.update_layout(height=340, yaxis_title="")
                st.plotly_chart(fig_imp, width="stretch")


def render_tab4_streaming(reports: dict[str, Any], t: Translator) -> None:
    st.caption(t("此页读取轨迹回放结果。未运行生产端和流作业时，图表显示上次回放的记录。", "Charts show the latest replay. Without a producer and streaming job, these are historical results."))
    st.subheader(
        t(
            "实时遥测与异常告警（结构化流处理）",
            "Real-Time Telemetry Monitoring & Anomaly Alerting (Structured Streaming)",
        )
    )

    ctrl_l, ctrl_m, ctrl_r = st.columns([1, 1, 2])
    with ctrl_l:
        if st.button(t("立即刷新", "Refresh Live Stream Now"), type="primary"):
            st.rerun()
    with ctrl_m:
        auto_refresh = st.toggle(t("每 2 秒自动刷新", "Auto-Refresh (2s)"), value=False, key="auto_refresh")
    with ctrl_r:
        st.caption(
            t(
                "运行 `job4_streaming_monitor.py` 时实时读取 `data/gold/stream_alerts_live.jsonl` 和 `data/gold/stream_metrics/`。其余时间显示最近一次已验证的快照。",
                "Reads live `data/gold/stream_alerts_live.jsonl` & `data/gold/stream_metrics/` when `job4_streaming_monitor.py` runs, "
                "or displays the latest verified streaming snapshot.",
            )
        )

    alerts_df = load_stream_alerts(PATHS, max_rows=300)
    metrics_df = load_stream_metrics(PATHS)
    prog_df = reports["stream_progress"]

    total_rows_streamed = (
        int(prog_df["num_input_rows"].sum()) if not prog_df.empty and "num_input_rows" in prog_df.columns else 0
    )
    non_empty_prog = (
        prog_df[prog_df["num_input_rows"] > 0]
        if not prog_df.empty and "num_input_rows" in prog_df.columns
        else pd.DataFrame()
    )
    avg_proc_rps = float(non_empty_prog["processed_rows_per_sec"].mean()) if not non_empty_prog.empty else 0.0
    avg_batch_ms = float(non_empty_prog["batch_duration_ms"].mean()) if not non_empty_prog.empty else 0.0
    crit_cnt = (
        int((alerts_df["alert_level"] == "CRITICAL").sum())
        if not alerts_df.empty and "alert_level" in alerts_df.columns
        else 0
    )
    warn_cnt = (
        int((alerts_df["alert_level"] == "WARNING").sum())
        if not alerts_df.empty and "alert_level" in alerts_df.columns
        else 0
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(t("流处理帧数", "Streamed Frames"), f"{total_rows_streamed:,}")
    k2.metric(t("严重告警", "CRITICAL Alerts"), f"{crit_cnt}")
    k3.metric(t("警告", "WARNING Alerts"), f"{warn_cnt}")
    k4.metric(t("平均处理速率", "Avg Processed Rate"), f"{avg_proc_rps:,.0f}" + t(" 行/秒", " rows/s"))
    k5.metric(t("平均批次延迟", "Avg Batch Latency"), f"{avg_batch_ms:,.0f} ms")

    c1, c2 = st.columns(2)
    with c1:
        if not metrics_df.empty:
            fig_jerk = px.line(
                metrics_df,
                labels=t.labels,
                x="window_end",
                y="max_jerk",
                color="robot_id",
                markers=True,
                title=t(
                    "各机器人滑动窗口最大加加速度（阈值 500）", "Sliding-Window Max Jerk by Robot (Threshold = 500)"
                ),
            )
            fig_jerk.add_hline(
                y=500.0, line_dash="dash", line_color="#dc2626", annotation_text=t("告警阈值 (500)", "Jerk Alert (500)")
            )
            fig_jerk.update_layout(
                height=340, xaxis_title=t("窗口结束时间", "Window End"), yaxis_title=t("最大加加速度", "Max Jerk")
            )
            st.plotly_chart(fig_jerk, width="stretch")
        else:
            st.info(t("暂无窗口指标。", "No window metrics found yet."))

    with c2:
        if not non_empty_prog.empty:
            fig_prog = make_subplots(specs=[[{"secondary_y": True}]])
            fig_prog.add_trace(
                go.Bar(
                    x=non_empty_prog["batch_id"],
                    y=non_empty_prog["processed_rows_per_sec"],
                    name=t("处理速率 (行/s)", "Processed rows/s"),
                    marker_color="#2563eb",
                    opacity=0.75,
                ),
                secondary_y=False,
            )
            fig_prog.add_trace(
                go.Scatter(
                    x=non_empty_prog["batch_id"],
                    y=non_empty_prog["batch_duration_ms"],
                    mode="lines+markers",
                    name=t("批次耗时 (ms)", "Batch Duration (ms)"),
                    line={"color": "#dc2626", "width": 2.5},
                ),
                secondary_y=True,
            )
            fig_prog.update_layout(
                title=t("微批次吞吐量与执行延迟", "Micro-Batch Throughput & Execution Latency"),
                height=340,
                xaxis_title=t("微批次编号", "Micro-Batch ID"),
            )
            fig_prog.update_yaxes(title_text=t("处理速率 (行/s)", "Processed rows/s"), secondary_y=False)
            fig_prog.update_yaxes(title_text=t("批次延迟 (ms)", "Batch Latency (ms)"), secondary_y=True)
            st.plotly_chart(fig_prog, width="stretch")

    st.markdown(t("#### 实时异常告警记录", "#### Real-Time Anomaly Alert Feed"))
    if not alerts_df.empty:
        f1, f2 = st.columns(2)
        with f1:
            robot_opts = ["ALL"] + sorted(alerts_df["robot_id"].dropna().unique().tolist())
            robot_sel = st.selectbox(
                t("筛选机器人编号", "Filter Robot ID"),
                robot_opts,
                format_func=lambda robot: t.label("ALL") if robot == "ALL" else robot,
                key="alert_robot_filter",
            )
        with f2:
            level_opts = ["ALL", "CRITICAL", "WARNING"]
            level_sel = st.selectbox(
                t("筛选告警级别", "Filter Alert Level"), level_opts, format_func=t.label, key="alert_level_filter"
            )

        view_alerts = alerts_df.copy()
        if robot_sel != "ALL":
            view_alerts = view_alerts[view_alerts["robot_id"] == robot_sel]
        if level_sel != "ALL":
            view_alerts = view_alerts[view_alerts["alert_level"] == level_sel]

        show_cols = [
            "window_end",
            "robot_id",
            "dataset_name",
            "alert_level",
            "alert_reason",
            "max_jerk",
            "idle_ratio",
            "mean_speed",
            "frame_count",
        ]
        st.dataframe(
            t.table(view_alerts.filter(items=show_cols), "alert_level", "alert_reason"),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info(
            t(
                "暂无异常告警。运行 `telemetry_producer.py` 和 `job4_streaming_monitor.py` 可接入实时事件。",
                "No anomaly alerts recorded yet. Run `telemetry_producer.py` and `job4_streaming_monitor.py` to stream live events.",
            )
        )

    if auto_refresh:
        time.sleep(2.0)
        st.rerun()


def render_tab5_benchmarks(reports: dict[str, Any], t: Translator) -> None:
    st.subheader(
        t(
            "Spark 性能独立对照 · 原六套数据集",
            "Independent Spark benchmarks · Original six datasets",
        )
    )
    b = reports["benchmarks"]

    # Exp 1: Storage Format & Compression
    st.markdown(
        t("### 实验 1 · 存储格式与压缩（100 万帧）", "### Experiment 1 — Storage Format & Compression (1M Frames)")
    )
    storage_df = b["storage"]
    if not storage_df.empty:
        storage_df = t.categories(storage_df, "format")
        s1, s2 = st.columns(2)
        with s1:
            fig_sz = px.bar(
                storage_df,
                labels=t.labels,
                x="format",
                y="size_mib_mean",
                error_y="size_mib_sd",
                text_auto=".1f",
                color="format",
                title=t("磁盘占用（MiB，越低越好）", "Disk Footprint (MiB, lower is better)"),
            )
            fig_sz.update_layout(
                height=340, showlegend=False, xaxis_title="", yaxis_title=t("大小 (MiB)", "Size (MiB)")
            )
            st.plotly_chart(fig_sz, width="stretch")
        with s2:
            fig_qt = px.bar(
                storage_df,
                labels=t.labels,
                x="format",
                y="query_s_mean",
                error_y="query_s_sd",
                text_auto=".3f",
                color="format",
                title=t("聚合查询延迟（秒，越低越好）", "Aggregation Query Latency (s, lower is better)"),
            )
            fig_qt.update_layout(
                height=340, showlegend=False, xaxis_title="", yaxis_title=t("查询耗时 (秒)", "Query Time (s)")
            )
            st.plotly_chart(fig_qt, width="stretch")

    # Exp 2: Partitioning & Predicate Pushdown
    st.markdown(
        t(
            "### 实验 2 · Hive 分区与谓词下推（100 万帧）",
            "### Experiment 2 — Hive Partitioning vs Predicate Pushdown (1M Frames)",
        )
    )
    part_df = b["partitioning"]
    if not part_df.empty:
        part_plot = t.categories(part_df, "layout")
        part_plot["config"] = (
            part_plot["layout"]
            + " · "
            + part_plot["pushdown"].map(
                {
                    True: t("启用下推", "Pushdown on"),
                    False: t("关闭下推", "Pushdown off"),
                }
            )
        )
        p1, p2 = st.columns(2)
        with p1:
            fig_pf = px.bar(
                part_plot,
                labels=t.labels,
                x="config",
                y="scan_files_mean",
                text_auto=".0f",
                color="layout",
                title=t(
                    "扫描的 Parquet 文件数（Hive 分区裁剪后从 16 个降至 1 个）",
                    "Scanned Parquet Files (16 -> 1 via Hive Pruning)",
                ),
            )
            fig_pf.update_layout(height=330, xaxis_title="", yaxis_title=t("扫描文件数", "Files Scanned"))
            st.plotly_chart(fig_pf, width="stretch")
        with p2:
            fig_pq = px.bar(
                part_plot,
                labels=t.labels,
                x="config",
                y="query_s_mean",
                error_y="query_s_sd",
                text_auto=".3f",
                color="layout",
                title=t(
                    "端到端查询延迟（含文件发现，单位为秒）", "End-to-End Query Latency Including File Discovery (s)"
                ),
            )
            fig_pq.update_layout(height=330, xaxis_title="", yaxis_title=t("延迟 (秒)", "Latency (s)"))
            st.plotly_chart(fig_pq, width="stretch")
        st.caption(
            t(
                "Hive 分区将扫描文件数从 16 个降至 1 个，扫描量从 145 MiB 降至 424 KiB。"
                "但按任务细分会产生大量目录，列举文件的额外开销使查询耗时达到 12.90 秒。未分区的 Parquet 使用统计信息下推时耗时 0.448 秒。",
                "Key engineering finding: Hive partitioning cuts scanned files from 16 -> 1 (424 KiB vs 145 MiB), "
                "but fine-grained high-cardinality task directories add file-listing overhead (12.90s vs 0.448s on flat Parquet with Parquet statistics pushdown).",
            )
        )

    # Exp 3: Cache, Shuffle Partitions, and ETL Scaling
    st.markdown(
        t(
            "### 实验 3 · 缓存、Shuffle 并行度与规模扩展（10 万至 300 万帧）",
            "### Experiment 3 — Caching, Shuffle Parallelism & 100k–3M Scaling",
        )
    )
    c_col, sh_col, sc_col = st.columns(3)
    with c_col:
        cache_df = b["cache"]
        if not cache_df.empty:
            fig_c = px.bar(
                t.categories(cache_df, "mode").rename(columns=t.label),
                labels=t.labels,
                x=t.label("mode"),
                y=[t.label(col) for col in ["query_total_s_mean", "fill_s_mean"]],
                barmode="stack",
                title=t("缓存效果对比（3 次查询）", "Cached vs Uncached (3 Queries)"),
            )
            fig_c.update_layout(height=340, xaxis_title="", yaxis_title=t("耗时 (秒)", "Elapsed (s)"))
            st.plotly_chart(fig_c, width="stretch")

    with sh_col:
        shuf_df = b["shuffle"]
        if not shuf_df.empty:
            fig_sh = px.line(
                shuf_df.sort_values("partitions"),
                labels=t.labels,
                x="partitions",
                y="elapsed_s_mean",
                error_y="elapsed_s_sd",
                markers=True,
                title=t("Shuffle 分区数调优（最优值为 4）", "Shuffle Partitions Tuning (Optimal = 4)"),
            )
            fig_sh.update_layout(
                height=340, xaxis_title="spark.sql.shuffle.partitions", yaxis_title=t("耗时 (秒)", "Elapsed (s)")
            )
            st.plotly_chart(fig_sh, width="stretch")

    with sc_col:
        scale_df = b["scaling"]
        if not scale_df.empty:
            scale_df = scale_df.sort_values("frames")
            fig_sc = make_subplots(specs=[[{"secondary_y": True}]])
            fig_sc.add_trace(
                go.Bar(
                    x=scale_df["frames"] / 1e6,
                    y=scale_df["elapsed_s_mean"],
                    name=t("ETL 耗时 (秒)", "ETL Time (s)"),
                    marker_color="#2563eb",
                    opacity=0.7,
                ),
                secondary_y=False,
            )
            fig_sc.add_trace(
                go.Scatter(
                    x=scale_df["frames"] / 1e6,
                    y=scale_df["frames_per_s_mean"],
                    mode="lines+markers",
                    name=t("吞吐量 (帧/秒)", "Throughput (frames/s)"),
                    line={"color": "#16a34a", "width": 2.5},
                ),
                secondary_y=True,
            )
            fig_sc.update_layout(
                title=t("ETL 规模扩展（10 万至 300 万帧）", "ETL Data Scaling (0.1M -> 3.0M Frames)"),
                height=340,
                xaxis_title=t("帧数（百万）", "Frames (Millions)"),
            )
            fig_sc.update_yaxes(title_text=t("耗时 (秒)", "Elapsed (s)"), secondary_y=False)
            fig_sc.update_yaxes(title_text=t("吞吐量 (帧/秒)", "Throughput (frames/s)"), secondary_y=True)
            st.plotly_chart(fig_sc, width="stretch")

    # Exp 4: Structured Streaming Latency
    st.markdown(
        t(
            "### 实验 4 · 结构化流处理速率与延迟（500 / 2,000 / 5,000 行/秒）",
            "### Experiment 4 — Structured Streaming Rate vs Latency (500 / 2,000 / 5,000 rows/s)",
        )
    )
    st_df = b["streaming"]
    if not st_df.empty:
        st_df = st_df.sort_values("target_rows_per_s")
        e1, e2 = st.columns(2)
        with e1:
            fig_sr = px.bar(
                st_df.astype({"target_rows_per_s": str}).rename(columns=t.label),
                labels=t.labels,
                x=t.label("target_rows_per_s"),
                y=[t.label(col) for col in ["producer_rows_per_s_mean", "spark_processed_rows_per_s_mean"]],
                barmode="group",
                title=t("目标速率与实际处理速率（行/秒）", "Target vs Actual Processed Rate (rows/s)"),
            )
            fig_sr.update_layout(
                height=330,
                xaxis_title=t("目标速率 (行/秒)", "Target Rate (rows/s)"),
                yaxis_title=t("行/秒", "Rows / s"),
            )
            st.plotly_chart(fig_sr, width="stretch")
        with e2:
            fig_sl = px.line(
                st_df.rename(columns=t.label),
                labels=t.labels,
                x=t.label("target_rows_per_s"),
                y=[t.label(col) for col in ["spark_batch_duration_ms_mean", "delivery_to_completion_ms_mean"]],
                markers=True,
                title=t("微批次与端到端传输延迟 (ms)", "Micro-Batch & End-to-End Delivery Latency (ms)"),
            )
            fig_sl.update_layout(
                height=330,
                xaxis_title=t("目标速率 (行/秒)", "Target Rate (rows/s)"),
                yaxis_title=t("延迟 (ms)", "Latency (ms)"),
            )
            st.plotly_chart(fig_sl, width="stretch")

    # Spark Web UI Screenshots Gallery
    ui_shots = list_spark_ui_screenshots(PATHS)
    if ui_shots:
        st.markdown(t("### Spark Web UI 运行截图", "### Captured Live Spark Web UI Evidence"))
        if t.zh:
            st.caption("以下为 Spark 运行时的原始英文截图。")
        cols = st.columns(2)
        for idx, (label, img_path) in enumerate(ui_shots):
            with cols[idx % 2], st.expander(t.label(label), expanded=(idx < 2)):
                st.image(str(img_path), width="stretch")


def main() -> None:
    st.set_page_config(
        page_title="LeRobot-Spark-Curator",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    reports = _cached_static_reports()
    catalog_df = _cached_episode_catalog()
    try:
        overview, raw_frames = _cached_overview()
    except (OSError, KeyError, ValueError, AttributeError):
        overview, raw_frames = pd.DataFrame(), {}

    with st.sidebar:
        language = st.radio(
            "语言 / Language", ["中文", "English"], horizontal=True, key="language", on_change=_on_language_change
        )
        t = Translator(zh=language == "中文")
        st.title("LeRobot-Spark-Curator")
        st.caption(
            t(
                "基于 Apache Spark 3.5 的具身智能轨迹清洗、MLlib 分析与实时遥测",
                "Embodied AI Trajectory Curation, MLlib Analytics & Streaming Telemetry on Apache Spark 3.5",
            )
        )
        st.markdown(t("**数据来源**　", "**Data Source Mode:** ") + f"`{t.label(PATHS.data_mode_label())}`")
        st.divider()

        all_ds = sorted(raw_frames)
        selected_ds = st.multiselect(
            t("概览数据集筛选", "Overview Dataset Filter"),
            all_ds,
            default=all_ds,
            key="overview_datasets",
            placeholder=t("全部数据集", "All datasets"),
        )

        st.divider()
        if all_ds:
            st.markdown(t(
                f"**概览与质量分析 · 全部 {len(all_ds)} 套**\n"
                f"- {sum(raw_frames.values()):,} 帧，{len(overview):,} 条轨迹\n"
                "- 一级最好，二级次之，三级最低",
                f"**Overview · All {len(all_ds)} datasets**\n"
                f"- {sum(raw_frames.values()):,} frames, {len(overview):,} episodes\n"
                "- Tier 1 is best, Tier 3 is lowest",
            ))
        st.markdown(t(
            "**独立性能对照 · 原六套**\n- 5,517,057 帧，21,679 条轨迹\n- 第 5 页 · 4 组实验，共 66 次测试",
            "**Independent benchmark · Original six datasets**\n- 5,517,057 frames, 21,679 episodes\n- Page 5 · 4 experiments, 66 trials",
        ))

    st.title(
        t(
            "LeRobot-Spark-Curator · 机器人轨迹大数据治理平台",
            "LeRobot-Spark-Curator — Big Data Trajectory Governance Platform",
        )
    )

    titles = [
        t("1. 数据概览与质量", "1. Overview & Quality"),
        t("2. 三维轨迹对比", "2. 3D Trajectory Comparison"),
        t("3. MLlib 与工作空间分析", "3. MLlib & Workspace Insights"),
        t("4. 实时监测与告警", "4. Real-Time Telemetry Alerts"),
        t("5. 六套性能对照", "5. Six-Dataset Benchmarks"),
        t("6. Stage 5 改进验证与调权", "6. Stage 5 Validation & Tuning"),
        t("7. 线缆轨迹筛选", "7. Cable Screening"),
    ]
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = _translated_tabs(titles)

    with tab1:
        render_tab1_overview(overview, raw_frames, selected_ds, t)
    with tab2:
        st.caption(t("本页使用原六套数据集，不受概览筛选影响。", "This page uses the original six datasets independently of the overview filter."))
        render_tab2_3d_comparison(catalog_df, t)
    with tab3:
        st.caption(t("本页使用原六套数据集，不受概览筛选影响。", "This page uses the original six datasets independently of the overview filter."))
        render_tab3_mllib(reports, catalog_df, t)
    with tab4:
        render_tab4_streaming(reports, t)
    with tab5:
        st.info(t(
            "原六套数据共 5,517,057 帧、21,679 条轨迹。保留原 4 组实验、66 次测试结果，不含 LIBERO-Plus 和线缆数据，不受概览筛选影响。",
            "The original six datasets contain 5,517,057 frames and 21,679 episodes. These 4 experiments (66 trials) exclude LIBERO-Plus and cable routing and ignore the overview filter.",
        ))
        render_tab5_benchmarks(reports, t)
    with tab6:
        render_tab6_stage5(REPO_ROOT, t)
    with tab7:
        render_cable_screening(REPO_ROOT, t)


def _on_language_change() -> None:
    # Changing tab labels creates a new widget. Set its default only on a
    # language change, so normal clicks do not change the widget identity.
    st.session_state["tab_default_index"] = st.session_state.get("active_tab_index", 0)

    # The browser stores the formatted selection as text. Resend the underlying
    # values so Streamlit serializes them with the new language's format_func.
    for key in (
        "trajectory_color",
        "gold_ep_select",
        "low_ep_select",
        "pca_color_by",
        "kinematic_feature",
        "classification_task",
        "alert_robot_filter",
        "alert_level_filter",
        "s5_weight_preset",
        "cable_list",
    ):
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]


def _translated_tabs(titles: list[str]):
    # Older Streamlit versions support only client-side tab selection.
    if "on_change" not in signature(st.tabs).parameters:
        return st.tabs(titles)
    default = titles[st.session_state.get("tab_default_index", 0)]
    tabs = st.tabs(titles, key="dashboard_tab", default=default, on_change="rerun")
    st.session_state["active_tab_index"] = titles.index(st.session_state["dashboard_tab"])
    return tabs


if __name__ == "__main__":
    main()
