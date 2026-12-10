"""LeRobot-Spark-Curator Interactive 5-Page Streamlit + Plotly Dashboard.

Pages:
1. Data Panorama & Curation Overview
2. 3D Robot Trajectory Cleaning Comparison (Gold vs Silver/Reject)
3. Workspace Distribution & Spark MLlib Clustering/Classification Insights
4. Real-Time Telemetry Monitoring & Anomaly Alerting (Structured Streaming)
5. Spark System Performance Benchmark & Spark UI Gallery (4 Experiments)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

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

REPO_ROOT = Path(__file__).resolve().parent.parent
PATHS = DashboardPaths(repo_root=REPO_ROOT)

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


@st.cache_data(show_spinner=False)
def _cached_static_reports() -> dict[str, Any]:
    return {
        "funnel": load_json_safe(PATHS.outputs_dir / "cleaning_funnel.json"),
        "quality": load_json_safe(PATHS.outputs_dir / "quality_summary.json"),
        "mllib": load_json_safe(PATHS.outputs_dir / "mllib_report.json"),
        "k_sweep": load_csv_safe(PATHS.outputs_dir / "mllib_kmeans_k_sweep.csv"),
        "cluster_profiles": load_csv_safe(PATHS.outputs_dir / "mllib_cluster_profiles.csv"),
        "cls_metrics": load_csv_safe(PATHS.outputs_dir / "mllib_classification_metrics.csv"),
        "stream_progress": load_csv_safe(PATHS.outputs_dir / "streaming_progress.csv"),
        "benchmarks": load_all_benchmarks(PATHS),
    }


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
) -> go.Figure:
    """Create an interactive 3D end-effector trajectory plot with spike & idle overlays."""
    fig = go.Figure()
    if traj_df.empty:
        fig.update_layout(title=f"{title} (No frames available)", height=440)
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
            name="EE Trajectory",
            line=dict(color=color_vals, colorscale="Turbo", cmin=0.0, cmax=cmax, width=5),
            marker=dict(
                size=3,
                color=color_vals,
                colorscale="Turbo",
                cmin=0.0,
                cmax=cmax,
                colorbar=dict(title=color_metric, len=0.65, thickness=12),
            ),
            customdata=np.stack(
                [traj_df["frame_index"], traj_df["speed"], traj_df["jerk"], traj_df["is_idle"], traj_df["is_spike"]],
                axis=-1,
            ),
            hovertemplate=(
                "Frame %{customdata[0]}<br>"
                "XYZ: (%{x:.3f}, %{y:.3f}, %{z:.3f})<br>"
                "Speed: %{customdata[1]:.3f} | Jerk: %{customdata[2]:.2f}<br>"
                "Idle: %{customdata[3]} | Spike: %{customdata[4]}<extra></extra>"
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
            name="Start",
            marker=dict(size=7, color="#16a34a", symbol="circle"),
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[traj_df["ee_x"].iloc[-1]],
            y=[traj_df["ee_y"].iloc[-1]],
            z=[traj_df["ee_z"].iloc[-1]],
            mode="markers",
            name="End",
            marker=dict(size=7, color="#2563eb", symbol="square"),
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
                name=f"Jerk Spikes ({len(spikes)})",
                marker=dict(size=6, color="#dc2626", symbol="diamond", line=dict(color="white", width=1)),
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
                name=f"Idle Frames ({len(idle)})",
                marker=dict(size=4, color="#f59e0b", opacity=0.65),
            )
        )

    fig.update_layout(
        title=title,
        height=460,
        margin=dict(l=0, r=0, t=42, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=0.01, xanchor="left", x=0.01),
        scene=dict(
            xaxis_title="ee_x",
            yaxis_title="ee_y",
            zaxis_title="ee_z",
            aspectmode="data",
        ),
    )
    return fig


def build_waveform_figure(traj_df: pd.DataFrame, title: str) -> go.Figure:
    """Create synchronized Speed & Jerk time-series plots with spike & idle markers."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=("Action Speed (||da|| / dt)", "Kinematic Jerk (|da/dt^2|)"),
    )
    if traj_df.empty:
        fig.update_layout(title=title, height=340)
        return fig

    x_axis = traj_df["frame_index"]
    fig.add_trace(
        go.Scatter(x=x_axis, y=traj_df["speed"], mode="lines", name="Speed", line=dict(color="#2563eb", width=2)),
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
                name="Idle",
                marker=dict(color="#f59e0b", size=5, opacity=0.8),
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(x=x_axis, y=traj_df["jerk"], mode="lines", name="Jerk", line=dict(color="#7c3aed", width=1.8)),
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
                name="Jerk Spike",
                marker=dict(color="#dc2626", size=7, symbol="diamond"),
            ),
            row=2,
            col=1,
        )

    fig.update_xaxes(title_text="Frame Index", row=2, col=1)
    fig.update_layout(
        title=title,
        height=350,
        margin=dict(l=10, r=10, t=42, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def render_tab1_overview(reports: dict[str, Any], catalog_df: pd.DataFrame, selected_datasets: list[str]) -> None:
    st.subheader("Data Panorama & Bronze -> Silver -> Gold Curation Overview")
    funnel = reports["funnel"]
    quality = reports["quality"]

    total_frames = funnel.get("total_raw_frames", 0)
    total_eps = quality.get("total_episodes", 0)
    gold_eps = quality.get("gold_episodes", 0)
    gold_pct = quality.get("gold_episode_pct", 0.0)
    idle_frames = funnel.get("total_idle_frames", 0)
    spike_frames = funnel.get("total_spike_frames", 0)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Frames (Bronze)", f"{total_frames:,}")
    c2.metric("Total Episodes", f"{total_eps:,}")
    c3.metric("Gold Tier Episodes", f"{gold_eps:,}", f"{gold_pct:.1f}%")
    c4.metric("Idle Frames Flagged", f"{idle_frames:,}", f"{idle_frames * 100.0 / max(total_frames, 1):.2f}%")
    c5.metric("Jerk Spikes Flagged", f"{spike_frames:,}", f"{spike_frames * 100.0 / max(total_frames, 1):.2f}%")

    col_left, col_right = st.columns([1.15, 1.0])

    with col_left:
        # Curation funnel across frames
        curated_gold_frames = quality.get("exported_gold_frames", 0)
        active_frames = max(total_frames - idle_frames, 0)
        funnel_df = pd.DataFrame(
            {
                "Stage": [
                    "1. Bronze Raw Loaded",
                    "2. Integrity & Dedup (Silver)",
                    "3. Gold Tier Curated Frames",
                    "4. Active Non-Idle Motion Frames",
                ],
                "Frames": [
                    total_frames,
                    funnel.get("total_silver_frames", total_frames),
                    curated_gold_frames,
                    active_frames,
                ],
            }
        )
        fig_funnel = px.funnel(
            funnel_df,
            x="Frames",
            y="Stage",
            title="Frame-Level Data Curation Funnel",
            color_discrete_sequence=["#2563eb"],
        )
        fig_funnel.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_funnel, use_container_width=True)

    with col_right:
        tier_df = pd.DataFrame(
            {
                "Tier": ["Gold", "Silver", "Reject"],
                "Episodes": [
                    quality.get("gold_episodes", 0),
                    quality.get("silver_episodes", 0),
                    quality.get("reject_episodes", 0),
                ],
            }
        )
        fig_pie = px.pie(
            tier_df,
            names="Tier",
            values="Episodes",
            hole=0.45,
            color="Tier",
            color_discrete_map=TIER_COLORS,
            title="Episode Quality Tier Distribution (21,679 Episodes)",
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        fig_pie.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_pie, use_container_width=True)

    # Per-dataset summary bar + score histogram
    ds_rows = pd.DataFrame(quality.get("datasets", []))
    if not ds_rows.empty:
        filtered_ds = ds_rows[ds_rows["dataset_name"].isin(selected_datasets)] if selected_datasets else ds_rows
        col_a, col_b = st.columns(2)
        with col_a:
            melted = filtered_ds.melt(
                id_vars=["dataset_name"],
                value_vars=["gold_episode_pct", "silver_episode_pct", "reject_episode_pct"],
                var_name="Tier",
                value_name="Percentage",
            )
            melted["Tier"] = melted["Tier"].map(
                {"gold_episode_pct": "Gold", "silver_episode_pct": "Silver", "reject_episode_pct": "Reject"}
            )
            fig_stack = px.bar(
                melted,
                x="dataset_name",
                y="Percentage",
                color="Tier",
                color_discrete_map=TIER_COLORS,
                barmode="stack",
                title="Quality Tier Share by Dataset (%)",
            )
            fig_stack.update_layout(height=360, xaxis_title="", yaxis_title="Share (%)")
            st.plotly_chart(fig_stack, use_container_width=True)

        with col_b:
            if not catalog_df.empty:
                sub_cat = catalog_df[catalog_df["dataset_name"].isin(selected_datasets)] if selected_datasets else catalog_df
                fig_hist = px.histogram(
                    sub_cat,
                    x="quality_score",
                    color="quality_tier",
                    nbins=40,
                    color_discrete_map=TIER_COLORS,
                    title="Episode Quality Score Distribution (0–100)",
                )
                fig_hist.add_vline(x=80, line_dash="dash", line_color="#16a34a", annotation_text="Gold (80)")
                fig_hist.add_vline(x=60, line_dash="dash", line_color="#dc2626", annotation_text="Reject (60)")
                fig_hist.update_layout(height=360, xaxis_title="Quality Score", yaxis_title="Episodes")
                st.plotly_chart(fig_hist, use_container_width=True)

        st.markdown("#### Dataset-Level Quality & Kinematic Summary")
        display_cols = [
            "dataset_name",
            "total_episodes",
            "total_frames",
            "gold_episode_pct",
            "silver_episode_pct",
            "reject_episode_pct",
            "mean_quality_score",
            "mean_idle_ratio",
            "mean_spike_ratio",
        ]
        st.dataframe(filtered_ds[[c for c in display_cols if c in filtered_ds.columns]], use_container_width=True, hide_index=True)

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
                st.info(
                    f"**Unsupervised Kinematic Validation on DROID (`15,741` labeled episodes):** "
                    f"Failed trajectories (`{int(grp.loc[False, 'episodes']):,}`) exhibit "
                    f"**{grp.loc[False, 'mean_idle'] * 100:.2f}%** mean idle ratio vs "
                    f"**{grp.loc[True, 'mean_idle'] * 100:.2f}%** for successful ones "
                    f"(**{grp.loc[False, 'mean_idle'] / max(grp.loc[True, 'mean_idle'], 1e-6):.1f}x higher**), "
                    f"scoring **{grp.loc[False, 'mean_score']:.2f}** vs **{grp.loc[True, 'mean_score']:.2f}** without using success labels."
                )


def render_tab2_3d_comparison(catalog_df: pd.DataFrame) -> None:
    st.subheader("Interactive 3D End-Effector Trajectory Cleaning Comparison (Gold vs Silver/Reject)")
    if catalog_df.empty:
        st.warning("Episode catalog not found. Run `python -m dashboard.prepare_cache` or mount `data/gold/mllib_clusters`.")
        return

    all_datasets = sorted(catalog_df["dataset_name"].unique().tolist())
    # Default to a 3D dataset with clear Gold vs Silver/Reject contrast
    default_ds = "droid_1_0_1" if "droid_1_0_1" in all_datasets else all_datasets[0]

    ctrl1, ctrl2 = st.columns([2, 1])
    with ctrl1:
        ds_name = st.selectbox("Select Robot Dataset", all_datasets, index=all_datasets.index(default_ds))
    with ctrl2:
        color_metric = st.selectbox("3D Color Mapping", ["jerk", "speed", "timestamp"], index=0)

    ds_cat = catalog_df[catalog_df["dataset_name"] == ds_name].copy()
    avail_eps = list_available_trajectory_episodes(PATHS, ds_name)
    if avail_eps is not None:
        ds_cat = ds_cat[ds_cat["episode_index"].isin(avail_eps)]
        st.caption(
            f"Showing **{len(ds_cat)}** real curated high/low-score showcase episodes for `{ds_name}` "
            f"(connect to full `data/silver/` on VM to browse all episodes)."
        )

    if ds_cat.empty:
        st.warning(f"No trajectory frames available for `{ds_name}`.")
        return

    sorted_high = ds_cat.sort_values(["quality_score", "episode_index"], ascending=[False, True])
    sorted_low = ds_cat.sort_values(["quality_score", "episode_index"], ascending=[True, True])

    def _fmt_ep(row: pd.Series) -> str:
        return (
            f"Ep #{int(row['episode_index'])} | {row['quality_tier']} ({row['quality_score']:.1f}) | "
            f"len={int(row['ep_len'])} | idle={row['idle_ratio'] * 100:.1f}% | "
            f"spike={row['spike_ratio'] * 100:.2f}% | {row['primary_issue']}"
        )

    high_options = sorted_high.head(25)
    low_options = sorted_low.head(25)

    high_labels = {int(r["episode_index"]): _fmt_ep(r) for _, r in high_options.iterrows()}
    low_labels = {int(r["episode_index"]): _fmt_ep(r) for _, r in low_options.iterrows()}

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("### High-Quality Trajectory (Gold)")
        gold_ep = st.selectbox(
            "Select Gold Episode",
            options=list(high_labels.keys()),
            format_func=lambda eid: high_labels[eid],
            key="gold_ep_select",
        )
        gold_meta = ds_cat[ds_cat["episode_index"] == gold_ep].iloc[0]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Score", f"{gold_meta['quality_score']:.1f}", gold_meta["quality_tier"])
        m2.metric("Frames", f"{int(gold_meta['ep_len'])}")
        m3.metric("Idle Ratio", f"{gold_meta['idle_ratio'] * 100:.1f}%")
        m4.metric("P95 Jerk", f"{gold_meta['p95_jerk']:.1f}")

        gold_traj = _cached_trajectory(ds_name, int(gold_ep))
        st.plotly_chart(
            build_3d_trajectory_figure(gold_traj, f"Gold Ep #{gold_ep} ({ds_name})", color_metric=color_metric),
            use_container_width=True,
        )
        st.plotly_chart(
            build_waveform_figure(gold_traj, f"Gold Ep #{gold_ep} — Speed & Jerk Waveforms"),
            use_container_width=True,
        )

    with col_r:
        st.markdown("### Low-Quality / Anomalous Trajectory (Silver / Reject)")
        low_ep = st.selectbox(
            "Select Low-Score Episode",
            options=list(low_labels.keys()),
            format_func=lambda eid: low_labels[eid],
            key="low_ep_select",
        )
        low_meta = ds_cat[ds_cat["episode_index"] == low_ep].iloc[0]
        n1, n2, n3, n4 = st.columns(4)
        n1.metric("Score", f"{low_meta['quality_score']:.1f}", f"{low_meta['quality_tier']} ({low_meta['primary_issue']})")
        n2.metric("Frames", f"{int(low_meta['ep_len'])}")
        n3.metric("Idle Ratio", f"{low_meta['idle_ratio'] * 100:.1f}%")
        n4.metric("P95 Jerk", f"{low_meta['p95_jerk']:.1f}")

        low_traj = _cached_trajectory(ds_name, int(low_ep))
        st.plotly_chart(
            build_3d_trajectory_figure(low_traj, f"{low_meta['quality_tier']} Ep #{low_ep} ({ds_name})", color_metric=color_metric),
            use_container_width=True,
        )
        st.plotly_chart(
            build_waveform_figure(low_traj, f"{low_meta['quality_tier']} Ep #{low_ep} — Speed & Jerk Waveforms"),
            use_container_width=True,
        )


def render_tab3_mllib(reports: dict[str, Any], catalog_df: pd.DataFrame) -> None:
    st.subheader("Workspace Distribution & Spark MLlib Clustering / Classification Insights")
    k_sweep = reports["k_sweep"]
    profiles = reports["cluster_profiles"]
    cls_metrics = reports["cls_metrics"]
    mllib_json = reports["mllib"]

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
                    name="Silhouette Score",
                    line=dict(color="#2563eb", width=3),
                    marker=dict(size=9),
                ),
                secondary_y=False,
            )
            fig_k.add_trace(
                go.Bar(
                    x=k_sweep["k"],
                    y=k_sweep["training_cost_wssse"],
                    name="WSSSE Cost",
                    opacity=0.25,
                    marker_color="#64748b",
                ),
                secondary_y=True,
            )
            fig_k.update_layout(
                title=f"K-Means Model Selection (Optimal K = {mllib_json.get('kmeans_best_k', 5)})",
                height=380,
                xaxis=dict(dtick=1, title="Number of Clusters (K)"),
            )
            fig_k.update_yaxes(title_text="Silhouette Score", secondary_y=False)
            fig_k.update_yaxes(title_text="WSSSE", secondary_y=True)
            st.plotly_chart(fig_k, use_container_width=True)

    with col2:
        if not catalog_df.empty and "pca_x" in catalog_df.columns:
            color_by = st.radio(
                "PCA Scatter Color By",
                ["cluster_label", "quality_tier", "dataset_name"],
                horizontal=True,
                key="pca_color_by",
            )
            sample_n = min(len(catalog_df), 4500)
            plot_df = catalog_df.sample(n=sample_n, random_state=42) if len(catalog_df) > sample_n else catalog_df
            fig_pca = px.scatter(
                plot_df,
                x="pca_x",
                y="pca_y",
                color=color_by,
                color_discrete_map=TIER_COLORS if color_by == "quality_tier" else None,
                hover_data=["dataset_name", "episode_index", "quality_score", "idle_ratio", "spike_ratio"],
                opacity=0.65,
                title=f"Spark MLlib PCA 2D Projection ({sample_n:,} sampled / {len(catalog_df):,} episodes)",
            )
            fig_pca.update_traces(marker=dict(size=5))
            fig_pca.update_layout(height=360, margin=dict(l=10, r=10, t=42, b=10))
            st.plotly_chart(fig_pca, use_container_width=True)

    if not profiles.empty:
        st.markdown("#### K-Means Cluster Physical Profiles (Optimal K=5)")
        st.dataframe(profiles, use_container_width=True, hide_index=True)

    if not catalog_df.empty:
        st.markdown("#### Kinematic Feature Distributions Across Datasets")
        feat_choice = st.selectbox(
            "Inspect Kinematic Distribution",
            ["idle_ratio", "spike_ratio", "quality_score", "ep_len", "path_length"],
            index=0,
        )
        fig_box = px.box(
            catalog_df,
            x="dataset_name",
            y=feat_choice,
            color="dataset_name",
            points=False,
            title=f"Distribution of `{feat_choice}` by Robot Dataset",
        )
        fig_box.update_layout(height=340, showlegend=False, xaxis_title="")
        st.plotly_chart(fig_box, use_container_width=True)

    # Supervised Classification comparison + Confusion Matrices + Feature Importances
    st.markdown("#### Supervised Classification: Logistic Regression vs Random Forest")
    if not cls_metrics.empty:
        task_names = cls_metrics["task"].unique().tolist()
        selected_task = st.selectbox("Select Classification Task", task_names, index=0)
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
                m_melt,
                x="Metric",
                y="Score",
                color="model",
                barmode="group",
                text_auto=".4f",
                title=f"Model Comparison ({selected_task})",
            )
            fig_cls.update_yaxes(range=[0.0, 1.08])
            fig_cls.update_layout(height=340)
            st.plotly_chart(fig_cls, use_container_width=True)

        with c_mid:
            rf_row = task_df[task_df["model"] == "RandomForest"].iloc[0] if (task_df["model"] == "RandomForest").any() else task_df.iloc[0]
            cm = np.array([[int(rf_row["tn"]), int(rf_row["fp"])], [int(rf_row["fn"]), int(rf_row["tp"])]])
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=["Pred 0", "Pred 1"],
                y=["True 0", "True 1"],
                color_continuous_scale="Blues",
                title=f"Confusion Matrix ({rf_row['model']})",
            )
            fig_cm.update_layout(height=340, coloraxis_showscale=False)
            st.plotly_chart(fig_cm, use_container_width=True)

        with c_right:
            cls_records = mllib_json.get("classification_results", [])
            rf_imp = next(
                (r.get("feature_importances", {}) for r in cls_records if r.get("task") == selected_task and r.get("model") == "RandomForest"),
                {},
            )
            if rf_imp:
                imp_df = (
                    pd.DataFrame([{"Feature": k, "Importance": v} for k, v in rf_imp.items()])
                    .sort_values("Importance", ascending=True)
                )
                fig_imp = px.bar(
                    imp_df,
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    text_auto=".3f",
                    title="RandomForest Feature Importances",
                    color_discrete_sequence=["#0ea5e9"],
                )
                fig_imp.update_layout(height=340, yaxis_title="")
                st.plotly_chart(fig_imp, use_container_width=True)


def render_tab4_streaming(reports: dict[str, Any]) -> None:
    st.subheader("Real-Time Telemetry Monitoring & Anomaly Alerting (Structured Streaming)")

    ctrl_l, ctrl_m, ctrl_r = st.columns([1, 1, 2])
    with ctrl_l:
        if st.button("Refresh Live Stream Now", type="primary"):
            st.rerun()
    with ctrl_m:
        auto_refresh = st.toggle("Auto-Refresh (2s)", value=False)
    with ctrl_r:
        st.caption(
            "Reads live `data/gold/stream_alerts_live.jsonl` & `data/gold/stream_metrics/` when `job4_streaming_monitor.py` runs, "
            "or displays the latest verified streaming snapshot."
        )

    alerts_df = load_stream_alerts(PATHS, max_rows=300)
    metrics_df = load_stream_metrics(PATHS)
    prog_df = reports["stream_progress"]

    total_rows_streamed = int(prog_df["num_input_rows"].sum()) if not prog_df.empty and "num_input_rows" in prog_df.columns else 0
    non_empty_prog = prog_df[prog_df["num_input_rows"] > 0] if not prog_df.empty and "num_input_rows" in prog_df.columns else pd.DataFrame()
    avg_proc_rps = float(non_empty_prog["processed_rows_per_sec"].mean()) if not non_empty_prog.empty else 0.0
    avg_batch_ms = float(non_empty_prog["batch_duration_ms"].mean()) if not non_empty_prog.empty else 0.0
    crit_cnt = int((alerts_df["alert_level"] == "CRITICAL").sum()) if not alerts_df.empty and "alert_level" in alerts_df.columns else 0
    warn_cnt = int((alerts_df["alert_level"] == "WARNING").sum()) if not alerts_df.empty and "alert_level" in alerts_df.columns else 0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Streamed Frames", f"{total_rows_streamed:,}")
    k2.metric("CRITICAL Alerts", f"{crit_cnt}")
    k3.metric("WARNING Alerts", f"{warn_cnt}")
    k4.metric("Avg Processed Rate", f"{avg_proc_rps:,.0f} rows/s")
    k5.metric("Avg Batch Latency", f"{avg_batch_ms:,.0f} ms")

    c1, c2 = st.columns(2)
    with c1:
        if not metrics_df.empty:
            fig_jerk = px.line(
                metrics_df,
                x="window_end",
                y="max_jerk",
                color="robot_id",
                markers=True,
                title="Sliding-Window Max Jerk by Robot (Threshold = 500)",
            )
            fig_jerk.add_hline(y=500.0, line_dash="dash", line_color="#dc2626", annotation_text="Jerk Alert (500)")
            fig_jerk.update_layout(height=340, xaxis_title="Window End", yaxis_title="Max Jerk")
            st.plotly_chart(fig_jerk, use_container_width=True)
        else:
            st.info("No window metrics found yet.")

    with c2:
        if not non_empty_prog.empty:
            fig_prog = make_subplots(specs=[[{"secondary_y": True}]])
            fig_prog.add_trace(
                go.Bar(
                    x=non_empty_prog["batch_id"],
                    y=non_empty_prog["processed_rows_per_sec"],
                    name="Processed rows/s",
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
                    name="Batch Duration (ms)",
                    line=dict(color="#dc2626", width=2.5),
                ),
                secondary_y=True,
            )
            fig_prog.update_layout(title="Micro-Batch Throughput & Execution Latency", height=340, xaxis_title="Micro-Batch ID")
            fig_prog.update_yaxes(title_text="Processed rows/s", secondary_y=False)
            fig_prog.update_yaxes(title_text="Batch Latency (ms)", secondary_y=True)
            st.plotly_chart(fig_prog, use_container_width=True)

    st.markdown("#### Real-Time Anomaly Alert Feed")
    if not alerts_df.empty:
        f1, f2 = st.columns(2)
        with f1:
            robot_opts = ["ALL"] + sorted(alerts_df["robot_id"].dropna().unique().tolist())
            robot_sel = st.selectbox("Filter Robot ID", robot_opts, key="alert_robot_filter")
        with f2:
            level_opts = ["ALL", "CRITICAL", "WARNING"]
            level_sel = st.selectbox("Filter Alert Level", level_opts, key="alert_level_filter")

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
        st.dataframe(view_alerts[[c for c in show_cols if c in view_alerts.columns]], use_container_width=True, hide_index=True)
    else:
        st.info("No anomaly alerts recorded yet. Run `telemetry_producer.py` and `job4_streaming_monitor.py` to stream live events.")

    if auto_refresh:
        time.sleep(2.0)
        st.rerun()


def render_tab5_benchmarks(reports: dict[str, Any]) -> None:
    st.subheader("Spark System Performance Benchmarks (4 Experiments × 3 Repeats = 66 Trials)")
    b = reports["benchmarks"]

    # Exp 1: Storage Format & Compression
    st.markdown("### Experiment 1 — Storage Format & Compression (1M Frames)")
    storage_df = b["storage"]
    if not storage_df.empty:
        s1, s2 = st.columns(2)
        with s1:
            fig_sz = px.bar(
                storage_df,
                x="format",
                y="size_mib_mean",
                error_y="size_mib_sd",
                text_auto=".1f",
                color="format",
                title="Disk Footprint (MiB, lower is better)",
            )
            fig_sz.update_layout(height=340, showlegend=False, xaxis_title="", yaxis_title="Size (MiB)")
            st.plotly_chart(fig_sz, use_container_width=True)
        with s2:
            fig_qt = px.bar(
                storage_df,
                x="format",
                y="query_s_mean",
                error_y="query_s_sd",
                text_auto=".3f",
                color="format",
                title="Aggregation Query Latency (s, lower is better)",
            )
            fig_qt.update_layout(height=340, showlegend=False, xaxis_title="", yaxis_title="Query Time (s)")
            st.plotly_chart(fig_qt, use_container_width=True)

    # Exp 2: Partitioning & Predicate Pushdown
    st.markdown("### Experiment 2 — Hive Partitioning vs Predicate Pushdown (1M Frames)")
    part_df = b["partitioning"]
    if not part_df.empty:
        part_plot = part_df.copy()
        part_plot["config"] = part_plot["layout"] + " | pushdown=" + part_plot["pushdown"].astype(str)
        p1, p2 = st.columns(2)
        with p1:
            fig_pf = px.bar(
                part_plot,
                x="config",
                y="scan_files_mean",
                text_auto=".0f",
                color="layout",
                title="Scanned Parquet Files (16 -> 1 via Hive Pruning)",
            )
            fig_pf.update_layout(height=330, xaxis_title="", yaxis_title="Files Scanned")
            st.plotly_chart(fig_pf, use_container_width=True)
        with p2:
            fig_pq = px.bar(
                part_plot,
                x="config",
                y="query_s_mean",
                error_y="query_s_sd",
                text_auto=".3f",
                color="layout",
                title="End-to-End Query Latency Including File Discovery (s)",
            )
            fig_pq.update_layout(height=330, xaxis_title="", yaxis_title="Latency (s)")
            st.plotly_chart(fig_pq, use_container_width=True)
        st.caption(
            "Key engineering finding: Hive partitioning cuts scanned files from 16 -> 1 (424 KiB vs 145 MiB), "
            "but fine-grained high-cardinality task directories add file-listing overhead (12.90s vs 0.448s on flat Parquet with Parquet statistics pushdown)."
        )

    # Exp 3: Cache, Shuffle Partitions, and ETL Scaling
    st.markdown("### Experiment 3 — Caching, Shuffle Parallelism & 100k–3M Scaling")
    c_col, sh_col, sc_col = st.columns(3)
    with c_col:
        cache_df = b["cache"]
        if not cache_df.empty:
            fig_c = px.bar(
                cache_df,
                x="mode",
                y=["query_total_s_mean", "fill_s_mean"],
                barmode="stack",
                title="Cached vs Uncached (3 Queries)",
            )
            fig_c.update_layout(height=340, xaxis_title="", yaxis_title="Elapsed (s)")
            st.plotly_chart(fig_c, use_container_width=True)

    with sh_col:
        shuf_df = b["shuffle"]
        if not shuf_df.empty:
            fig_sh = px.line(
                shuf_df.sort_values("partitions"),
                x="partitions",
                y="elapsed_s_mean",
                error_y="elapsed_s_sd",
                markers=True,
                title="Shuffle Partitions Tuning (Optimal = 4)",
            )
            fig_sh.update_layout(height=340, xaxis_title="spark.sql.shuffle.partitions", yaxis_title="Elapsed (s)")
            st.plotly_chart(fig_sh, use_container_width=True)

    with sc_col:
        scale_df = b["scaling"]
        if not scale_df.empty:
            scale_df = scale_df.sort_values("frames")
            fig_sc = make_subplots(specs=[[{"secondary_y": True}]])
            fig_sc.add_trace(
                go.Bar(
                    x=scale_df["frames"] / 1e6,
                    y=scale_df["elapsed_s_mean"],
                    name="ETL Time (s)",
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
                    name="Throughput (frames/s)",
                    line=dict(color="#16a34a", width=2.5),
                ),
                secondary_y=True,
            )
            fig_sc.update_layout(title="ETL Data Scaling (0.1M -> 3.0M Frames)", height=340, xaxis_title="Frames (Millions)")
            fig_sc.update_yaxes(title_text="Elapsed (s)", secondary_y=False)
            fig_sc.update_yaxes(title_text="Throughput (frames/s)", secondary_y=True)
            st.plotly_chart(fig_sc, use_container_width=True)

    # Exp 4: Structured Streaming Latency
    st.markdown("### Experiment 4 — Structured Streaming Rate vs Latency (500 / 2,000 / 5,000 rows/s)")
    st_df = b["streaming"]
    if not st_df.empty:
        st_df = st_df.sort_values("target_rows_per_s")
        e1, e2 = st.columns(2)
        with e1:
            fig_sr = px.bar(
                st_df,
                x=st_df["target_rows_per_s"].astype(str),
                y=["producer_rows_per_s_mean", "spark_processed_rows_per_s_mean"],
                barmode="group",
                title="Target vs Actual Processed Rate (rows/s)",
            )
            fig_sr.update_layout(height=330, xaxis_title="Target Rate (rows/s)", yaxis_title="Rows / s")
            st.plotly_chart(fig_sr, use_container_width=True)
        with e2:
            fig_sl = px.line(
                st_df,
                x="target_rows_per_s",
                y=["spark_batch_duration_ms_mean", "delivery_to_completion_ms_mean"],
                markers=True,
                title="Micro-Batch & End-to-End Delivery Latency (ms)",
            )
            fig_sl.update_layout(height=330, xaxis_title="Target Rate (rows/s)", yaxis_title="Latency (ms)")
            st.plotly_chart(fig_sl, use_container_width=True)

    # Spark Web UI Screenshots Gallery
    ui_shots = list_spark_ui_screenshots(PATHS)
    if ui_shots:
        st.markdown("### Captured Live Spark Web UI Evidence")
        cols = st.columns(2)
        for idx, (label, img_path) in enumerate(ui_shots):
            with cols[idx % 2]:
                with st.expander(label, expanded=(idx < 2)):
                    st.image(str(img_path), use_container_width=True)


def main() -> None:
    st.set_page_config(
        page_title="LeRobot-Spark-Curator Dashboard",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    reports = _cached_static_reports()
    catalog_df = _cached_episode_catalog()

    with st.sidebar:
        st.title("LeRobot-Spark-Curator")
        st.caption("Embodied AI Trajectory Curation, MLlib Analytics & Streaming Telemetry on Apache Spark 3.5")
        st.markdown(f"**Data Source Mode:** `{PATHS.data_mode_label()}`")
        st.divider()

        all_ds = sorted(catalog_df["dataset_name"].unique().tolist()) if not catalog_df.empty else []
        selected_ds = st.multiselect("Overview Dataset Filter", all_ds, default=all_ds)

        st.divider()
        st.markdown(
            "**Pipeline Coverage**\n"
            "- **Bronze -> Silver:** 5,517,057 frames\n"
            "- **Gold Scoring:** 21,679 episodes\n"
            "- **MLlib:** K-Means (K=5) + LR/RF\n"
            "- **Streaming:** 2s/1s sliding window\n"
            "- **Benchmarks:** 4 groups (66 trials)"
        )

    st.title("LeRobot-Spark-Curator — Big Data Trajectory Governance Platform")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1. Data Panorama",
            "2. 3D Trajectory Comparison",
            "3. MLlib & Workspace Insights",
            "4. Real-Time Telemetry Alerts",
            "5. Spark Benchmarks & UI",
        ]
    )

    with tab1:
        render_tab1_overview(reports, catalog_df, selected_ds)
    with tab2:
        render_tab2_3d_comparison(catalog_df)
    with tab3:
        render_tab3_mllib(reports, catalog_df)
    with tab4:
        render_tab4_streaming(reports)
    with tab5:
        render_tab5_benchmarks(reports)


if __name__ == "__main__":
    main()
