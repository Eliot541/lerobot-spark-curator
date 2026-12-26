"""Page 6 of the LeRobot-Spark-Curator Dashboard: Stage 5 Validation & Interactive Tuning.

Keeps Pages 1-5 strictly locked to the original 6-dataset baseline while providing:
  1. Interactive What-If quality weight & Gold threshold simulator over all 15,741
     labeled DROID episodes (exact 2-decimal rounding parity with Spark Job 2).
  2. Interactive charts and tables for Stage 5 follow-up verification:
     - Storage layout total-cost / break-even (write + point query + full scan)
     - Native Spark SQL vs UDFs & AQE dynamic skew optimization
     - MLlib 2x2 factor ablation, mid-episode early warning (25%-100%), unseen-task split
     - VLA LIBERO-Plus (2.24M frames, 14,347 episodes) Sim-vs-Real comparison
     - Sustained streaming P50/P95/P99 stability & event-time watermark semantics
  3. 300 DPI Stage 5 publication figures gallery.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from dashboard.data_loader import DashboardPaths, load_csv_safe, load_json_safe
from dashboard.i18n import Translator

DEFAULT_WEIGHTS = (0.35, 0.30, 0.20, 0.15)

WEIGHT_PRESETS: dict[str, tuple[float, float, float, float]] = {
    "default_baseline": (0.35, 0.30, 0.20, 0.15),
    "active_dominant": (0.20, 0.55, 0.15, 0.10),
    "uniform_equal": (0.25, 0.25, 0.25, 0.25),
    "kinematics_30_70": (0.30, 0.70, 0.00, 0.00),
}


def normalize_weights(
    w_smooth: float,
    w_active: float,
    w_integrity: float,
    w_duration: float,
) -> tuple[float, float, float, float]:
    """Normalize four non-negative weights to sum to 1.0 (fallback to default baseline)."""
    raw = np.array([max(float(w_smooth), 0.0), max(float(w_active), 0.0), max(float(w_integrity), 0.0), max(float(w_duration), 0.0)], dtype=np.float64)
    total = float(raw.sum())
    if total <= 1e-12:
        return DEFAULT_WEIGHTS
    norm = raw / total
    return (float(norm[0]), float(norm[1]), float(norm[2]), float(norm[3]))


def compute_what_if_metrics(
    subscores_df: pd.DataFrame,
    weights: tuple[float, float, float, float],
    gold_threshold: float = 80.0,
) -> dict[str, Any]:
    """Recompute DROID curation & manual-review trade-off metrics under custom weights/threshold.

    Uses exact 2-decimal rounding (`np.round(raw + 1e-12, 2)`) matching Spark Job 2's
    `F.round(..., 2)` so the default (0.35, 0.30, 0.20, 0.15) at threshold 80.0
    matches the baseline catalog Gold count exactly.
    """
    if subscores_df.empty:
        return {
            "episodes_total": 0,
            "gold_episodes": 0,
            "non_gold_episodes": 0,
            "gold_pct": 0.0,
            "overall_success_rate": 0.0,
            "gold_success_rate": 0.0,
            "non_gold_success_rate": 0.0,
            "success_lift_pp": 0.0,
            "failure_enrichment_ratio": 1.0,
            "total_failures": 0,
            "non_gold_failures_caught": 0,
            "failure_capture_recall_pct": 0.0,
            "non_gold_failure_precision_pct": 0.0,
            "threshold_curve": pd.DataFrame(),
        }

    ws, wa, wi, wd = normalize_weights(*weights)
    s_sm = subscores_df["s_smooth"].to_numpy(dtype=np.float64)
    s_ac = subscores_df["s_active"].to_numpy(dtype=np.float64)
    s_in = subscores_df["s_integrity"].to_numpy(dtype=np.float64)
    s_du = subscores_df["s_duration"].to_numpy(dtype=np.float64)
    y = subscores_df["is_episode_successful"].astype(bool).astype(int).to_numpy()

    scores = np.round(ws * s_sm + wa * s_ac + wi * s_in + wd * s_du + 1e-12, 2)
    n_total = len(y)
    total_fail = int(np.sum(y == 0))
    overall_succ = float(np.mean(y))

    def _eval_threshold(thr: float) -> dict[str, Any]:
        gold_mask = scores >= thr
        non_mask = ~gold_mask
        n_gold = int(np.sum(gold_mask))
        n_non = int(np.sum(non_mask))
        gold_succ = float(np.mean(y[gold_mask])) if n_gold > 0 else 0.0
        non_succ = float(np.mean(y[non_mask])) if n_non > 0 else overall_succ
        gold_fail_rate = 1.0 - gold_succ
        non_fail_rate = 1.0 - non_succ
        fail_enrich = (non_fail_rate / gold_fail_rate) if (n_non > 0 and gold_fail_rate > 1e-9) else 1.0
        non_fail_caught = int(np.sum((y == 0) & non_mask))
        return {
            "threshold": float(thr),
            "episodes_total": n_total,
            "gold_episodes": n_gold,
            "non_gold_episodes": n_non,
            "gold_pct": round(100.0 * n_gold / n_total, 2),
            "overall_success_rate": round(100.0 * overall_succ, 2),
            "gold_success_rate": round(100.0 * gold_succ, 2),
            "non_gold_success_rate": round(100.0 * non_succ, 2),
            "success_lift_pp": round(100.0 * (gold_succ - non_succ), 2),
            "failure_enrichment_ratio": round(fail_enrich, 2),
            "total_failures": total_fail,
            "non_gold_failures_caught": non_fail_caught,
            "failure_capture_recall_pct": round(100.0 * non_fail_caught / max(total_fail, 1), 2),
            "non_gold_failure_precision_pct": round(100.0 * non_fail_caught / max(n_non, 1), 2) if n_non > 0 else 0.0,
        }

    current = _eval_threshold(gold_threshold)
    curve_thresholds = sorted({65.0, 70.0, 72.0, 75.0, 78.0, 80.0, 82.0, 84.0, 85.0, 87.0, 88.0, 90.0, 92.0, float(gold_threshold)})
    current["threshold_curve"] = pd.DataFrame([_eval_threshold(thr) for thr in curve_thresholds])
    return current


@st.cache_data(show_spinner=False)
def load_stage5_assets(repo_root_str: str) -> dict[str, Any]:
    """Load all Stage 5 extension CSVs, JSONs, compact DROID sub-scores, and 300 DPI figures."""
    paths = DashboardPaths(repo_root=Path(repo_root_str))
    s5_dir = paths.outputs_dir / "stage5_extensions"
    fig_dir = paths.outputs_dir / "figures" / "stage5_extensions"

    subscores_path = s5_dir / "droid_subscores_compact.csv.gz"
    subscores_df = pd.read_csv(subscores_path) if subscores_path.exists() else pd.DataFrame()

    figures: list[tuple[str, Path]] = []
    if fig_dir.exists():
        ordered_figs = [
            ("stage5_partition_optimization.png", "Stage 5 · 小文件治理与布局优化 / Small-File & Layout Optimization"),
            ("stage5_partition_total_cost.png", "Stage 5 · 存储布局全成本与回本分析 / Storage Total-Cost & Break-Even"),
            ("stage5_udf_and_aqe.png", "Stage 5 · 原生 SQL vs UDF 与 AQE 倾斜优化 / Native SQL vs UDF & AQE"),
            ("stage5_mllib_ablation.png", "Stage 5 · 跨数据集聚类消融与 DROID 2×2 分类 / MLlib Clustering & 2×2 Ablation"),
            ("stage5_early_warning.png", "Stage 5 · 半程失败预警与 Task-0 去混杂检验 / Mid-Episode Early Warning & Task-0 Unconfounded Check"),
            ("stage5_weight_sensitivity.png", "Stage 5 · 质量评分权重与阈值敏感性 / Weight & Threshold Sensitivity"),
            ("stage5_vla_libero_comparison.png", "Stage 5 · VLA 第七套数据接入与仿真-真机对照 / LIBERO-Plus Sim-vs-Real Audit"),
            ("stage5_streaming_saturation_watermark.png", "Stage 5 · 流式吞吐拐点与水印语义验证 / Streaming Saturation & Watermark"),
            ("stage5_streaming_sustained.png", "Stage 5 · 长时稳态流式延迟漂移与 P95/P99 / Sustained Streaming P50/P95/P99"),
        ]
        seen = set()
        for fname, label in ordered_figs:
            fp = fig_dir / fname
            if fp.exists():
                figures.append((label, fp))
                seen.add(fname)
        for extra in sorted(fig_dir.glob("*.png")):
            if extra.name not in seen:
                figures.append((extra.stem.replace("_", " ").title(), extra))

    return {
        "subscores": subscores_df,
        "reconciliation": load_json_safe(s5_dir / "gold_reconciliation.json"),
        "partition_opt": load_csv_safe(s5_dir / "partition_optimization_summary.csv"),
        "partition_tc": load_csv_safe(s5_dir / "partition_total_cost_summary.csv"),
        "partition_be": load_json_safe(s5_dir / "partition_total_cost_breakeven.json"),
        "udf": load_csv_safe(s5_dir / "udf_comparison_summary.csv"),
        "aqe": load_csv_safe(s5_dir / "aqe_skew_summary.csv"),
        "kmeans_ablation": load_csv_safe(s5_dir / "kmeans_normalization_ablation.csv"),
        "droid_ablation": load_csv_safe(s5_dir / "droid_model_ablation.csv"),
        "factor_attr": load_json_safe(s5_dir / "droid_factor_attribution.json"),
        "early_warning": load_csv_safe(s5_dir / "droid_early_warning_and_task_split.csv"),
        "vla_quality": load_csv_safe(s5_dir / "vla_quality_comparison.csv"),
        "vla_kinematics": load_csv_safe(s5_dir / "vla_sim_vs_real_kinematics.csv"),
        "vla_report": load_json_safe(s5_dir / "vla_libero_plus_report.json"),
        "stream_sat": load_csv_safe(s5_dir / "streaming_saturation_summary.csv"),
        "stream_wm": load_csv_safe(s5_dir / "streaming_watermark_verification.csv"),
        "stream_sus_summary": load_csv_safe(s5_dir / "streaming_sustained_summary.csv"),
        "stream_sus_batches": load_csv_safe(s5_dir / "streaming_sustained_batches.csv"),
        "figures": figures,
    }


def _render_what_if_simulator(assets: dict[str, Any], t: Translator) -> None:
    st.markdown(
        t(
            "### 1. DROID 质量评分交互式调权与阈值模拟器（15,741 条真实成败标签）",
            "### 1. Interactive DROID Weight & Gold Threshold Simulator (15,741 Labeled Episodes)",
        )
    )
    subscores = assets["subscores"]
    recon = assets["reconciliation"]

    if subscores.empty:
        st.info(
            t(
                "未找到 `outputs/stage5_extensions/droid_subscores_compact.csv.gz`，请先运行 `job5_mllib_advanced.py` 生成离线子评分表。",
                "Compact sub-score table `outputs/stage5_extensions/droid_subscores_compact.csv.gz` not found. Run `job5_mllib_advanced.py` to enable live What-If simulation.",
            )
        )
        return

    preset_labels = {
        "default_baseline": t("默认基准 (35 / 30 / 20 / 15)", "Default Baseline (35 / 30 / 20 / 15)"),
        "active_dominant": t("侧重活跃度 (20 / 55 / 15 / 10)", "Active-Focused (20 / 55 / 15 / 10)"),
        "uniform_equal": t("四项均权 (25 / 25 / 25 / 25)", "Uniform Equal (25 / 25 / 25 / 25)"),
        "kinematics_30_70": t("纯运动学 (30 / 70 / 0 / 0)", "Kinematics Only (30 / 70 / 0 / 0)"),
    }
    p_col, thr_col = st.columns([1.4, 1.0])
    with p_col:
        preset_key = st.selectbox(
            t("快速预设权重方案", "Weight Preset"),
            options=list(WEIGHT_PRESETS.keys()),
            format_func=lambda k: preset_labels.get(k, k),
            key="s5_weight_preset",
        )
    base_w = WEIGHT_PRESETS[preset_key]
    with thr_col:
        gold_thr = st.slider(
            t("Gold 质量门槛（分）", "Gold Score Threshold"),
            min_value=65.0,
            max_value=92.0,
            value=80.0,
            step=1.0,
            key="s5_gold_threshold",
        )

    w1, w2, w3, w4 = st.columns(4)
    raw_ws = w1.slider(t("平滑度权重", "Smoothness Weight"), 0.0, 1.0, float(base_w[0]), 0.05, key=f"s5_ws_{preset_key}")
    raw_wa = w2.slider(t("活跃度权重", "Activity Weight"), 0.0, 1.0, float(base_w[1]), 0.05, key=f"s5_wa_{preset_key}")
    raw_wi = w3.slider(t("完整性权重", "Integrity Weight"), 0.0, 1.0, float(base_w[2]), 0.05, key=f"s5_wi_{preset_key}")
    raw_wd = w4.slider(t("时长合理性权重", "Duration Weight"), 0.0, 1.0, float(base_w[3]), 0.05, key=f"s5_wd_{preset_key}")

    norm_w = normalize_weights(raw_ws, raw_wa, raw_wi, raw_wd)
    st.caption(
        t(
            f"当前归一化权重：平滑度 **{norm_w[0]:.2f}** · 活跃度 **{norm_w[1]:.2f}** · 完整性 **{norm_w[2]:.2f}** · 时长 **{norm_w[3]:.2f}**（严格按 Spark Job 2 两位小数四舍五入后判定门槛）。",
            f"Normalized weights: Smooth **{norm_w[0]:.2f}** · Active **{norm_w[1]:.2f}** · Integrity **{norm_w[2]:.2f}** · Duration **{norm_w[3]:.2f}** (using exact Spark Job 2 2-decimal rounding).",
        )
    )

    res = compute_what_if_metrics(subscores, norm_w, gold_threshold=gold_thr)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(t("保留 Gold 轨迹", "Retained Gold"), f"{res['gold_episodes']:,}", f"{res['gold_pct']:.2f}%")
    k2.metric(
        t("Gold 组成功率", "Gold Success Rate"),
        f"{res['gold_success_rate']:.2f}%",
        f"+{res['success_lift_pp']:.2f} pp vs " + t("非 Gold", "Non-Gold"),
    )
    k3.metric(t("非 Gold 组成功率", "Non-Gold Success"), f"{res['non_gold_success_rate']:.2f}%")
    k4.metric(t("失败富集倍数", "Failure Enrichment"), f"{res['failure_enrichment_ratio']:.2f}×")
    k5.metric(
        t("人工复核 / 找回失败", "Review / Failures Caught"),
        f"{res['non_gold_episodes']:,} / {res['non_gold_failures_caught']:,}",
        t(f"召回 {res['failure_capture_recall_pct']:.1f}%", f"Recall {res['failure_capture_recall_pct']:.1f}%"),
    )

    if recon:
        cat_cnt = recon.get("catalog_gold_count")
        rnd_cnt = recon.get("rounded_2dp_gold_count")
        mismatch = recon.get("tier_mismatch_count_after_rounding")
        b_eps = recon.get("rounding_boundary_episodes") or []
        ep_note = (
            f"（边界轨迹 #{b_eps[0]['episode_index']}：原始加权 {b_eps[0]['raw_weighted_score']:.4f} → 四舍五入 {b_eps[0]['job2_rounded_score']:.2f}）"
            if b_eps and t.zh
            else (
                f" (boundary episode #{b_eps[0]['episode_index']}: raw {b_eps[0]['raw_weighted_score']:.4f} -> rounded {b_eps[0]['job2_rounded_score']:.2f})"
                if b_eps
                else ""
            )
        )
        if cat_cnt is not None and mismatch == 0:
            st.success(
                t(
                    f"**口径精准核验通过**：32 分区复算 + 两位小数舍入对齐后，默认配置下 DROID Gold 计数为 **{rnd_cnt:,} / {recon.get('episodes_total', 15741):,}**，与原看板目录（{cat_cnt:,}）偏差 **0 条**{ep_note}。",
                    f"**Exact Catalog Reconciliation Verified**: With 32 shuffle partitions and Job 2 2-decimal rounding, default DROID Gold count is **{rnd_cnt:,} / {recon.get('episodes_total', 15741):,}**, matching the baseline catalog ({cat_cnt:,}) with **0 mismatches**{ep_note}.",
                )
            )

    curve = res["threshold_curve"]
    if not curve.empty:
        c_left, c_right = st.columns(2)
        with c_left:
            fig_thr = make_subplots(specs=[[{"secondary_y": True}]])
            fig_thr.add_trace(
                go.Scatter(
                    x=curve["threshold"],
                    y=curve["gold_success_rate"],
                    mode="lines+markers",
                    name=t("Gold 成功率 (%)", "Gold Success (%)"),
                    line={"color": "#16a34a", "width": 2.5},
                ),
                secondary_y=False,
            )
            fig_thr.add_trace(
                go.Scatter(
                    x=curve["threshold"],
                    y=curve["non_gold_success_rate"],
                    mode="lines+markers",
                    name=t("非 Gold 成功率 (%)", "Non-Gold Success (%)"),
                    line={"color": "#dc2626", "width": 2.5},
                ),
                secondary_y=False,
            )
            fig_thr.add_trace(
                go.Scatter(
                    x=curve["threshold"],
                    y=curve["gold_pct"],
                    mode="lines+markers",
                    name=t("Gold 保留率 (%)", "Gold Retention (%)"),
                    line={"color": "#2563eb", "width": 2.0, "dash": "dash"},
                ),
                secondary_y=True,
            )
            fig_thr.add_vline(x=gold_thr, line_dash="dot", line_color="#334155")
            fig_thr.update_layout(
                title=t("当前权重下的门槛权衡曲线", "Threshold Trade-Off Under Custom Weights"),
                height=350,
                xaxis_title=t("Gold 门槛分", "Gold Threshold"),
                legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0},
            )
            fig_thr.update_yaxes(title_text=t("任务成功率 (%)", "Task Success Rate (%)"), secondary_y=False)
            fig_thr.update_yaxes(title_text=t("保留比例 (%)", "Retention (%)"), secondary_y=True)
            st.plotly_chart(fig_thr, width="stretch")

        with c_right:
            fig_rev = go.Figure()
            fig_rev.add_trace(
                go.Scatter(
                    x=curve["non_gold_episodes"],
                    y=curve["non_gold_failures_caught"],
                    mode="lines+markers",
                    name=t("不同门槛对应工作量", "Operating Curve"),
                    text=[f"Thr {thr:.0f} | Rec {r:.1f}%" for thr, r in zip(curve["threshold"], curve["failure_capture_recall_pct"])],
                    hovertemplate=t(
                        "复核条数 %{x:,}<br>找回失败 %{y:,}<br>%{text}<extra></extra>",
                        "Review count: %{x:,}<br>Failures caught: %{y:,}<br>%{text}<extra></extra>",
                    ),
                    line={"color": "#0ea5e9", "width": 2.5},
                )
            )
            fig_rev.add_trace(
                go.Scatter(
                    x=[res["non_gold_episodes"]],
                    y=[res["non_gold_failures_caught"]],
                    mode="markers+text",
                    name=t(f"当前门槛 ({gold_thr:.0f})", f"Current ({gold_thr:.0f})"),
                    text=[f"{gold_thr:.0f}"],
                    textposition="top center",
                    marker={"size": 12, "color": "#dc2626", "symbol": "star"},
                )
            )
            fig_rev.update_layout(
                title=t("人工复核工作量 vs 找回失败示范数", "Manual Review Workload vs Failures Caught"),
                height=350,
                xaxis_title=t("需人工复核的非 Gold 轨迹数", "Non-Gold Episodes to Review"),
                yaxis_title=t("找回的真实失败轨迹数", "Real Failures Captured"),
                legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0},
            )
            st.plotly_chart(fig_rev, width="stretch")


def _render_engineering_details(assets: dict[str, Any], t: Translator) -> None:
    st.markdown(
        t(
            "### 2. Stage 5 四大方向实测与深度验证",
            "### 2. Stage 5 Four-Direction Experimental Validation",
        )
    )

    # A. Storage Total Cost + UDF/AQE
    with st.expander(
        t("A. 存储布局全成本与回本分析 · 原生 SQL vs UDF · AQE 倾斜优化", "A. Storage Total-Cost & Break-Even · Native SQL vs UDF · AQE"),
        expanded=True,
    ):
        tc_df = assets["partition_tc"]
        be_json = assets["partition_be"]
        if not tc_df.empty:
            c1, c2 = st.columns(2)
            with c1:
                fig_tc = px.bar(
                    tc_df,
                    x="layout",
                    y=["write_s_mean", "point_query_s_mean", "full_scan_s_mean"],
                    barmode="group",
                    title=t("100 万帧布局全成本对比（写入 / 单任务点查 / 跨任务全扫）", "1M-Frame Layout Cost (Write / Point Query / Full Scan)"),
                )
                fig_tc.update_layout(height=320, xaxis_title="", yaxis_title=t("耗时 (秒)", "Elapsed (s)"))
                st.plotly_chart(fig_tc, width="stretch")
            with c2:
                show_tc = tc_df[
                    [
                        c
                        for c in (
                            "layout",
                            "files_on_disk_mean",
                            "write_s_mean",
                            "point_query_s_mean",
                            "full_scan_s_mean",
                        )
                        if c in tc_df.columns
                    ]
                ]
                st.dataframe(show_tc, width="stretch", hide_index=True)
                if be_json and "breakeven_point_query" in be_json:
                    be_b = be_json["breakeven_point_query"].get("bucket16_vs_hive", {})
                    be_f = be_json["breakeven_point_query"].get("bucket16_vs_flat", {})
                    st.caption(
                        t(
                            f"回本结论：分桶 16 相对细分 Hive 布局状态为 `{be_b.get('status')}`（Δ写入 {be_b.get('delta_write_s', 0):+.2f}s，单次点查节省 {be_b.get('per_query_saving_s', 0):.3f}s）；相对平铺排序状态为 `{be_f.get('status')}`（Δ写入 {be_f.get('delta_write_s', 0):+.2f}s）。",
                            f"Break-even: Bucket16 vs Hive status=`{be_b.get('status')}` (Δwrite {be_b.get('delta_write_s', 0):+.2f}s, point saving {be_b.get('per_query_saving_s', 0):.3f}s/q); vs Flat status=`{be_f.get('status')}` (Δwrite {be_f.get('delta_write_s', 0):+.2f}s).",
                        )
                    )
        u_col, a_col = st.columns(2)
        with u_col:
            if not assets["udf"].empty:
                st.markdown(t("**原生 Spark SQL vs UDF（50 万帧）**", "**Native Spark SQL vs UDFs (500k Frames)**"))
                st.dataframe(
                    assets["udf"][[c for c in ("engine", "elapsed_s_mean", "elapsed_s_sd", "frames_per_s_mean") if c in assets["udf"].columns]],
                    width="stretch",
                    hide_index=True,
                )
        with a_col:
            if not assets["aqe"].empty:
                st.markdown(t("**AQE 78× 跨数据集倾斜优化（226 万帧）**", "**AQE 78× Dataset Skew Optimization (2.26M Frames)**"))
                st.dataframe(
                    assets["aqe"][[c for c in ("mode", "elapsed_s_mean", "elapsed_s_sd", "aqe_coalesced_partitions_mean") if c in assets["aqe"].columns]],
                    width="stretch",
                    hide_index=True,
                )

    # B. MLlib 2x2 Ablation + Early Warning + Unseen Task + K-Means Z-Score
    with st.expander(
        t("B. DROID 2×2 单因子消融 · 半程失败预警 · Task-0 去混杂校验 · Z-Score 聚类", "B. DROID 2×2 Ablation · Early Warning · Task-0 Unconfounded Check · Z-Score K-Means"),
        expanded=True,
    ):
        ab_df = assets["droid_ablation"]
        ew_df = assets["early_warning"]
        if not ab_df.empty:
            fig_ab = px.bar(
                ab_df,
                x="model_config",
                y=["auc_roc", "macro_f1", "failure_recall", "failure_precision"],
                barmode="group",
                title=t("DROID 15,741 条轨迹零泄漏严格对照（8维 vs 16维 × 不加权 vs 训练集加权）", "DROID Zero-Leakage 2×2 Factor Ablation (8 vs 16 Features × Unweighted vs Weighted)"),
            )
            fig_ab.update_yaxes(range=[0.0, 1.05])
            fig_ab.update_layout(height=350, xaxis_title="", yaxis_title=t("指标值", "Score"))
            st.plotly_chart(fig_ab, width="stretch")

        if not ew_df.empty:
            e1, e2 = st.columns([1.2, 1.0])
            with e1:
                strat_ew = ew_df[ew_df["split_protocol"] == "stratified_episode"].copy()
                if not strat_ew.empty:
                    strat_ew["prefix_pct"] = (strat_ew["prefix_ratio"] * 100).round(0).astype(int).astype(str) + "%"
                    fig_ew = px.line(
                        strat_ew,
                        x="prefix_pct",
                        y="auc_roc",
                        color="model_config",
                        markers=True,
                        title=t("机械臂轨迹中途预警能力（仅用前 25% / 50% / 75% / 100% 帧）", "Mid-Episode Early Warning ROC-AUC (First 25% -> 100% Frames)"),
                    )
                    fig_ew.update_yaxes(range=[0.6, 0.95])
                    fig_ew.update_layout(height=320, xaxis_title=t("已观测轨迹前缀比例", "Observed Trajectory Prefix"), yaxis_title="ROC-AUC")
                    st.plotly_chart(fig_ew, width="stretch")
            with e2:
                st.markdown(t("**半程预警与 Task-0 去混杂检验明细**", "**Early-Warning & Task-0 Unconfounded Check Metrics**"))
                st.dataframe(
                    ew_df[
                        [
                            c
                            for c in (
                                "split_protocol",
                                "prefix_ratio",
                                "model_config",
                                "auc_roc",
                                "macro_f1",
                                "failure_recall",
                                "failure_precision",
                            )
                            if c in ew_df.columns
                        ]
                    ],
                    width="stretch",
                    hide_index=True,
                )

    # C. VLA LIBERO-Plus Onboarding
    with st.expander(
        t("C. VLA 第 7 套数据即插即用接入（LIBERO-Plus 仿真 vs DROID 真机）", "C. VLA 7th-Dataset Onboarding (LIBERO-Plus Sim vs DROID Real)"),
        expanded=False,
    ):
        vla_rep = assets["vla_report"]
        vla_kin = assets["vla_kinematics"]
        if vla_rep:
            vc1, vc2, vc3, vc4 = st.columns(4)
            vc1.metric(t("新增帧数", "Added Frames"), f"{int(vla_rep.get('frames_processed', 2238036)):,}")
            vc2.metric(t("新增轨迹数", "Added Episodes"), f"{int(vla_rep.get('episodes_scored', 14347)):,}")
            vc3.metric(t("核心代码修改量", "Core Code Edits"), "0 " + t("行", "lines"))
            vc4.metric(t("前七套数据总帧数", "Frames across datasets 1–7"), f"{vla_rep['expanded_platform_totals']['total_frames']:,}")
        if not vla_kin.empty:
            st.dataframe(vla_kin, width="stretch", hide_index=True)

    # D. Sustained Streaming & Watermark
    with st.expander(
        t("D. 长时稳态流式压测（P50 / P95 / P99 延迟漂移）与水印语义", "D. Sustained Streaming Stability (P50/P95/P99 Drift) & Watermark Semantics"),
        expanded=False,
    ):
        sus_sum = assets["stream_sus_summary"]
        sus_bat = assets["stream_sus_batches"]
        if not sus_sum.empty:
            st.dataframe(
                sus_sum[
                    [
                        c
                        for c in (
                            "target_rows_per_s",
                            "publish_duration_s",
                            "consumed_rows",
                            "d2c_p50_ms",
                            "d2c_p95_ms",
                            "d2c_p99_ms",
                            "latency_drift_ratio",
                            "peak_backlog_files",
                            "drain_s",
                            "peak_state_rows",
                        )
                        if c in sus_sum.columns
                    ]
                ],
                width="stretch",
                hide_index=True,
            )
        if not sus_bat.empty:
            sb1, sb2 = st.columns(2)
            with sb1:
                fig_lat = px.line(
                    sus_bat,
                    x="elapsed_from_start_s",
                    y="delivery_to_completion_ms",
                    color=sus_bat["target_rows_per_s"].astype(str),
                    title=t("长时回放端到端延迟时间曲线 (ms)", "Sustained Delivery-to-Completion Latency Over Time (ms)"),
                )
                fig_lat.update_layout(height=320, xaxis_title=t("运行时间 (秒)", "Elapsed (s)"), yaxis_title=t("延迟 (ms)", "Latency (ms)"), legend_title=t("速率 (行/s)", "Rate (rows/s)"))
                st.plotly_chart(fig_lat, width="stretch")
            with sb2:
                fig_bl = px.line(
                    sus_bat,
                    x="elapsed_from_start_s",
                    y="backlog_files_at_completion",
                    color=sus_bat["target_rows_per_s"].astype(str),
                    title=t("长时回放微批积压文件数变化", "Pending Backlog Files Over Sustained Run"),
                )
                fig_bl.update_layout(height=320, xaxis_title=t("运行时间 (秒)", "Elapsed (s)"), yaxis_title=t("积压文件数", "Pending Files"), legend_title=t("速率 (行/s)", "Rate (rows/s)"))
                st.plotly_chart(fig_bl, width="stretch")
        if not assets["stream_wm"].empty:
            st.markdown(t("**事件时间水印精确验收（2s / 5s / 10s）**", "**Event-Time Watermark Verification (2s / 5s / 10s)**"))
            st.dataframe(assets["stream_wm"], width="stretch", hide_index=True)


def render_tab6_stage5(repo_root: Path, t: Translator) -> None:
    st.subheader(
        t(
            "Stage 5 工程优化闭环、消融实验与交互式调权验证",
            "Stage 5 Optimization Loop, Ablation Validation & Interactive Weight Tuning",
        )
    )
    st.info(
        t(
            "本页独立展示针对初版局限开展的 Stage 5 改进验证与第 7 套数据扩展；第 1–5 页严格保留六套基线（5,517,057 帧 / 21,679 条轨迹）口径不变。",
            "This page showcases Stage 5 engineering optimizations, ablations, and the 7th-dataset VLA extension without altering the 6-dataset baseline (5,517,057 frames / 21,679 episodes) on Pages 1–5.",
        )
    )

    assets = load_stage5_assets(str(repo_root))
    _render_what_if_simulator(assets, t)
    st.divider()
    _render_engineering_details(assets, t)

    figures = assets["figures"]
    if figures:
        st.divider()
        st.markdown(t("### 3. Stage 5 高清实验插图（300 DPI）", "### 3. Stage 5 Publication-Ready Figures (300 DPI)"))
        cols = st.columns(2)
        for idx, (label, img_path) in enumerate(figures):
            zh_lbl, en_lbl = label.split(" / ", 1) if " / " in label else (label, label)
            with cols[idx % 2], st.expander(t(zh_lbl, en_lbl), expanded=(idx < 2)):
                st.image(str(img_path), width="stretch")
