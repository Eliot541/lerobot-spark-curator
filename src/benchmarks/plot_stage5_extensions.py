"""Render publication-ready 300 DPI PNG and vector PDF figures for Stage 5 extensions."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ("#256C96", "#A85D22", "#2A7963", "#78638F", "#C44E52", "#59768B")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _save(fig, out_dir: Path, name: str, title: str) -> None:
    fig.suptitle(title, fontsize=14, fontweight="bold")
    for suffix in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_partition_optimization(root: Path, out: Path) -> None:
    rows = _read_csv(root / "partition_optimization_summary.csv")
    order = [
        "hive_dataset_task",
        "flat_sorted",
        "opt_coarse_dataset_sorted",
        "opt_dataset_task_bucket16",
    ]
    labels_map = {
        "hive_dataset_task": "Hive Over-Part.\n(dataset, task)",
        "flat_sorted": "Flat Sorted\n(16 files)",
        "opt_coarse_dataset_sorted": "Opt A: Coarse\nRangeSort",
        "opt_dataset_task_bucket16": "Opt B: Bucket\n(task % 16)",
    }
    by_layout = {r["layout"]: r for r in rows}
    ordered = [by_layout[k] for k in order if k in by_layout]
    labels = [labels_map.get(r["layout"], r["layout"]) for r in ordered]
    colors = [COLORS[4], COLORS[5], COLORS[0], COLORS[2]]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5), layout="constrained")

    # Panel 1: End-to-end query latency
    q_mean = [float(r["query_s_mean"]) for r in ordered]
    q_sd = [float(r["query_s_sd"]) for r in ordered]
    bars = axes[0].bar(labels, q_mean, yerr=q_sd, capsize=3, color=colors[: len(ordered)])
    axes[0].set_ylabel("Filtered query latency (s)")
    axes[0].set_title("End-to-End Query Time")
    axes[0].set_ylim(0, max(m + s for m, s in zip(q_mean, q_sd)) * 1.18)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].set_axisbelow(True)
    for bar, val, sd in zip(bars, q_mean, q_sd):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + sd + max(q_mean) * 0.03, f"{val:.3f}s",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel 2: Files on disk (log scale to show 2,336 -> <=32 reduction)
    files = [float(r["files_on_disk_mean"]) for r in ordered]
    bars2 = axes[1].bar(labels, files, color=colors[: len(ordered)])
    axes[1].set_yscale("log")
    axes[1].set_ylim(10, max(files) * 2.5)
    axes[1].set_ylabel("Parquet files on disk (log scale)")
    axes[1].set_title("Small-File Footprint Reduction")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].set_axisbelow(True)
    for bar, val in zip(bars2, files):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val * 1.18, f"{int(val):,}",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel 3: Scan bytes read (MiB)
    mib = [float(r["scan_file_bytes_mean"]) / (1024 * 1024) for r in ordered]
    bars3 = axes[2].bar(labels, mib, color=colors[: len(ordered)])
    axes[2].set_ylim(0, max(mib) * 1.18)
    axes[2].set_ylabel("Selected scan file bytes (MiB)")
    axes[2].set_title("Scan Pruning Efficiency")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].set_axisbelow(True)
    for bar, val in zip(bars3, mib):
        axes[2].text(bar.get_x() + bar.get_width() / 2, val + max(mib) * 0.03, f"{val:.1f} MiB",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    for ax in axes:
        ax.tick_params(axis="x", labelsize=8)

    _save(fig, out, "stage5_partition_optimization", "Small-File Mitigation & Parquet Layout Optimization (1M Real Silver Frames)")


def plot_udf_and_aqe(root: Path, out: Path) -> None:
    udf_rows = _read_csv(root / "udf_comparison_summary.csv")
    aqe_rows = _read_csv(root / "aqe_skew_summary.csv")

    udf_order = ["native_spark_sql", "pandas_arrow_udf", "python_row_udf"]
    udf_labels = {
        "native_spark_sql": "Native Spark SQL\n(Catalyst/Tungsten)",
        "pandas_arrow_udf": "Pandas Arrow\nVectorized UDF",
        "python_row_udf": "Python Row UDF\n(JVM-Python SerDe)",
    }
    by_eng = {r["engine"]: r for r in udf_rows}
    u_ord = [by_eng[k] for k in udf_order if k in by_eng]

    aqe_order = ["aqe_off", "aqe_on_coalesce_skew", "aqe_on_full"]
    aqe_labels = {
        "aqe_off": "AQE Off\n(200 parts)",
        "aqe_on_coalesce_skew": "AQE On\n(Coalesce+Skew)",
        "aqe_on_full": "AQE On\n(Full Dynamic)",
    }
    by_aqe = {r["mode"]: r for r in aqe_rows}
    a_ord = [by_aqe[k] for k in aqe_order if k in by_aqe]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), layout="constrained")

    # Panel 1: UDF wall time
    u_t = [float(r["elapsed_s_mean"]) for r in u_ord]
    u_sd = [float(r["elapsed_s_sd"]) for r in u_ord]
    u_bars = axes[0].bar([udf_labels[r["engine"]] for r in u_ord], u_t, yerr=u_sd, capsize=3,
                         color=[COLORS[2], COLORS[0], COLORS[4]][: len(u_ord)])
    axes[0].set_ylabel("Execution time (s)")
    axes[0].set_title("Native Spark SQL vs UDFs")
    axes[0].set_ylim(0, max(m + s for m, s in zip(u_t, u_sd)) * 1.18)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].set_axisbelow(True)
    for bar, val, sd in zip(u_bars, u_t, u_sd):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + sd + max(u_t) * 0.03, f"{val:.2f}s",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel 2: Throughput (k frames/s)
    kfps = [float(r["frames_per_s_mean"]) / 1000.0 for r in u_ord]
    kfps_sd = [float(r["frames_per_s_sd"]) / 1000.0 for r in u_ord]
    s_bars = axes[1].bar([udf_labels[r["engine"]] for r in u_ord], kfps, yerr=kfps_sd, capsize=3,
                         color=[COLORS[2], COLORS[0], COLORS[4]][: len(u_ord)])
    axes[1].set_ylabel("Throughput (k frames / s)")
    axes[1].set_title("Per-Engine Processing Throughput")
    axes[1].set_ylim(0, max(m + s for m, s in zip(kfps, kfps_sd)) * 1.18)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].set_axisbelow(True)
    for bar, val, sd in zip(s_bars, kfps, kfps_sd):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + sd + max(kfps) * 0.03, f"{val:.0f}k/s",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel 3: AQE Skewed Join & Rollup Latency
    a_t = [float(r["elapsed_s_mean"]) for r in a_ord]
    a_sd = [float(r["elapsed_s_sd"]) for r in a_ord]
    a_bars = axes[2].bar([aqe_labels.get(r["mode"], r["mode"]) for r in a_ord], a_t, yerr=a_sd, capsize=3,
                         color=[COLORS[1], COLORS[0], COLORS[2]][: len(a_ord)])
    axes[2].set_ylabel("Skewed join + rollup time (s)")
    axes[2].set_title("AQE under Cross-Dataset Skew")
    axes[2].set_ylim(0, max(m + s for m, s in zip(a_t, a_sd)) * 1.18)
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].set_axisbelow(True)
    for bar, val, sd in zip(a_bars, a_t, a_sd):
        axes[2].text(bar.get_x() + bar.get_width() / 2, val + sd + max(a_t) * 0.03, f"{val:.2f}s",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    for ax in axes:
        ax.tick_params(axis="x", labelsize=8)

    _save(fig, out, "stage5_udf_and_aqe", "Catalyst Native SQL vs UDFs & Adaptive Query Execution (AQE) Benchmarks")


def plot_mllib_ablation(root: Path, out: Path) -> None:
    report = json.loads((root / "mllib_advanced_report.json").read_text(encoding="utf-8"))
    km_rows = report["kmeans_normalization_ablation"]
    m_rows = report["droid_model_ablation"]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), layout="constrained")

    # Panel 1: K-Means Dataset-Cluster NMI (Global vs Per-Dataset Z-Score)
    ks = sorted({int(r["k"]) for r in km_rows})
    for mode, label, color in (
        ("global_log_zscore", "Global Scaling (Job 3 baseline)", COLORS[4]),
        ("per_dataset_log_zscore", "Per-Dataset Z-Score (Scale-invariant)", COLORS[2]),
    ):
        sub = {int(r["k"]): r for r in km_rows if r["scaling_mode"] == mode}
        axes[0].plot(ks, [sub[k]["nmi_cluster_dataset"] for k in ks], marker="o", linewidth=2, color=color, label=label)
    axes[0].set_xlabel("Number of Clusters (K)")
    axes[0].set_ylabel("NMI(cluster, dataset_name)  ↓ better mixing")
    axes[0].set_title("Cross-Robot Scale Bias Elimination")
    axes[0].set_xticks(ks)
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)

    # Panel 2: DROID Model Ablation (AUC-ROC, Macro-F1, Failure-Recall)
    m_labels = {
        "LR_base8": "LR\n(8 feat)",
        "RF_base8": "RF\n(8 feat)",
        "GBT_base8": "GBT\n(8 feat)",
        "RF_feat16_weighted": "RF+W\n(16 feat)",
        "GBT_feat16_weighted_cv": "GBT+W+CV\n(16 feat)",
    }
    x = np.arange(len(m_rows))
    w = 0.25
    aucs = [float(r["auc_roc"]) for r in m_rows]
    f1s = [float(r["macro_f1"]) for r in m_rows]
    frec = [float(r["failure_recall"]) for r in m_rows]
    axes[1].bar(x - w, aucs, width=w, label="AUC-ROC", color=COLORS[0])
    axes[1].bar(x, f1s, width=w, label="Macro-F1", color=COLORS[2])
    axes[1].bar(x + w, frec, width=w, label="Failure Recall", color=COLORS[1])
    axes[1].set_xticks(x, [m_labels.get(r["model_config"], r["model_config"]) for r in m_rows], fontsize=8)
    axes[1].set_ylim(0, 1.15)
    axes[1].set_ylabel("Score")
    axes[1].set_title("DROID Success Prediction Ablation")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].set_axisbelow(True)
    axes[1].legend(frameon=False, fontsize=8, loc="upper center", ncol=3)

    # Panel 3: Top-10 Feature Importances of best GBT_feat16_weighted_cv
    best_model = next(r for r in m_rows if r["model_config"] == "GBT_feat16_weighted_cv")
    imps = sorted(best_model["feature_importances"].items(), key=lambda kv: kv[1], reverse=True)[:10]
    imps.reverse()
    new_set = {
        "net_displacement", "straightness_ratio", "z_span", "p95_speed",
        "speed_cv", "jerk_peak_ratio", "gripper_toggle_count", "gripper_range",
    }
    f_names = [k for k, _ in imps]
    f_vals = [v for _, v in imps]
    f_colors = [COLORS[2] if k in new_set else COLORS[5] for k in f_names]
    axes[2].barh(f_names, f_vals, color=f_colors)
    axes[2].set_xlabel("Feature Importance (Green = New Stage 5 Feature)")
    axes[2].set_title("Top-10 Features (GBT+16+CV)")
    axes[2].grid(axis="x", alpha=0.25)
    axes[2].set_axisbelow(True)
    axes[2].tick_params(axis="y", labelsize=8)

    _save(fig, out, "stage5_mllib_ablation", "MLlib Scale-Invariant Clustering & Enhanced DROID Success Modeling (15,741 Episodes)")


def plot_weight_sensitivity(root: Path, out: Path) -> None:
    w_rows = _read_csv(root / "weight_sensitivity.csv")
    t_rows = _read_csv(root / "threshold_sensitivity.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), layout="constrained")

    # Panel 1: Weight Perturbation Sensitivity (AUC-ROC vs Success Lift)
    names = [r["config_name"] for r in w_rows]
    aucs = [float(r["score_auc_roc"]) for r in w_rows]
    lifts = [float(r["success_lift_pp"]) for r in w_rows]
    y_pos = np.arange(len(names))
    bar_colors = [COLORS[2] if n == "default_baseline" else COLORS[0] for n in names]
    axes[0].barh(y_pos, lifts, color=bar_colors)
    axes[0].set_yticks(y_pos, names, fontsize=7.5)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Gold vs Non-Gold Success Lift (percentage points)")
    axes[0].set_title("Weight Simplex Perturbation Sensitivity (Gold ≥ 80)")
    axes[0].grid(axis="x", alpha=0.25)
    axes[0].set_axisbelow(True)
    for idx, (lift, auc) in enumerate(zip(lifts, aucs)):
        axes[0].text(lift + 0.4, idx, f"+{lift:.1f}pp (AUC {auc:.3f})", va="center", fontsize=7)
    axes[0].set_xlim(0, max(lifts) * 1.38 if max(lifts) > 0 else 10)

    # Panel 2: Threshold Trade-off Curve (Gold Retention % vs Gold Success Rate & Failure Enrichment)
    thrs = [float(r["gold_threshold"]) for r in t_rows]
    gold_pct = [float(r["gold_pct"]) for r in t_rows]
    gold_succ = [float(r["gold_success_rate"]) for r in t_rows]
    non_succ = [float(r["non_gold_success_rate"]) for r in t_rows]

    ax2 = axes[1]
    ax2_r = ax2.twinx()
    l1 = ax2.plot(thrs, gold_succ, marker="o", linewidth=2, color=COLORS[2], label="Gold Success Rate (%)")
    l2 = ax2.plot(thrs, non_succ, marker="s", linewidth=2, color=COLORS[4], label="Non-Gold Success Rate (%)")
    l3 = ax2_r.plot(thrs, gold_pct, marker="^", linestyle="--", linewidth=1.8, color=COLORS[0], label="Gold Retention (%)")
    ax2.axvline(80.0, color="#444444", linestyle=":", linewidth=1.2)
    ax2.set_xlabel("Gold Score Threshold")
    ax2.set_ylabel("DROID Ground-Truth Success Rate (%)")
    ax2_r.set_ylabel("Retained Gold Episodes (%)", color=COLORS[0])
    ax2.set_title("Quality Threshold Trade-Off Curve (15,741 DROID Episodes)")
    ax2.grid(alpha=0.25)
    lines = l1 + l2 + l3
    ax2.legend(lines, [ln.get_label() for ln in lines], frameon=False, fontsize=8, loc="center left")

    _save(fig, out, "stage5_weight_sensitivity", "Explainable Quality Score Sensitivity & Calibration on DROID Ground Truth")


def plot_vla_libero_comparison(root: Path, out: Path) -> None:
    q_rows = _read_csv(root / "vla_quality_comparison.csv")
    kin_rows = _read_csv(root / "vla_sim_vs_real_kinematics.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), layout="constrained")

    # Panel 1: Gold Episode % across all 7 datasets (6 baseline + new libero_plus)
    short_names = {
        "austin_sirius_dataset": "Austin\nSirius",
        "berkeley_autolab_ur5": "Berkeley\nUR5",
        "droid_1_0_1": "DROID\n(Real)",
        "pusht": "PushT\n(2D)",
        "stanford_hydra_dataset": "Stanford\nHydra",
        "taco_play": "Taco\nPlay",
        "libero_plus": "LIBERO-Plus\n(VLA New)",
    }
    q_sorted = sorted(q_rows, key=lambda r: (r["dataset_name"] == "libero_plus", float(r["gold_episode_pct"])))
    labels = [short_names.get(r["dataset_name"], r["dataset_name"]) for r in q_sorted]
    gold_vals = [float(r["gold_episode_pct"]) for r in q_sorted]
    b_colors = [COLORS[2] if r["dataset_name"] == "libero_plus" else COLORS[5] for r in q_sorted]
    bars = axes[0].bar(labels, gold_vals, color=b_colors)
    axes[0].set_ylim(0, 118)
    axes[0].set_ylabel("Gold Episode Rate (%)")
    axes[0].set_title("7-Dataset Quality Tier (Plug-and-Play)")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].set_axisbelow(True)
    axes[0].tick_params(axis="x", labelsize=7.5)
    for bar, val in zip(bars, gold_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 2.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    # Panel 2: 4 Sub-Scores Comparison (Real-Robot DROID vs VLA LIBERO-Plus)
    by_ds = {r["dataset_name"]: r for r in q_rows}
    if "droid_1_0_1" in by_ds and "libero_plus" in by_ds:
        dims = [("mean_s_smooth", "Smooth"), ("mean_s_active", "Active"), ("mean_s_integrity", "Integrity"), ("mean_s_duration", "Duration"), ("mean_quality_score", "Overall")]
        x = np.arange(len(dims))
        w = 0.34
        d_vals = [float(by_ds["droid_1_0_1"][k]) for k, _ in dims]
        l_vals = [float(by_ds["libero_plus"][k]) for k, _ in dims]
        axes[1].bar(x - w / 2, d_vals, width=w, label="DROID (Real Teleop)", color=COLORS[0])
        axes[1].bar(x + w / 2, l_vals, width=w, label="LIBERO-Plus (VLA)", color=COLORS[2])
        axes[1].set_xticks(x, [lbl for _, lbl in dims], fontsize=8)
        axes[1].set_ylim(0, 118)
        axes[1].set_ylabel("Mean Score (0-100)")
        axes[1].set_title("Sub-Score Profile: DROID vs LIBERO-Plus")
        axes[1].grid(axis="y", alpha=0.25)
        axes[1].set_axisbelow(True)
        axes[1].legend(frameon=False, fontsize=8, loc="upper center", ncol=2)

    # Panel 3: Sim-vs-Real Physical Kinematic Ratios (LIBERO-Plus vs DROID)
    kin_map = {r["dataset_name"]: r for r in kin_rows}
    if "droid_1_0_1" in kin_map and "libero_plus" in kin_map:
        d_k = kin_map["droid_1_0_1"]
        l_k = kin_map["libero_plus"]
        metrics = [
            ("mean_idle_pct", "Idle Ratio\n(%)"),
            ("mean_spike_pct", "Spike Ratio\n(%)"),
            ("mean_straightness", "Straightness\n(×10)"),
            ("mean_gripper_toggles", "Gripper\nToggles"),
            ("mean_speed", "Mean Speed\n(m/s)"),
        ]
        scales = [1.0, 1.0, 10.0, 1.0, 1.0]
        x3 = np.arange(len(metrics))
        w3 = 0.34
        dv = [float(d_k[k]) * sc for (k, _), sc in zip(metrics, scales)]
        lv = [float(l_k[k]) * sc for (k, _), sc in zip(metrics, scales)]
        axes[2].bar(x3 - w3 / 2, dv, width=w3, label="DROID (Real)", color=COLORS[0])
        axes[2].bar(x3 + w3 / 2, lv, width=w3, label="LIBERO-Plus (VLA)", color=COLORS[2])
        axes[2].set_xticks(x3, [lbl for _, lbl in metrics], fontsize=7.5)
        axes[2].set_ylim(0, max(max(dv), max(lv)) * 1.24)
        axes[2].set_ylabel("Metric Value")
        axes[2].set_title("Sim-vs-Real Physical Gap")
        axes[2].grid(axis="y", alpha=0.25)
        axes[2].set_axisbelow(True)
        axes[2].legend(frameon=False, fontsize=8, loc="upper right")

    _save(fig, out, "stage5_vla_libero_comparison", "VLA Plug-and-Play Onboarding (LIBERO-Plus: 2.24M Frames, 14,347 Episodes) & Sim-vs-Real Audit")


def plot_streaming_saturation_watermark(root: Path, out: Path) -> None:
    sat_rows = sorted(_read_csv(root / "streaming_saturation_summary.csv"), key=lambda r: int(r["target_rows_per_s"]))
    wm_rows = sorted(_read_csv(root / "streaming_watermark_verification.csv"), key=lambda r: int(r["watermark_delay_s"]))

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), layout="constrained")

    # Panel 1: Offered Rate vs Spark Active Processing Throughput (Saturation Ceiling)
    rates_k = [int(r["target_rows_per_s"]) / 1000.0 for r in sat_rows]
    prod_k = [float(r["producer_rows_per_s_mean"]) / 1000.0 for r in sat_rows]
    proc_k = [float(r["spark_processed_rows_per_s_mean"]) / 1000.0 for r in sat_rows]
    proc_sd_k = [float(r["spark_processed_rows_per_s_sd"]) / 1000.0 for r in sat_rows]
    axes[0].plot(rates_k, prod_k, marker="s", linestyle="--", linewidth=1.8, color=COLORS[5], label="Producer Offered Rate")
    axes[0].errorbar(rates_k, proc_k, yerr=proc_sd_k, marker="o", linewidth=2.2, capsize=3, color=COLORS[0], label="Spark Active Processing")
    axes[0].set_xlabel("Target Rate (k rows / s)")
    axes[0].set_ylabel("Throughput (k rows / s)")
    axes[0].set_title("Streaming Throughput Ceiling")
    axes[0].set_xticks(rates_k)
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")

    # Panel 2: Delivery-to-Completion Latency & Max Backlog Files (Saturation Knee)
    d2c_s = [float(r["delivery_to_completion_ms_mean"]) / 1000.0 for r in sat_rows]
    d2c_sd_s = [float(r["delivery_to_completion_ms_sd"]) / 1000.0 for r in sat_rows]
    drain_s = [float(r["drain_s_mean"]) for r in sat_rows]
    backlog = [float(r["max_backlog_files_mean"]) for r in sat_rows]
    ax_l = axes[1]
    ax_r = ax_l.twinx()
    l1 = ax_l.errorbar(rates_k, d2c_s, yerr=d2c_sd_s, marker="o", linewidth=2, capsize=3, color=COLORS[4], label="Delivery→Complete (s)")
    l2 = ax_l.plot(rates_k, drain_s, marker="^", linewidth=1.8, color=COLORS[1], label="Post-Publish Drain (s)")
    l3 = ax_r.plot(rates_k, backlog, marker="D", linestyle="--", linewidth=1.8, color=COLORS[0], label="Peak Backlog (files)")
    ax_l.set_xlabel("Target Rate (k rows / s)")
    ax_l.set_ylabel("Latency / Drain Time (s)", color=COLORS[4])
    ax_r.set_ylabel("Peak Pending Files", color=COLORS[0])
    ax_l.set_title("Latency Knee & Queue Buildup")
    ax_l.set_xticks(rates_k)
    ax_l.grid(alpha=0.25)
    lines = [l1] + l2 + l3
    ax_l.legend(lines, [ln.get_label() for ln in lines], frameon=False, fontsize=7.5, loc="upper left")

    # Panel 3: Watermark Semantics Verification (2s / 5s / 10s delay)
    wm_labels = [f"{int(r['watermark_delay_s'])}s WM\n(state={int(r['peak_state_store_rows'])})" for r in wm_rows]
    x = np.arange(len(wm_rows))
    w = 0.25
    ot = [float(r["ontime_0s_accept_pct"]) for r in wm_rows]
    l_mod = [float(r["late_mod_accept_pct"]) for r in wm_rows]
    l_sev = [float(r["late_sev_accept_pct"]) for r in wm_rows]
    axes[2].bar(x - w, ot, width=w, label="On-time (0s)", color=COLORS[2])
    axes[2].bar(x, l_mod, width=w, label="Late (5.2s)", color=COLORS[0])
    axes[2].bar(x + w, l_sev, width=w, label="Late (9.5s)", color=COLORS[4])
    axes[2].set_xticks(x, wm_labels, fontsize=8)
    axes[2].set_ylim(0, 122)
    axes[2].set_ylabel("Event Acceptance Rate (%)")
    axes[2].set_title("Event-Time Watermark Semantics")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].set_axisbelow(True)
    axes[2].legend(frameon=False, fontsize=7.5, loc="upper center", ncol=3)

    _save(fig, out, "stage5_streaming_saturation_watermark", "Structured Streaming Saturation Knee & Out-of-Order Watermark Verification")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, default=Path("outputs/stage5_extensions"))
    p.add_argument("--figure-dir", type=Path, default=Path("outputs/figures/stage5_extensions"))
    args = p.parse_args()
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    plot_partition_optimization(args.input_dir, args.figure_dir)
    plot_udf_and_aqe(args.input_dir, args.figure_dir)
    plot_mllib_ablation(args.input_dir, args.figure_dir)
    plot_weight_sensitivity(args.input_dir, args.figure_dir)
    if (args.input_dir / "vla_quality_comparison.csv").exists():
        plot_vla_libero_comparison(args.input_dir, args.figure_dir)
    if (args.input_dir / "streaming_saturation_summary.csv").exists() and (args.input_dir / "streaming_watermark_verification.csv").exists():
        plot_streaming_saturation_watermark(args.input_dir, args.figure_dir)


if __name__ == "__main__":
    main()
