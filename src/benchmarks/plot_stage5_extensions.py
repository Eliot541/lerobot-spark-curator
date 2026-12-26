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
        "LR_base8": "LR\n8f",
        "RF_base8": "RF\n8f",
        "RF_base8_weighted": "RF+W\n8f",
        "RF_feat16_unweighted": "RF\n16f",
        "RF_feat16_weighted": "RF+W\n16f",
        "GBT_base8": "GBT\n8f",
        "GBT_base8_weighted": "GBT+W\n8f",
        "GBT_feat16_unweighted": "GBT\n16f",
        "GBT_feat16_weighted": "GBT+W\n16f",
        "GBT_feat16_weighted_cv": "GBT+W\n16f+CV",
    }
    x = np.arange(len(m_rows))
    w = 0.25
    aucs = [float(r["auc_roc"]) for r in m_rows]
    f1s = [float(r["macro_f1"]) for r in m_rows]
    frec = [float(r["failure_recall"]) for r in m_rows]
    axes[1].bar(x - w, aucs, width=w, label="AUC-ROC", color=COLORS[0])
    axes[1].bar(x, f1s, width=w, label="Macro-F1", color=COLORS[2])
    axes[1].bar(x + w, frec, width=w, label="Failure Recall", color=COLORS[1])
    tick_fs = 6.5 if len(m_rows) > 6 else 8
    axes[1].set_xticks(x, [m_labels.get(r["model_config"], r["model_config"]) for r in m_rows], fontsize=tick_fs)
    axes[1].set_ylim(0, 1.15)
    axes[1].set_ylabel("Score")
    axes[1].set_title("DROID 2×2 Controlled Ablation")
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


def plot_early_warning(root: Path, out: Path) -> None:
    ew_rows = _read_csv(root / "droid_early_warning_and_task_split.csv")
    attr = json.loads((root / "droid_factor_attribution.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.6), layout="constrained")

    # Panel 1: Mid-Episode Early-Warning Prefix Curve (25% -> 100%)
    strat = [r for r in ew_rows if r["split_protocol"] == "stratified_episode"]
    series = {}
    for model in ("RF_feat16_weighted", "GBT_feat16_weighted"):
        sub = sorted([r for r in strat if r["model_config"] == model], key=lambda r: float(r["prefix_ratio"]))
        series[model] = {float(r["prefix_ratio"]) * 100.0: float(r["auc_roc"]) for r in sub}
    xs = [25.0, 50.0, 75.0, 100.0]
    for model, other, label, color, mk in (
        ("RF_feat16_weighted", "GBT_feat16_weighted", "RF+W (16f)", COLORS[0], "o"),
        ("GBT_feat16_weighted", "RF_feat16_weighted", "GBT+W (16f)", COLORS[2], "s"),
    ):
        ys = [series[model][x_v] for x_v in xs]
        axes[0].plot(xs, ys, marker=mk, linewidth=2.2, color=color, label=label)
        for x_v, y_v in zip(xs, ys):
            o_v = series[other][x_v]
            is_higher = (y_v > o_v) or (abs(y_v - o_v) < 1e-9 and model == "RF_feat16_weighted")
            y_off, va = (7, "bottom") if is_higher else (-10, "top")
            axes[0].annotate(f"{y_v:.3f}", (x_v, y_v), textcoords="offset points", xytext=(0, y_off), ha="center", va=va, fontsize=7.5, color=color, fontweight="bold")
    axes[0].set_xticks([25, 50, 75, 100], ["25%", "50%", "75%", "100%"])
    axes[0].set_ylim(0.64, 0.96)
    axes[0].set_xlabel("Observed Episode Prefix (% of Frames)")
    axes[0].set_ylabel("Test ROC-AUC")
    axes[0].set_title("Mid-Episode Early Warning")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")

    # Panel 2: Full Stratified Split vs Within task_index=0 Unconfounded Split (100% horizon)
    full_strat = {r["model_config"]: r for r in strat if abs(float(r["prefix_ratio"]) - 1.0) < 1e-6}
    unconf = {r["model_config"]: r for r in ew_rows if r["split_protocol"] == "within_task0_unconfounded"}
    models = ["RF_feat16_weighted", "GBT_feat16_weighted"]
    m_lbls = ["RF+W (16f)", "GBT+W (16f)"]
    x2 = np.arange(len(models))
    w2 = 0.19
    s_auc = [float(full_strat[m]["auc_roc"]) for m in models]
    u_auc = [float(unconf[m]["auc_roc"]) for m in models]
    s_f1 = [float(full_strat[m]["macro_f1"]) for m in models]
    u_f1 = [float(unconf[m]["macro_f1"]) for m in models]
    axes[1].bar(x2 - 1.5 * w2, s_auc, width=w2, label="Full DROID AUC", color=COLORS[0])
    axes[1].bar(x2 - 0.5 * w2, u_auc, width=w2, label="Task-0 Only AUC", color=COLORS[2])
    axes[1].bar(x2 + 0.5 * w2, s_f1, width=w2, label="Full DROID Macro-F1", color=COLORS[5])
    axes[1].bar(x2 + 1.5 * w2, u_f1, width=w2, label="Task-0 Only Macro-F1", color=COLORS[1])
    axes[1].set_xticks(x2, m_lbls, fontsize=8.5)
    axes[1].set_ylim(0, 1.18)
    axes[1].set_ylabel("Score")
    axes[1].set_title("Unconfounded Kinematic Check (Task 0)")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].set_axisbelow(True)
    axes[1].legend(frameon=False, fontsize=7.3, loc="upper center", ncol=2)

    # Panel 3: Single-Factor Marginal Attribution (2x2 Controlled Decomposition)
    factors = [
        ("rf_add_8_features_unweighted", "RF: +8 Features\n(Unweighted)"),
        ("rf_add_weighting_feat16", "RF: +Weighting\n(16 Features)"),
        ("gbt_add_8_features_unweighted", "GBT: +8 Features\n(Unweighted)"),
        ("gbt_add_weighting_feat16", "GBT: +Weighting\n(16 Features)"),
    ]
    y3 = np.arange(len(factors))
    h3 = 0.26
    d_auc = [float(attr.get(k, {}).get("delta_auc_roc", 0.0)) * 100.0 for k, _ in factors]
    d_f1 = [float(attr.get(k, {}).get("delta_macro_f1", 0.0)) * 100.0 for k, _ in factors]
    d_rec = [float(attr.get(k, {}).get("delta_failure_recall", 0.0)) * 100.0 for k, _ in factors]
    axes[2].barh(y3 - h3, d_auc, height=h3, label="Δ AUC-ROC (pp)", color=COLORS[0])
    axes[2].barh(y3, d_f1, height=h3, label="Δ Macro-F1 (pp)", color=COLORS[2])
    axes[2].barh(y3 + h3, d_rec, height=h3, label="Δ Failure Recall (pp)", color=COLORS[1])
    axes[2].axvline(0.0, color="#333333", linewidth=0.9)
    axes[2].set_yticks(y3, [lbl for _, lbl in factors], fontsize=7.5)
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Marginal Gain (percentage points)")
    axes[2].set_title("2×2 Single-Factor Attribution")
    axes[2].grid(axis="x", alpha=0.25)
    axes[2].set_axisbelow(True)
    axes[2].legend(frameon=False, fontsize=7.5, loc="upper right")

    _save(fig, out, "stage5_early_warning", "Leakage-Free DROID Factor Attribution, Mid-Episode Early Warning & Task-0 Unconfounded Check")


def plot_partition_total_cost(root: Path, out: Path) -> None:
    rows = _read_csv(root / "partition_total_cost_summary.csv")
    be = json.loads((root / "partition_total_cost_breakeven.json").read_text(encoding="utf-8"))
    order = ["hive_dataset_task", "flat_sorted", "opt_coarse_dataset_sorted", "opt_dataset_task_bucket16"]
    labels_map = {
        "hive_dataset_task": "Hive Over-Part.\n(dataset, task)",
        "flat_sorted": "Flat Sorted\n(16 files)",
        "opt_coarse_dataset_sorted": "Opt A: Coarse\nRangeSort",
        "opt_dataset_task_bucket16": "Opt B: Bucket\n(task % 16)",
    }
    by_l = {r["layout"]: r for r in rows}
    ordered = [by_l[k] for k in order if k in by_l]
    labels = [labels_map[r["layout"]] for r in ordered]
    colors = [COLORS[4], COLORS[5], COLORS[0], COLORS[2]]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), layout="constrained")

    # Panel 1: Write / Rewrite Time
    w_m = [float(r["write_s_mean"]) for r in ordered]
    w_s = [float(r["write_s_sd"]) for r in ordered]
    bars1 = axes[0].bar(labels, w_m, yerr=w_s, capsize=3, color=colors[: len(ordered)])
    axes[0].set_ylim(0, max(m + s for m, s in zip(w_m, w_s)) * 1.2)
    axes[0].set_ylabel("Write / Rewrite Time (s)")
    axes[0].set_title("1M-Frame Layout Write Cost")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].set_axisbelow(True)
    axes[0].tick_params(axis="x", labelsize=8)
    for bar, v, sd in zip(bars1, w_m, w_s):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + sd + max(w_m) * 0.03, f"{v:.1f}s", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Panel 2: Point Query vs Cross-Task Full-Dataset Scan (excluding Hive extreme or using log scale)
    x2 = np.arange(len(ordered))
    bw = 0.35
    pq = [float(r["point_query_s_mean"]) for r in ordered]
    fs = [float(r["full_scan_s_mean"]) for r in ordered]
    axes[1].bar(x2 - bw / 2, pq, width=bw, label="Single-Task Point Query", color=COLORS[0])
    axes[1].bar(x2 + bw / 2, fs, width=bw, label="Cross-Task Full Scan", color=COLORS[2])
    axes[1].set_yscale("log")
    axes[1].set_ylim(0.1, max(max(pq), max(fs)) * 3.0)
    axes[1].set_xticks(x2, labels, fontsize=8)
    axes[1].set_ylabel("Query Latency (s, log scale)")
    axes[1].set_title("Point Query vs Cross-Task Scan")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].set_axisbelow(True)
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")

    # Panel 3: Cumulative Cost (Write + N * Point Query) across N = 1..100 (log scale)
    ns = np.array([1, 5, 10, 25, 50, 100], dtype=np.float64)
    for layout, color, ls in (
        ("hive_dataset_task", COLORS[4], "--"),
        ("flat_sorted", COLORS[5], "-."),
        ("opt_coarse_dataset_sorted", COLORS[0], "-"),
        ("opt_dataset_task_bucket16", COLORS[2], "-"),
    ):
        if layout in be["layouts"]:
            info = be["layouts"][layout]
            tot = info["write_s_mean"] + ns * info["point_query_s_mean"]
            axes[2].plot(ns, tot, marker="o", linewidth=2.0, linestyle=ls, color=color, label=labels_map[layout].replace("\n", " "))
    axes[2].set_yscale("log")
    axes[2].set_xlabel("Repeated Single-Task Queries (N)")
    axes[2].set_ylabel("Total Wall Time: Write + N × Query (s, log)")
    axes[2].set_title("End-to-End Total Cost Horizon")
    axes[2].grid(alpha=0.25)
    axes[2].legend(frameon=False, fontsize=7.2, loc="upper left")

    _save(fig, out, "stage5_partition_total_cost", "Parquet Layout Total Cost Analysis: Write Overhead, Cross-Task Scan & Break-Even (1M Frames)")


def plot_streaming_sustained(root: Path, out: Path) -> None:
    sum_rows = sorted(_read_csv(root / "streaming_sustained_summary.csv"), key=lambda r: int(r["target_rows_per_s"]))
    bat_rows = _read_csv(root / "streaming_sustained_batches.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.6), layout="constrained")

    rate_colors = {int(r["target_rows_per_s"]): (COLORS[2] if i == 0 else COLORS[4]) for i, r in enumerate(sum_rows)}

    # Panel 1: Delivery-to-Completion Latency Time Series
    for r in sum_rows:
        rate = int(r["target_rows_per_s"])
        sub = sorted([b for b in bat_rows if int(b["target_rows_per_s"]) == rate], key=lambda b: float(b["elapsed_from_start_s"]))
        xs = [float(b["elapsed_from_start_s"]) for b in sub]
        ys = [float(b["delivery_to_completion_ms"]) / 1000.0 for b in sub]
        axes[0].plot(xs, ys, linewidth=1.8, color=rate_colors[rate], label=f"{rate // 1000}k rows/s (drift {float(r['latency_drift_ratio']):.2f}×)")
    axes[0].set_xlabel("Elapsed Time from Publish Start (s)")
    axes[0].set_ylabel("Delivery-to-Completion Latency (s)")
    axes[0].set_title("Sustained Latency Trajectory")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")

    # Panel 2: P50 / P95 / P99 Latency Percentiles
    x2 = np.arange(len(sum_rows))
    w2 = 0.24
    p50 = [float(r["d2c_p50_ms"]) / 1000.0 for r in sum_rows]
    p95 = [float(r["d2c_p95_ms"]) / 1000.0 for r in sum_rows]
    p99 = [float(r["d2c_p99_ms"]) / 1000.0 for r in sum_rows]
    axes[1].bar(x2 - w2, p50, width=w2, label="P50", color=COLORS[2])
    axes[1].bar(x2, p95, width=w2, label="P95", color=COLORS[0])
    axes[1].bar(x2 + w2, p99, width=w2, label="P99", color=COLORS[4])
    axes[1].set_xticks(x2, [f"{int(r['target_rows_per_s']) // 1000}k rows/s\n(drain {float(r['drain_s']):.1f}s)" for r in sum_rows], fontsize=8.5)
    axes[1].set_ylim(0, max(p99) * 1.25)
    axes[1].set_ylabel("Latency (s)")
    axes[1].set_title("High-Percentile Tail Latency")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].set_axisbelow(True)
    axes[1].legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
    for idx, (v50, v95, v99) in enumerate(zip(p50, p95, p99)):
        axes[1].text(idx - w2, v50 + max(p99) * 0.02, f"{v50:.2f}s", ha="center", va="bottom", fontsize=7.5)
        axes[1].text(idx, v95 + max(p99) * 0.02, f"{v95:.2f}s", ha="center", va="bottom", fontsize=7.5)
        axes[1].text(idx + w2, v99 + max(p99) * 0.02, f"{v99:.2f}s", ha="center", va="bottom", fontsize=7.5)

    # Panel 3: Pending Backlog Files & Active State Rows
    ax_l = axes[2]
    ax_r = ax_l.twinx()
    lines = []
    for r in sum_rows:
        rate = int(r["target_rows_per_s"])
        sub = sorted([b for b in bat_rows if int(b["target_rows_per_s"]) == rate], key=lambda b: float(b["elapsed_from_start_s"]))
        xs = [float(b["elapsed_from_start_s"]) for b in sub]
        bl = [float(b["backlog_files_at_completion"]) for b in sub]
        st_rows = [int(b["state_rows_total"]) for b in sub]
        lines += ax_l.plot(xs, bl, linewidth=1.8, color=rate_colors[rate], label=f"{rate // 1000}k/s Backlog")
        lines += ax_r.plot(xs, st_rows, linewidth=1.3, linestyle="--", alpha=0.75, color=rate_colors[rate], label=f"{rate // 1000}k/s State Rows")
    ax_l.set_xlabel("Elapsed Time from Publish Start (s)")
    ax_l.set_ylabel("Pending Files Backlog")
    ax_r.set_ylabel("Active State Store Rows")
    ax_l.set_title("Backlog & State Store Stability")
    ax_l.grid(alpha=0.25)
    ax_l.legend(lines, [ln.get_label() for ln in lines], frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", fontsize=7.2, loc="center right")

    _save(fig, out, "stage5_streaming_sustained", "Sustained 50-Second Streaming Stress: Tail Latency (P50/P95/P99), Backlog & State Drift")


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
    if (args.input_dir / "droid_early_warning_and_task_split.csv").exists() and (args.input_dir / "droid_factor_attribution.json").exists():
        plot_early_warning(args.input_dir, args.figure_dir)
    if (args.input_dir / "partition_total_cost_summary.csv").exists() and (args.input_dir / "partition_total_cost_breakeven.json").exists():
        plot_partition_total_cost(args.input_dir, args.figure_dir)
    if (args.input_dir / "streaming_sustained_summary.csv").exists() and (args.input_dir / "streaming_sustained_batches.csv").exists():
        plot_streaming_sustained(args.input_dir, args.figure_dir)


if __name__ == "__main__":
    main()
