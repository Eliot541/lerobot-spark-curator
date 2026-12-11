"""Render publication-ready figures from completed benchmark summaries."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ("#256C96", "#A85D22", "#2A7963", "#78638F", "#59768B")
FORMAT_LABELS = {
    "csv": "CSV", "jsonl": "JSONL", "parquet_uncompressed": "Parquet\nNone",
    "parquet_snappy": "Parquet\nSnappy", "parquet_zstd": "Parquet\nZstd",
}


def read_summary(root: Path, name: str, sort_key, expected_repeats: int) -> list[dict]:
    with (root / f"{name}_summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(int(row["repeats"]) != expected_repeats for row in rows):
        raise ValueError(f"{name} is missing complete {expected_repeats}-repeat results")
    return sorted(rows, key=sort_key)


def metric(rows, name, statistic="mean"):
    return [float(row[f"{name}_{statistic}"]) for row in rows]


def bars(ax, labels, rows, key, ylabel, errors=True):
    heights = metric(rows, key)
    spread = metric(rows, key, "sd") if errors else None
    ax.bar(labels, heights, yerr=spread, capsize=3, color=[COLORS[i % len(COLORS)] for i in range(len(labels))])
    ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.24)


def save(fig, directory: Path, name: str, title: str):
    fig.suptitle(title, fontsize=15, fontweight="bold")
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def storage(root, out, repeats):
    rows = read_summary(root, "storage_format", lambda r: list(FORMAT_LABELS).index(r["format"]), repeats)
    labels = [FORMAT_LABELS[r["format"]] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    bars(axes[0], labels, rows, "size_mib", "On-disk size (MiB)", errors=False)
    bars(axes[1], labels, rows, "compression_ratio_vs_csv", "Size ratio (CSV / format)", errors=False)
    bars(axes[2], labels, rows, "query_s", "Aggregation time (s)")
    save(fig, out, "stage4_storage_format", "Storage format and compression")


def partition(root, out, repeats):
    rows = read_summary(root, "partitioning", lambda r: (r["layout"] != "unpartitioned", r["pushdown"]), repeats)
    labels = [("Flat" if r["layout"] == "unpartitioned" else "Hive") +
              ("\nOn" if r["pushdown"] == "True" else "\nOff") for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    bars(axes[0], labels, rows, "query_s", "Filtered aggregation time (s)")
    bars(axes[1], labels, rows, "scan_files", "Files selected by scan", errors=False)
    bars(axes[2], labels, rows, "scan_output_rows", "Rows returned by scan", errors=False)
    for ax in axes:
        ax.set_xlabel("Layout / predicate pushdown")
    save(fig, out, "stage4_partitioning", "Partition pruning and Parquet predicate pushdown")


def cache_parallel(root, out, repeats):
    cache = read_summary(root, "cache", lambda r: r["mode"] == "cached", repeats)
    shuffle = read_summary(root, "shuffle", lambda r: int(r["partitions"]), repeats)
    scale = read_summary(root, "etl_scaling", lambda r: int(r["frames"]), repeats)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), layout="constrained")
    labels = [r["mode"].capitalize() for r in cache]
    query_s = metric(cache, "query_total_s")
    axes[0].bar(labels, query_s, label="Three queries", color=COLORS[0])
    axes[0].bar(labels, metric(cache, "fill_s"), bottom=query_s, label="Cache materialization", color=COLORS[1])
    axes[0].errorbar(labels, metric(cache, "total_with_fill_s"), yerr=metric(cache, "total_with_fill_s", "sd"),
                     fmt="none", ecolor="#20242A", capsize=3)
    axes[0].set_ylabel("Total workload time (s)")
    axes[0].legend(frameon=False)
    bars(axes[1], [r["partitions"] for r in shuffle], shuffle, "elapsed_s", "Shuffle aggregation time (s)")
    axes[1].set_xlabel("Shuffle partitions")
    size = [int(r["frames"]) / 1_000_000 for r in scale]
    scale_ax = axes[2]
    rate_ax = scale_ax.twinx()
    series = ((scale_ax, "elapsed_s", "ETL time (s)", COLORS[0]),
              (rate_ax, "frames_per_s", "Throughput (frames/s)", COLORS[2]))
    for ax, key, label, color in series:
        ax.errorbar(size, metric(scale, key), yerr=metric(scale, key, "sd"),
                    marker="o", color=color, capsize=3)
        ax.set_ylabel(label, color=color)
    scale_ax.set_xlabel("Bronze frames (millions)")
    scale_ax.set_xticks(size)
    save(fig, out, "stage4_cache_parallel_scaling", "Cache, shuffle parallelism and ETL scaling")


def streaming(root, out, repeats):
    rows = read_summary(root, "streaming_latency", lambda r: int(r["target_rows_per_s"]), repeats)
    rates = [int(r["target_rows_per_s"]) for r in rows]
    labels = [f"{rate:,}" for rate in rates]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), layout="constrained")
    for key, name, color in (("producer_rows_per_s", "Published", COLORS[0]),
                             ("spark_input_rows_per_s", "Spark input (non-initial batches)", COLORS[1]),
                             ("spark_processed_rows_per_s", "Spark active processing", COLORS[2])):
        axes[0].errorbar(rates, metric(rows, key), yerr=metric(rows, key, "sd"), marker="o",
                         capsize=3, label=name, color=color)
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Throughput (rows/s)")
    axes[0].set_xticks(rates, labels)
    x = np.arange(len(rates))
    for offset, key, name, color in ((-0.17, "spark_batch_duration_ms", "Spark micro-batch", COLORS[0]),
                                     (0.17, "delivery_to_completion_ms", "Published file → batch complete", COLORS[1])):
        axes[1].bar(x + offset, metric(rows, key), width=0.32, yerr=metric(rows, key, "sd"),
                    capsize=3, label=name, color=color)
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("Delay (ms)")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].set_ylim(0, axes[1].get_ylim()[1] * 1.18)
    bars(axes[2], labels, rows, "max_backlog_files", "Peak pending files at batch completion")
    for ax in axes:
        ax.set_xlabel("Target publish rate (rows/s)")
    save(fig, out, "stage4_streaming_latency", "Structured Streaming throughput and latency")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("outputs/benchmarks"))
    parser.add_argument("--figure-dir", type=Path, default=Path("outputs/figures"))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    for plot in (storage, partition, cache_parallel, streaming):
        plot(args.input_dir, args.figure_dir, args.repeats)


if __name__ == "__main__":
    main()
