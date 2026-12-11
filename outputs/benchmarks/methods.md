# Stage 4 Spark system benchmark methods

## Environment and run order

All four experiments run on one Google Compute Engine `e2-standard-4` VM with 4 vCPUs, 16 GiB RAM, Ubuntu 22.04, and a 100 GB balanced persistent disk. Spark runs as `local[4]` against files on the VM disk. The project uses Java 17, Python 3.10, and PySpark 3.5.10. See the per-application `*_run.json` files for the Spark build, flags, and application IDs.

The pre-existing project baseline is `0d2913f`; the Phase 4 source checksums are recorded alongside the results. The benchmark used an isolated VM directory with the committed baseline source and this phase's changes. Existing Bronze and Silver data was read through links to the earlier phase's VM data. Bootstrap and validation runs with smaller inputs use a separate output directory and are excluded from these tables.

Each measured level ran three times. Seed 42 shuffles the order of levels separately within each repeat. Benchmarks run sequentially on the host. Spark/JVM warm-up runs precede measurements; the OS page cache is left at its natural state. Reported variability is sample standard deviation. This experiment characterizes one VM and disk, including normal run-to-run variability.

## Reproduction commands

Run the following commands from the project root with the Stage 1 Bronze and Stage 2 Silver datasets in place.

```bash
python -m src.benchmarks.bench_cache_parallel --mode scale --work-dir scratch
python -m src.benchmarks.bench_storage_format --work-dir scratch
python -m src.benchmarks.bench_partitioning --work-dir scratch
python -m src.benchmarks.bench_cache_parallel --mode cache-shuffle --work-dir scratch
python -m src.benchmarks.bench_streaming_latency --work-dir scratch
uv run --no-project --with matplotlib python -m src.benchmarks.plot_results
```

## Experiment definitions

| Experiment | Input and controlled variables | Measurement |
| --- | --- | --- |
| Storage format | 1,000,000 Silver frames from a fixed Taco Play and DROID sample. Each layout uses the same 16-way dataset/episode repartitioning and local ordering. CSV stores vector columns as JSON strings and decodes them using explicit types. | Bytes of data files, ratio against CSV, and wall time for the same task-level aggregation. The aggregation validates values and includes the first action-vector component. Format preparation is outside the timed region. |
| Partition pruning and pushdown | The same Silver sample. Flat and Hive layouts use the same pre-write repartitioning on dataset and task and the same sort order. The filter selects the highest-count Taco Play task and its interquartile timestamp range. Parquet pushdown is toggled independently for both layouts. | Filtered aggregation wall time, Spark scan-selected files and file bytes, rows output by the scan, and scanned Hive partitions. Selected file bytes describe input file sizes, while scan output rows reflect the operator counter. The exact filter and input file count are in `partitioning_sample.json`. |
| Cache and shuffle | The same Silver sample. Compare three quality-statistic queries over uncached input and over data materialized with `MEMORY_AND_DISK`. A separate aggregation sweeps 4, 16, 64, and 200 shuffle partitions with AQE disabled. | Cache build time, each query time, total with and without cache build, and fixed-volume shuffle aggregation time. |
| ETL scale | Exact 100,000, 500,000, 1,000,000 and 3,000,000-row cohorts from real DROID Bronze Parquet shards. Each cohort is a sorted-shard prefix with original row order. The last source shard may be sliced inside an episode. Input preparation is outside the timed region. Job 1 performs production standardization, integrity filtering, deduplication, motion features, Parquet output, and post-write verification, with AQE enabled. | Wall time, input frames/s, and output frame count. |
| Streaming | Stage 2 real Stanford Hydra and Berkeley UR5 Silver frames replayed as JSON files. Nominal rates 500, 2,000 and 5,000 rows/s. Thirty files per trial at 500 ms intervals, four robot IDs, 1-second Spark trigger, up to eight files per trigger. Production Job 4 supplies event-time windows and the real alert/metrics sink. | Raw Spark progress per nonempty micro-batch, offered producer rate, active processing throughput, batch duration, delay from file publication to estimated micro-batch completion, peak pending files at completion, and drain time. Published and consumed row counts must agree. |

## Reading the artifacts

- `*_trials.csv` has each measured result. `*_summary.csv` has the mean and sample standard deviation for each configuration.
- `*_samples.json` and `partitioning_sample.json` list the original data shards and their contributions. `partition_plan_*.txt` contains Spark's executed physical plans.
- `streaming_batch_progress.csv` contains Spark's per-batch counters plus replay delay and backlog estimates. `stream_progress_*.json` includes the progress and alerts produced by each run. The trial Spark input-rate mean excludes the initial nonempty micro-batch.
- `logs/` contains the raw command logs and test result. `event_logs/` contains Spark's compressed applications, suitable for the Spark History Server. The genuine Spark UI captures and report figures are under `outputs/figures/`.
