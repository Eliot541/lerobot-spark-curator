# LeRobot-Spark-Curator

An end-to-end Apache Spark data curation, kinematic quality evaluation, MLlib trajectory analytics, and real-time telemetry monitoring platform for embodied AI manipulation trajectories (LeRobot Parquet datasets).

## Architecture

- **Bronze Layer (`data/raw/`)**: Video-free LeRobot Parquet trajectories and metadata (`meta/info.json`, `meta/stats.json`, `meta/tasks.parquet`) mirrored to object storage (GCS / local filesystem).
- **Silver Layer (`data/silver/`)**: Unified logical schema (`dataset_name`, `episode_index`, `frame_index`, `task_index`, `task_desc`, `timestamp`, `ee_x`, `ee_y`, `ee_z`, `gripper`, `action_vec`, `state_vec`) augmented with native Spark window kinematics (velocity, acceleration, jerk, idle/spike flags).
- **Gold Layer (`data/gold/`)**: Explainable 0–100 episode quality scoring (`Gold` / `Silver` / `Reject`), MLlib clustering and anomaly classification outputs, and Structured Streaming real-time alerts.
- **Interactive Dashboard (`dashboard/`)**: Streamlit + Plotly multi-page dashboard with interactive 3D trajectory inspection, real-time alert feeds, and Spark benchmark charts.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip && pip install -r requirements.txt

# 1. Download video-free LeRobot datasets (Parquet + metadata only)
python -m src.ingest.download_lerobot --config config/datasets.yaml --output-dir data/raw

# 2. Inspect and validate downloaded schemas against the Silver contract
python -m src.ingest.inspect_schema --config config/datasets.yaml --raw-dir data/raw --report-out outputs/schema_report.json

# 3. Run unit tests
pytest -q
```

## Six-dataset baseline and LIBERO-Plus

Download, schema inspection and Job 1 use the original six datasets by default. Set `include_by_default: false` in the registry for optional datasets. Pass `--datasets` with comma-separated names to select them explicitly.

To run the Stage 5 extension after Job 2 has written `outputs/quality_summary.json`, use the following commands. Job 6 runs its own ETL in a temporary directory and replaces any existing LIBERO-Plus row in the comparison. It leaves the baseline files intact.

```bash
python -m src.ingest.download_lerobot --datasets libero_plus --output-dir data/raw
python -m src.spark_jobs.job6_vla_extension --raw-dir data/raw
```

Job 2 reads every partition in its Silver directory. For a six-dataset rerun, use a clean Silver directory if an earlier run included optional datasets.

## Dataset 8 · Berkeley Cable Routing

Page 7 compares all scored cable-routing episodes with those kept at an inclusive score cutoff. The default 80-point cutoff retains 1,306 of 1,647 episodes and 37,081 of 42,328 frames. The other 341 go to review. Use the optional short-episode rule to send every episode under 15 frames to review even at lower cutoffs. The two CSV downloads use the original `episode_index` and Spark tiers. No source rows are deleted.

All 43 Tier 3 episodes in this snapshot are short. Job 2 halves the integrity score and assigns zero duration points below the minimum length. Interpret the scores as screening signals, without inferring task failure. The first three state channels are an unverified position proxy. Only actions, timing and episode length contribute to the score.

The [source snapshot](https://huggingface.co/datasets/lerobot/berkeley_cable_routing/tree/20a7774a714a5daf56b220e01635425f2cb9745b) is available on the VM under `/srv/lerobot/v1/raw/berkeley_cable_routing`. The dashboard reads the committed episode scores and summary in `outputs/cable_screening/` without starting Spark. Job 7 validates the input and runs Job 1 and Job 2 in isolation. To reproduce in a development checkout, run one of the following workflows.

```bash
# VM with the shared read-only dataset
python -m src.spark_jobs.job7_cable_screening --raw-dir /srv/lerobot/v1/raw

# Local checkout without the dataset
python -m src.ingest.download_lerobot --datasets berkeley_cable_routing
python -m src.spark_jobs.job7_cable_screening --raw-dir data/raw
```

Use `--output-dir` to write a separate report for comparison. Changing the page controls affects only the current browser session. The six-dataset baseline and the LIBERO-Plus report stay independent.

## Reproduce the Spark system benchmarks

The benchmark commands use the Stage 1 Bronze and Stage 2 Silver Parquet data already on disk. Run the commands sequentially on the same host to avoid contention between measurements. The defaults measure three trials per configuration and use seed 42 for the trial order.

```bash
python -m src.benchmarks.bench_storage_format
python -m src.benchmarks.bench_partitioning
python -m src.benchmarks.bench_cache_parallel --mode cache-shuffle
python -m src.benchmarks.bench_cache_parallel --mode scale
python -m src.benchmarks.bench_streaming_latency
```

Use `--output-dir` to separate runs. The default `outputs/benchmarks/` contains individual trials, means and sample standard deviations, input shard manifests, and compressed Spark event logs. Temporary layouts and replay files are isolated under `--work-dir` and are removed after each command. Use a separate output directory for smoke tests with smaller `--frames`, `--sizes`, or `--files` values.

Generate the four 300 DPI PNG and vector PDF figures with `uv run --no-project --with matplotlib python -m src.benchmarks.plot_results`. The plotting command expects complete three-trial summaries and writes to `outputs/figures/`.

## Interactive 3D Dashboard & Live Demo

Use Streamlit 1.53.0 or later for stretch-width tables and bilingual widget state. Upgrade existing environments with `python -m pip install -r requirements.txt`.

Page 1 combines eight datasets with 7,797,421 frames and 37,673 episodes. Its filter updates the totals, frame funnel, quality charts and per-dataset table together. Clearing the filter restores all eight. Page 5 preserves the original six-dataset Spark benchmark (5,517,057 frames, 21,679 episodes, 4 experiments, 66 trials). The 3D and MLlib views also use the original six datasets. DROID simulations and cable screening stay local to their own pages.

| Dashboard tier | Episode score | Episodes | Spark value |
| --- | --- | ---: | --- |
| 一级 / Tier 1 (best) | ≥ 80 | 35,861 | `Gold` |
| 二级 / Tier 2 | ≥ 60 and < 80 | 1,717 | `Silver` |
| 三级 / Tier 3 | < 60 | 95 | `Reject` |

The frame funnel follows the processing stages from raw (三级) through cleaned (二级) to curated (一级). Only the last step filters to frames from Tier 1 episodes. Spark storage paths, exported scores and historical experiment files retain their original identifiers.

The overview reads the compact scores in `outputs/overview/episodes_1_7.csv.gz` and the Job 7 report in `outputs/cable_screening/`. Rebuild the compact file after updating the six-dataset Job 2 results or LIBERO-Plus. This runs the existing ETL and scoring jobs for LIBERO-Plus in temporary storage and validates the frame counts against the published reports before replacing the file.

```bash
python -m dashboard.prepare_overview --raw-dir /srv/lerobot/v1/raw
# To use a complete cached six-dataset catalog, add --baseline data/dashboard_cache/episode_catalog.parquet
```

The 7-page Streamlit + Plotly dashboard (`dashboard/app.py`) supports both the full Silver/Gold data lake on the VM and a compact real-data showcase cache (`data/dashboard_cache/`) for instant local exploration:

```bash
# Optional: refresh compact showcase cache from full Silver/Gold Parquet
python -m dashboard.prepare_cache --silver-dir data/silver --gold-dir data/gold --cache-dir data/dashboard_cache

# Launch the interactive dashboard (open http://localhost:8501)
streamlit run dashboard/app.py --server.port 8501 --server.headless true
```

See `docs/demo_script.md` for the 3-minute demonstration storyboard and split-terminal streaming replay commands.

## Project Layout

```text
lerobot-spark-curator/
├── config/                  # Dataset mappings and quality/streaming thresholds
├── src/
│   ├── ingest/              # Video-free Hugging Face downloader & schema inspector
│   ├── spark_jobs/          # SparkSession factory, ETL, quality scoring, MLlib, Streaming
│   ├── streaming/           # Telemetry stream replay simulator
│   └── benchmarks/          # Storage, partitioning, cache/scaling, and streaming benchmarks
├── dashboard/               # Streamlit + Plotly 3D visualization app
├── tests/                   # Unit tests and Spark sanity checks
└── outputs/                 # Schema reports, benchmark CSVs, and figures
```
