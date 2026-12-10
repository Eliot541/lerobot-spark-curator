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
