# 3-Minute Demo Video Storyboard & Execution Script (180s)

> **Target Runtime**: 180 seconds (3:00), 1080p 60fps screen recording  
> **Prerequisites**:
> 1. Boot the cloud VM and forward Spark UI (`4040`) and Streamlit (`8501`) locally:
>    ```bash
>    gcloud compute instances start lerobot-spark-dev --zone=asia-east1-b
>    ssh lerobot-spark
>    ```
> 2. Inside the VM, launch the Streamlit dashboard:
>    ```bash
>    cd ~/lerobot-spark-curator && source .venv/bin/activate
>    streamlit run dashboard/app.py --server.port 8501 --server.headless true
>    ```
> 3. Open `http://localhost:8501` (Dashboard) and `http://localhost:4040` (Spark Web UI) in Chrome.

---

## Shot-by-Shot Timeline

| Segment | Time | Screen View | Key Actions & Verified Numbers to Highlight |
| :--- | :---: | :--- | :--- |
| **1. Problem & Architecture** | `0:00 – 0:25` (25s) | Slide / Architecture diagram + VS Code repo tree | Introduce embodied AI trajectory noise (idle stalls, jerk spikes, multi-robot schema mismatch). Show the Bronze (`2.07 GiB`) -> Silver (`757 MiB`) -> Gold (`742 MiB`) + Streaming architecture covering **6 LeRobot datasets (5,517,057 real frames, 21,679 episodes, 0 video bloat)**. |
| **2. Batch ETL & Live Spark UI** | `0:25 – 1:05` (40s) | Split terminal + Chrome `localhost:4040` | Run `job1_etl_clean` (on `berkeley_autolab_ur5,taco_play` for fast live demo, ~35s) + `job2_quality_scoring`. Switch to **Spark Web UI (`localhost:4040`)** to show pure JVM Catalyst/Tungsten DAGs (zero Python UDFs), Stage task metrics, and Snappy Parquet partition outputs. |
| **3. 3D Trajectory Cleaning & MLlib** | `1:05 – 1:45` (40s) | Chrome `localhost:8501` — **Tabs 1, 2, 3** | **Tab 1**: Highlight 5.52M-frame funnel, `93.3%` Gold rate, and unsupervised DROID validation (failed episodes have `3.1x` higher idle ratio: `15.08%` vs `4.87%`).<br>**Tab 2 (Highlight)**: Select `droid_1_0_1` or `berkeley_autolab_ur5`; rotate & zoom side-by-side **3D Gold vs Silver/Reject trajectories**, pointing out red Jerk Spike diamonds, amber Idle clusters, and synchronized Speed/Jerk waveforms.<br>**Tab 3**: Show K-Means Silhouette sweep (`K=5`, `0.6498`), interactive 2D PCA cluster scatter, and RandomForest vs LR classification (`0.9504` Macro-F1 on non-Gold anomalies; `0.8685` AUC-ROC on independent DROID episode success). |
| **4. Live Streaming Telemetry Alerts** | `1:45 – 2:30` (45s) | Split terminal + Chrome `localhost:8501` **Tab 4** | Start `job4_streaming_monitor.py` in Terminal 1 and `telemetry_producer.py --rate-rows-per-sec 2000 --inject-anomaly-prob 0.30` in Terminal 2. Enable **Auto-Refresh (2s)** in **Tab 4**. Watch multi-robot Max Jerk spikes cross the `500` red threshold line and live `CRITICAL` / `WARNING` alerts stream into the alert feed in real time. |
| **5. Spark Benchmarks & Wrap-Up** | `2:30 – 3:00` (30s) | Chrome `localhost:8501` **Tab 5** | Walk through all 4 benchmark findings (66 trials):<br>- **Storage**: Zstd Parquet `98.2 MiB` (**17% of CSV**), Parquet query `0.645s` vs CSV `6.22s` (~`9.6x` faster).<br>- **Partitioning**: Hive pruning cuts scanned files `16 -> 1` (while exposing high-cardinality directory discovery overhead).<br>- **Scaling**: Optimal `shuffle.partitions=4` (`0.324s`); **3M-frame ETL** finishes in `130.4s` (~`23k frames/s`).<br>- **Streaming**: Sustains `~5,000 rows/s` with `1.58s` drain time. Expand live Spark UI gallery and close. |

---

## Live Terminal Commands (Copy-Paste Ready)

```bash
# Segment 2: Fast live batch ETL + scoring demonstration
python -m src.spark_jobs.job1_etl_clean \
  --datasets pusht,berkeley_autolab_ur5 \
  --driver-memory 8g --shuffle-partitions 16

# Segment 4 — Terminal 1: Start Structured Streaming monitor
python -m src.spark_jobs.job4_streaming_monitor \
  --trigger-interval "1 second" --duration-sec 60 --clean-start

# Segment 4 — Terminal 2: Replay real trajectories with jitter/stall fault injection
python -m src.streaming.telemetry_producer \
  --datasets stanford_hydra_dataset,berkeley_autolab_ur5,droid_1_0_1 \
  --rate-rows-per-sec 2000 --batch-interval-sec 0.5 \
  --num-batches 60 --inject-anomaly-prob 0.30 --clean-start
```

---

## Suggested Voiceover Outline (Chinese)

- **0:00–0:25**：具身智能真机遥操作数据往往存在大量静止停滞、剧烈抖动与跨机器人构型不一致问题。为此我们基于 Apache Spark 3.5 构建了批流一体的 LeRobot 轨迹治理平台，在 GCP 云端接入 6 个公开机器人数据集、共 551.7 万真机帧，完成 Bronze/Silver/Gold 三层治理与实时遥测监控。
- **0:25–1:05**：首先看批处理链路：我们完全使用 Spark SQL 原生窗口算子与高阶数组函数计算速度、加速度和 Jerk，避免 Python UDF 瓶颈。切换到 Spark Web UI 可以看到清晰的 Catalyst DAG 与并行 Task 执行情况，551.7 万帧清洗后体积较原始数据压缩了 64%。
- **1:05–1:45**：进入交互式大屏。总览页展示了清洗漏斗与质量分层，并在 DROID 的 1.57 万条真实成败标注上无监督验证了失败轨迹的静止率是成功轨迹的 3.1 倍。在 3D 对比页，我们可以自由旋转对比高分 Gold 轨迹与低分异常轨迹，红色菱形和下方波形清晰定位了剧烈抖动与停滞区间。MLlib 页则通过轮廓系数确定最优 K=5 行为簇，并用随机森林在独立成败标签上取得了 0.8685 的 AUC-ROC。
- **1:45–2:30**：接着演示批流一体实时预警。左侧终端以每秒 2,000 帧向 4 台机械臂回放轨迹并注入抖动与通信停滞，Structured Streaming 通过 5 秒 Watermark 和 2 秒滑动窗口实时聚合，右侧大屏自动刷新并立即弹出红色告警与波形尖峰。
- **2:30–3:00**：最后看 4 组 66 次 Spark 系统基准评测：Zstd Parquet 仅占 CSV 体积的 17% 且聚合快近 10 倍，Hive 分区将扫描文件从 16 个降至 1 个，300 万帧全流程 ETL 仅需 130 秒，流系统在 5,000 行每秒下仍能稳定消费无积压。谢谢观看！
