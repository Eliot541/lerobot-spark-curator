"""Session-local dashboard copy and display labels. Source values stay language-neutral."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

# Keep stable data keys for filtering, caching and chart inputs. Only translate
# known fields and categories, never identifiers such as dataset or robot names.
_LABELS = {
    "Full Silver/Gold Data Lake": ("完整数据湖（二级 / 一级）", "Full data lake (Tiers 2 and 1)"),
    "Cached Real Data Extract": ("真实数据缓存样本", "Cached Real Data Extract"),
    "Outputs-Only Summary Mode": ("仅展示汇总结果", "Outputs-Only Summary Mode"),
    "dataset_name": ("数据集", "Dataset"),
    "episode_index": ("轨迹编号", "Episode ID"),
    "ep_len": ("轨迹帧数", "Episode length (frames)"),
    "frame_count": ("帧数", "Frames"),
    "total_frames": ("总帧数", "Total frames"),
    "total_episodes": ("轨迹总数", "Total episodes"),
    "short_episode": ("短轨迹", "Short episode"),
    "primary_issue": ("主要问题", "Primary issue"),
    "quality_score": ("质量评分", "Quality score"),
    "quality_tier": ("质量等级", "Quality tier"),
    "gold_episode_pct": ("一级占比 (%)", "Tier 1 (%)"),
    "silver_episode_pct": ("二级占比 (%)", "Tier 2 (%)"),
    "reject_episode_pct": ("三级占比 (%)", "Tier 3 (%)"),
    "idle_ratio": ("空闲帧占比", "Idle ratio"),
    "spike_ratio": ("尖峰帧占比", "Spike ratio"),
    "path_length": ("路径长度", "Path length"),
    "bbox_volume": ("包围盒体积", "Bounding box volume"),
    "mean_quality_score": ("平均评分", "Mean score"),
    "mean_idle_ratio": ("平均空闲帧占比", "Mean idle ratio"),
    "mean_spike_ratio": ("平均尖峰帧占比", "Mean spike ratio"),
    "mean_speed": ("平均速度", "Mean speed"),
    "std_speed": ("速度标准差", "Speed standard deviation"),
    "mean_ep_len": ("平均轨迹帧数", "Mean episode length"),
    "mean_path_length": ("平均路径长度", "Mean path length"),
    "p95_jerk": ("加加速度 P95", "P95 jerk"),
    "mean_p95_jerk": ("平均加加速度 P95", "Mean P95 jerk"),
    "speed": ("速度", "Speed"),
    "jerk": ("加加速度", "Jerk"),
    "timestamp": ("时间戳", "Timestamp"),
    "cluster_id": ("簇编号", "Cluster ID"),
    "cluster_label": ("聚类标签", "Cluster label"),
    "semantic_label": ("行为特征", "Behavior"),
    "dominant_dataset": ("主要数据集", "Dominant dataset"),
    "episode_count": ("轨迹数", "Episodes"),
    "episode_pct": ("轨迹占比 (%)", "Episodes (%)"),
    "gold_pct": ("一级占比 (%)", "Tier 1 (%)"),
    "pca_x": ("第一主成分", "Principal component 1"),
    "pca_y": ("第二主成分", "Principal component 2"),
    "model": ("模型", "Model"),
    "quality_anomaly_non_gold": ("二、三级轨迹识别", "Tier 2 and 3 detection"),
    "droid_episode_success": ("DROID 任务成功预测", "DROID success prediction"),
    "LogisticRegression": ("逻辑回归", "Logistic regression"),
    "RandomForest": ("随机森林", "Random forest"),
    "accuracy": ("准确率", "Accuracy"),
    "macro_f1": ("宏平均 F1", "Macro F1"),
    "auc_roc": ("ROC AUC", "ROC AUC"),
    "window_end": ("窗口结束时间", "Window end"),
    "robot_id": ("机器人编号", "Robot ID"),
    "alert_level": ("告警级别", "Alert level"),
    "alert_reason": ("告警原因", "Alert reason"),
    "max_jerk": ("最大加加速度", "Max jerk"),
    "ALL": ("全部", "All"),
    "CRITICAL": ("严重", "Critical"),
    "WARNING": ("警告", "Warning"),
    "NORMAL": ("正常", "Normal"),
    "healthy": ("正常", "Healthy"),
    "time_discontinuity": ("时间不连续", "Time discontinuity"),
    "high_idle_ratio": ("空闲帧占比过高", "High idle ratio"),
    "high_jerk_spikes": ("加加速度尖峰过多", "Frequent jerk spikes"),
    "abnormal_duration": ("时长异常", "Abnormal duration"),
    "high_jerk_spike": ("加加速度尖峰", "Jerk spike"),
    "telemetry_stall": ("运动停滞", "Motion stall"),
    "jitter_and_stall": ("抖动与停滞", "Jitter and stall"),
    "ok": ("正常", "Normal"),
    "Gold": ("一级", "Tier 1"),
    "Silver": ("二级", "Tier 2"),
    "Reject": ("三级", "Tier 3"),
    "High-Idle Hesitation": ("高空闲率迟滞", "High-Idle Hesitation"),
    "High-Jerk Dynamic Motion": ("高加加速度动态运动", "High-Jerk Dynamic Motion"),
    "Short / Compact Trajectory": ("短程紧凑轨迹", "Short / Compact Trajectory"),
    "Standard Smooth Manipulation": ("标准平稳操作", "Standard Smooth Manipulation"),
    "Stage": ("处理阶段", "Stage"),
    "Frames": ("帧数", "Frames"),
    "Tier": ("质量等级", "Tier"),
    "Episodes": ("轨迹数", "Episodes"),
    "Percentage": ("占比 (%)", "Share (%)"),
    "Metric": ("评价指标", "Metric"),
    "Score": ("评分", "Score"),
    "Feature": ("特征", "Feature"),
    "Importance": ("重要性", "Importance"),
    "parquet_uncompressed": ("Parquet 未压缩", "Parquet uncompressed"),
    "parquet_snappy": ("Parquet Snappy", "Parquet Snappy"),
    "parquet_zstd": ("Parquet Zstd", "Parquet Zstd"),
    "csv": ("CSV", "CSV"),
    "jsonl": ("JSONL", "JSONL"),
    "format": ("存储格式", "Format"),
    "size_mib_mean": ("平均大小 (MiB)", "Mean size (MiB)"),
    "query_s_mean": ("平均查询耗时 (s)", "Mean query time (s)"),
    "scan_files_mean": ("平均扫描文件数", "Mean files scanned"),
    "config": ("配置", "Configuration"),
    "layout": ("分区方式", "Layout"),
    "hive_partitioned": ("Hive 分区", "Hive partitioned"),
    "unpartitioned": ("无分区", "Unpartitioned"),
    "mode": ("缓存模式", "Cache mode"),
    "cached": ("启用缓存", "Cached"),
    "uncached": ("未启用缓存", "Uncached"),
    "partitions": ("分区数", "Partitions"),
    "elapsed_s_mean": ("平均耗时 (s)", "Mean elapsed time (s)"),
    "target_rows_per_s": ("目标速率 (行/s)", "Target rate (rows/s)"),
    "query_total_s_mean": ("查询总耗时", "Query time"),
    "fill_s_mean": ("填充缓存耗时", "Cache fill time"),
    "producer_rows_per_s_mean": ("生产端速率", "Producer rate"),
    "spark_processed_rows_per_s_mean": ("Spark 处理速率", "Spark processing rate"),
    "spark_batch_duration_ms_mean": ("微批次耗时", "Micro-batch duration"),
    "delivery_to_completion_ms_mean": ("端到端延迟", "End-to-end latency"),
    "variable": ("指标", "Metric"),
    "value": ("数值", "Value"),
    "Experiment 1 — Storage Format Jobs (Spark Web UI)": (
        "实验 1 · 存储格式作业（Spark Web UI）",
        "Experiment 1 — Storage Format Jobs (Spark Web UI)",
    ),
    "Experiment 2 — Partition Pruning & Pushdown SQL Plan": (
        "实验 2 · 分区裁剪与谓词下推 SQL 计划",
        "Experiment 2 — Partition Pruning & Pushdown SQL Plan",
    ),
    "Experiment 3a — Cache & Shuffle Partitions Jobs": (
        "实验 3a · 缓存与 Shuffle 分区作业",
        "Experiment 3a — Cache & Shuffle Partitions Jobs",
    ),
    "Experiment 3b — 100k–3M Frame ETL Scaling Jobs": (
        "实验 3b · 10 万至 300 万帧 ETL 扩展作业",
        "Experiment 3b — 100k–3M Frame ETL Scaling Jobs",
    ),
    "Experiment 4 — Structured Streaming Query Execution": (
        "实验 4 · 结构化流处理查询执行",
        "Experiment 4 — Structured Streaming Query Execution",
    ),
}


@dataclass(frozen=True)
class Translator:
    zh: bool = False

    def __call__(self, chinese: str, english: str) -> str:
        return chinese if self.zh else english

    def label(self, key: str) -> str:
        if not isinstance(key, str):
            return key
        if self.zh and key.startswith("Mixed Behavior Cluster "):
            return "混合行为簇 " + key.removeprefix("Mixed Behavior Cluster ")
        pair = _LABELS.get(key)
        return self(*pair) if pair else key

    @property
    def labels(self) -> dict[str, str]:
        """Plotly Express uses these for axes, legends and hover text."""
        return {key: self(*pair) for key, pair in _LABELS.items()}

    def categories(self, frame: pd.DataFrame, *columns: str) -> pd.DataFrame:
        """Translate display copies only. Preserve the raw catalog for selections."""
        return frame.assign(**{col: frame[col].map(self.label) for col in columns if col in frame})

    def table(self, frame: pd.DataFrame, *categories: str) -> pd.DataFrame:
        return self.categories(frame, *categories).rename(columns=self.label)
