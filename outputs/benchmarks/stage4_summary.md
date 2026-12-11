# LeRobot Spark 阶段 4 实测报告

基准环境为 Google Compute Engine `lerobot-spark-dev`，4 vCPU、16 GiB、100 GB Balanced Persistent Disk，Spark 3.5.10 以 `local[4]` 运行。每个配置重复三次，按种子 42 打乱同一轮中的配置顺序。表中用时为三次均值，逐次数据及样本标准差见 CSV。完整复现命令、筛选口径和产物索引见 [实验方法](methods.md)。

## 1. 存储格式与压缩

同一百万帧 Silver 数据、同一按任务聚合。所有布局返回相同结果。

| 格式 | 落盘大小（MiB） | CSV 大小 ÷ 该格式大小 | 查询均值（秒） |
| --- | ---: | ---: | ---: |
| CSV | 575.31 | 1.00 | 6.219 |
| JSONL | 875.19 | 0.66 | 7.452 |
| Parquet Uncompressed | 187.20 | 3.07 | 0.645 |
| Parquet Snappy | 137.38 | 4.19 | 0.772 |
| Parquet Zstd | 98.17 | 5.86 | 0.815 |

Zstd 占用空间最小。未压缩 Parquet 在该列聚合中查询均值最低。计时包含打开布局与聚合，并以查询结果回到驱动程序为终点。

[逐次 CSV](storage_format_trials.csv) · [均值 CSV](storage_format_summary.csv) · [报告图](../figures/stage4_storage_format.png) · [Spark UI](../figures/spark_ui/storage_format_live_jobs.png)

## 2. Hive 分区裁剪与 Parquet 谓词下推

筛选 `taco_play` 的任务 15，时间戳范围约 1.067–3.267 秒。四个配置均返回 1,462 帧。

| 布局 | 谓词下推 | 端到端均值（秒） | 扫描文件 | 选中文件大小（MiB） | 扫描算子输出行 |
| --- | --- | ---: | ---: | ---: | ---: |
| 平铺 | 关 | 0.739 | 16 | 138.74 | 1,000,000 |
| 平铺 | 开 | 0.448 | 16 | 138.74 | 20,000 |
| Hive 分区 | 关 | 12.921 | 1 | 0.40 | 2,838 |
| Hive 分区 | 开 | 12.901 | 1 | 0.40 | 2,838 |

在平铺布局中，开启下推后扫描算子输出行数减少 98%。Hive 布局按数据集和任务分成 2,323 个数据文件，查询实际只读到 1 个 Hive 分区、1 个文件。Hive 的约 12.9 秒端到端用时包含打开整棵分区目录。Spark UI 中该次聚合执行本身约为 0.2 秒，提示文件发现与元数据准备是这组单机对照的主要成本。

[逐次 CSV](partitioning_trials.csv) · [均值 CSV](partitioning_summary.csv) · [查询范围和文件数](partitioning_sample.json) · [报告图](../figures/stage4_partitioning.png) · [Spark SQL 扫描证据](../figures/spark_ui/partitioning_live_sql.png)

## 3. 缓存、Shuffle 并行度与 ETL 扩展性

- **缓存**。百万帧上三条质量统计查询的总均值为未缓存 **1.941 秒**，已缓存 **3.011 秒**。缓存构建平均 **6.255 秒**，计入构建的缓存方案总用时 **9.267 秒**。这组三条查询没有观察到缓存加速。
- **Shuffle**。固定数据量并关闭 AQE，4、16、64、200 分区用时依次为 **0.324、0.364、0.771、1.243 秒**。四档均输出 6,328 个 Episode 分组。
- **扩展性**。完整生产 Bronze → Silver ETL 覆盖完整性清洗、去重、原生窗口运动学、Parquet 落盘和回读。三次试次均成功写出各自的输入帧数。

| DROID Bronze 输入帧数 | 完整 ETL 均值（秒） | 样本标准差（秒） | 吞吐均值（帧/秒） |
| ---: | ---: | ---: | ---: |
| 100,000 | 15.11 | 0.68 | 6,627 |
| 500,000 | 36.17 | 1.99 | 13,851 |
| 1,000,000 | 57.09 | 8.86 | 17,779 |
| 3,000,000 | 130.40 | 8.80 | 23,075 |

[缓存逐次 CSV](cache_trials.csv) · [Shuffle 逐次 CSV](shuffle_trials.csv) · [ETL 逐次 CSV](etl_scaling_trials.csv) · [报告图](../figures/stage4_cache_parallel_scaling.png) · [300 万帧 Spark UI](../figures/spark_ui/etl_scaling_live_jobs.png)

## 4. Structured Streaming 遥测吞吐与延迟

三个目标速率各回放三次，每次 30 个 JSON 文件。九次共发布 **337,500 帧**，Spark 逐批计数全部对齐。表中处理吞吐按每次实际处理行数除以非空微批执行时间之和计算。交付至完成延迟从文件原子发布时刻量到该文件所在微批估算的完成时刻。

| 目标（行/秒） | 发布均值（行/秒） | Spark 输入均值（行/秒） | Spark 处理均值（行/秒） | 微批均值（毫秒） | 交付至完成均值（毫秒） | 峰值待处理文件均值 | 停止发布后清空均值（秒） |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | 499.94 | 478.77 | 469.14 | 1,131.91 | 1,728.87 | 2.67 | 1.87 |
| 2,000 | 1,999.15 | 1,930.82 | 1,917.41 | 1,315.32 | 2,052.10 | 3.67 | 2.14 |
| 5,000 | 4,991.18 | 4,841.68 | 4,918.77 | 1,121.53 | 1,695.64 | 3.00 | 1.58 |

在每档约 15 秒的发布窗口中均出现短时队列，停止发布后均完成清空。最高档实发约 4,991 行/秒，有效处理约 4,919 行/秒。当前三档的延迟与积压均值未表现出随输入速率单调增加的拐点，结果适用于本次短时回放。

[逐次 CSV](streaming_latency_trials.csv) · [逐微批 CSV](streaming_batch_progress.csv) · [均值 CSV](streaming_latency_summary.csv) · [报告图](../figures/stage4_streaming_latency.png) · [5,000 行/秒 Spark UI](../figures/spark_ui/streaming_latency_live_query.png)

## 核验与归档

共核验 66 条正式试次、5 份压缩 Spark event log，以及每个配置的三个重复编号、均值和样本标准差。云端现有测试为 **8 passed**。原始日志见 [logs](logs/)，正式结束时间见 [run_completed_utc.txt](run_completed_utc.txt)，源码及配置校验和见 [source.sha256](source.sha256)。
