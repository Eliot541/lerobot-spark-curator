# LeRobot-Spark 阶段 5 扩展研究：系统深度优化与进阶 MLlib 消融报告

本报告针对阶段 4 实测中暴露的核心系统瓶颈与阶段 3 建模中的统计隐患，在相同云主机环境（Google Compute Engine `lerobot-spark-dev`，4 vCPU、16 GiB RAM、Ubuntu 22.04、PySpark 3.5.10、`local[4]`）下，补充完成 **5 组深度对照实验**。所有实验代码与输出独立归档于 `outputs/stage5_extensions/` 与 `outputs/figures/stage5_extensions/`，未修改或覆盖任何阶段 1–4 既有产物。

---

## 一、方向 1：Spark 系统瓶颈优化闭环与架构实证

### 1.1 Hive 小文件治理与 Parquet 布局优化闭环（100 万真实 Silver 帧）

**问题回顾**：阶段 4 基准暴露出按 `(dataset_name, task_index)` 进行细粒度 Hive 分区会产生 **2,336 个小文件与 2,338 个子目录**，尽管查询仅扫描 1 个文件（0.40 MiB），但端到端查询耗时反而从平铺布局的 `0.434 s` 暴涨至 `15.049 s`（慢 **34.7 倍**），瓶颈在于单机海量小文件的目录枚举与元数据发现开销。

**优化方案**：在同一份 1,000,000 帧真实 Silver 样本（`taco_play` + `droid_1_0_1`）与完全一致的筛选聚合查询（`taco_play`、`task_index=15`、四分位时间区间 `[1.067s, 3.267s]`，精准返回 1,462 帧）上，固定 `seed=42` 打乱 3 次重复顺序，对照两种工业界小文件治理方案：
- **优化 A（`opt_coarse_dataset_sorted`）**：粗粒度 `partitionBy("dataset_name")` + `repartitionByRange(16, "dataset_name", "task_index", "timestamp").sortWithinPartitions("task_index", "timestamp")`，彻底消除目录爆炸，并利用 Parquet Footer / RowGroup Min-Max 统计信息进行区间剪枝。
- **优化 B（`opt_dataset_task_bucket16`）**：有界基数哈希分桶 `task_bucket = pmod(task_index, 16)` + `partitionBy("dataset_name", "task_bucket")`，将目录与文件数硬上限锁定在 `≤ 32`，兼顾分区裁剪与零目录发现开销。

| 存储布局 | 落盘文件数 | 分区目录数 | 扫描文件数 | 选中扫描字节（MiB） | 扫描算子输出行 | 端到端均值 ± SD（秒） | 相对过度分区加速 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hive_dataset_task`（原过度分区瓶颈） | 2,336 | 2,338 | 1 | 0.40 | 2,838 | `15.049 ± 0.637` | 1.0× |
| `flat_sorted`（原平铺基线） | 16 | 0 | 16 | 138.80 | 30,388 | `0.434 ± 0.028` | 34.7× |
| **`opt_coarse_dataset_sorted`（优化 A）** | **17** | **2** | **4** | **31.68**（比平铺 **-77.2%**） | 54,201 | **`0.427 ± 0.074`** | **35.2×** |
| **`opt_dataset_task_bucket16`（优化 B）** | **32**（比原 Hive **-98.6%**） | **34** | **1** | **2.27**（比平铺 **-98.4%**） | **16,104**（比平铺 **-47.0%**） | **`0.429 ± 0.019`** | **35.0×** |

**工程结论**：有界哈希分桶将小文件数压缩 **98.6%**（2,336 → 32），将端到端耗时由 **15.049 s 压降至 0.429 s（提速 35.0 倍）**，同时扫描字节较平铺布局削减 **98.4%**（仅读取 1 个 2.27 MiB 文件）；粗粒度分区+区间排序在不改动查询条件的前提下即实现 **35.2 倍** 加速与 **77.2%** I/O 削减。

- 产物：[partition_optimization_summary.csv](partition_optimization_summary.csv) · [partition_optimization_trials.csv](partition_optimization_trials.csv) · [报告图](../figures/stage5_extensions/stage5_partition_optimization.png)

---

### 1.2 Catalyst 原生算子 vs. Pandas Arrow UDF vs. Python Row UDF（50 万真实帧）

为给本系统“纯 JVM Catalyst/Tungsten 零 Python UDF”架构卖点提供定量实证，在 500,000 帧真实 Silver 数据上，以三种执行引擎实现**逐行数值完全等价**（1,379 个任务分组全部校验通过）的多维动作向量 L2 范数（`action_vec`）、复合运动学能量与异常标记计算（3 次重复，随机顺序）：

| 执行引擎 | 任务分组数 | 端到端均值 ± SD（秒） | 处理吞吐（帧/秒） | 相对 Native SQL 耗时倍率 |
| --- | ---: | ---: | ---: | ---: |
| **`native_spark_sql`（Catalyst 高阶数组 `F.aggregate`）** | 1,379 | **`1.210 ± 0.196`** | **420,145** | **1.00×（最快）** |
| `python_row_udf`（单通道标准 Python UDF） | 1,379 | `3.231 ± 0.107` | 154,854 | 2.67× 慢 |
| `pandas_arrow_udf`（单通道 Struct Pandas Arrow UDF） | 1,379 | `6.220 ± 0.221` | 80,454 | 5.14× 慢 |

**系统洞见**：Native Spark SQL 比标准 Python Row UDF 快 **2.67×**，比单通道 Pandas Arrow UDF 快 **5.14×**。实测还揭示了一个具身智能场景的典型 Arrow 陷阱：当数据包含变长嵌套数组列（`ArrayType<Double>`，`action_vec`）时，Arrow 序列化需将其转为 Pandas `object` 列并逐元素构造 NumPy 数组，反而放大跨语言开销；而 Spark SQL 原生高阶数组函数 `F.aggregate` 全程停留在 Catalyst WholeStageCodegen 与 Tungsten 堆外内存，实现了最高吞吐。

---

### 1.3 自适应查询执行（AQE）应对跨数据集真实倾斜（226 万真实帧）

在真实多数据集倾斜池（`droid_1_0_1` 2,000,000 帧 vs `taco_play` 237,798 帧 vs `pusht` 25,650 帧，真实倾斜比 **78.0×**）与 Spark 默认 `spark.sql.shuffle.partitions=200` 条件下，运行数据集级统计 Join + Episode 级聚合任务（3 次重复），并捕获终态物理计划（`AdaptiveSparkPlan isFinalPlan=true`）：

| 模式 | 初始 Shuffle 分区 | AQE 终态分区 | `AQEShuffleRead` 次数 | 实际 Join 策略 | 耗时均值 ± SD（秒） | 吞吐（帧/秒） | 相对关闭加速 |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `aqe_off` | 200 | 200 | 0 | `SortMergeJoin` | `4.832 ± 1.318` | 489,808 | 1.00× |
| `aqe_on_coalesce_skew` | 200 | **2** | 2 | `SortMergeJoin` + 合并空分区 | `3.713 ± 0.930` | 632,809 | **1.30×** |
| **`aqe_on_full`** | 200 | **2** | 2 | **运行时动态转为 `BroadcastHashJoin`** | **`3.166 ± 0.505`** | **726,902** | **1.53×** |

**工程结论**：开启完整 AQE 后，Spark 在运行时自动将 200 个稀疏 Shuffle 分区动态合并为 **2 个紧凑分区**，并将静态 `SortMergeJoin` 运行时改写为 `BroadcastHashJoin`，端到端耗时降低 **34.5%**（提速 **1.53×**），标准差下降 **61.7%**。

- 产物：[udf_comparison_summary.csv](udf_comparison_summary.csv) · [aqe_skew_summary.csv](aqe_skew_summary.csv) · [aqe_plan_aqe_on_full.txt](aqe_plan_aqe_on_full.txt) · [报告图](../figures/stage5_extensions/stage5_udf_and_aqe.png)

---

## 二、方向 2：Spark MLlib 跨量纲消融、进阶建模与评分敏感性分析

### 2.1 跨机器人坐标系量纲偏差与按数据集 Z-Score 归一化消融（全量 21,679 条轨迹）

**隐患诊断**：6 个公开数据集采用异构坐标系与采样率（如 `pusht` 为像素坐标 `mean_speed = 100.9`、`path_length = 1,168`，而 `ur5`/`franka` 为米制坐标 `0.16–4.7`）。在全量 21,679 条轨迹上对比基线全局标准化（`global_log_zscore`）与 Spark Window 按数据集内 Z-Score 归一化（`per_dataset_log_zscore`）：

| 归一化方式 | K | Silhouette 轮廓系数 | `NMI(cluster, dataset)` ↓ | 数据集纯度 | PushT 孤立率 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `global_log_zscore`（原基线） | 3 | 0.6241 | 0.7076 | 90.61% | 0.0% |
| `global_log_zscore`（原基线） | 4 | 0.4706 | 0.5908 | 90.13% | 0.0% |
| `global_log_zscore`（原基线最优） | 5 | 0.6498 | **0.6893** | **91.15%** | **100.0%** |
| `global_log_zscore`（原基线） | 6 | 0.4184 | 0.5514 | 91.21% | 100.0% |
| `per_dataset_log_zscore`（改进） | 3 | 0.3045 | **0.0092** | 72.61% | **0.0%** |
| **`per_dataset_log_zscore`（改进最优）** | **4** | **0.3395** | **0.0104（-98.5%）** | **72.61%** | **0.0%** |
| `per_dataset_log_zscore`（改进） | 5 | 0.3313 | **0.0161（-97.7%）** | 72.61% | **0.0%** |
| `per_dataset_log_zscore`（改进） | 6 | 0.2906 | **0.0192** | 72.61% | **0.0%** |

**核心发现**：原基线在 `K=5` 的高轮廓系数（0.6498）很大程度上源于按机器人坐标系量纲划分（`NMI=0.6893`、`PushT` 206 条轨迹 100% 被孤立到单簇）；采用按数据集 Z-Score 后，`NMI` 暴降 **97.7%–98.5%**（降至 `0.0104`），纯度收敛到 DROID 自身占比基线 `72.61%`，真正聚出跨 6 种机器人共享的 4 类物理行为簇：
- **Cluster 0（40.95%，覆盖 6/6 数据集）**：标准平滑操作（均分 `91.66`，Gold 率 `99.61%`）；
- **Cluster 1（1.93%，覆盖 4/6 数据集）**：严重停滞犹豫簇（平均静止率高达 **`57.83%`**，均分 `74.90`，Gold 率仅 **`35.32%`**）；
- **Cluster 2（38.71%，覆盖 6/6 数据集）**：高频抖动操作（最高尖峰率 `1.25%`，Gold 率 `87.22%`）；
- **Cluster 3（18.41%，覆盖 6/6 数据集）**：长时程活跃操作（均值 `484.6` 帧，最低静止率 `3.28%`，Gold 率 `97.92%`）。

---

### 2.2 16 维物理运动学特征 + GBTClassifier + 类别加权 + 3 折交叉验证（15,741 条真实 DROID 成败标注）

在纯 Spark SQL 窗口算子中，直接从 451 万帧真实 DROID Silver 轨迹提取 **8 个新物理特征**：`net_displacement`（净位移）、`straightness_ratio`（轨迹直率/路径效率）、`z_span`（末端竖直跨度）、`p95_speed`（95 分位速度）、`speed_cv`（速度变异系数）、`jerk_peak_ratio`（Jerk 尖峰比）、`gripper_toggle_count`（夹爪开合切换次数）与 `gripper_range`（夹爪开合幅度）。在相同分层 80/20 划分（`seed=42`，训练集 12,661、测试集 3,080，正负比 `4.85:1`）上完成 5 模型受控消融：

| 模型配置 | 特征数 | 类别加权 | 3 折 CV | Accuracy | Macro-F1 | 失败类 Recall ↑ | 失败类 F1 ↑ | AUC-ROC ↑ | PR-AUC ↑ | 耗时（秒） |
| --- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LR_base8` | 8 | 否 | 否 | 0.8409 | 0.5864 | 15.26% | 0.2620 | 0.7011 | 0.8846 | 11.45 |
| `RF_base8`（原 Job 3 基线） | 8 | 否 | 否 | 0.8620 | 0.7091 | 37.02% | 0.4982 | 0.8730 | 0.9617 | 20.71 |
| `GBT_base8` | 8 | 否 | 否 | 0.8669 | 0.7385 | 44.91% | 0.5553 | 0.8823 | 0.9652 | 60.56 |
| **`RF_feat16_weighted`** | **16** | **是** | 否 | **0.8708** | **0.7889** | **67.02%** | **0.6575** | **0.8955** | **0.9703** | 30.05 |
| **`GBT_feat16_weighted_cv`** | **16** | **是** | **是** | 0.8425 | 0.7746 | **79.30%** | 0.6508 | **0.8981** | **0.9711** | 505.83 |

**关键提升与物理可解释性**：
1. 相比原 `RF_base8` 基线：**`GBT_feat16_weighted_cv`**（CV 最优超参 `maxDepth=4, maxIter=50`，验证集均值 AUC `0.8904`）将测试集 **AUC-ROC 推升至 `0.8981`（+2.51 pp）**、**PR-AUC 推升至 `0.9711`**，并将少数类**失败轨迹召回率从 `37.02%` 暴涨至 `79.30%`（+42.28 个百分点）**——仅凭纯运动学（零视觉/视频）即可拦截近八成真实失败演示；若追求最高综合均衡度，**`RF_feat16_weighted`** 取得最高 **Macro-F1 (`0.7889`, +7.98 pp)** 与最高 **失败类 F1 (`0.6575`, +15.93 pp)**，且仅耗时 30 秒。
2. **新特征主导贡献**：在最优 GBT 的 Top-9 重要特征中，**5 个为本阶段新增物理特征**——`gripper_toggle_count`（#3，9.12%）、`gripper_range`（#4，8.91%）、`net_displacement`（#5，7.60%）、`straightness_ratio`（#7，6.60%）、`speed_cv`（#9，4.20%），合计贡献 **36.4%** 总重要性，充分验证了抓取动作与路径效率对操作成败的物理决定性。

- 产物：[kmeans_normalization_ablation.csv](kmeans_normalization_ablation.csv) · [droid_model_ablation.csv](droid_model_ablation.csv) · [mllib_advanced_report.json](mllib_advanced_report.json) · [报告图](../figures/stage5_extensions/stage5_mllib_ablation.png)

---

### 2.3 质量评分权重与阈值敏感性分析（15,741 条真实 DROID 标签）

在真实 DROID 成败标注（总体成功率 `82.63%`）上系统扫参 **16 组权重单纯形配置**（默认 `0.35/0.30/0.20/0.15`、均权、`±0.10` 单维扰动及极端偏置）与 **8 档 Gold 分数阈值（65–90）**：

- **默认权重稳健性**：默认权重在 `Gold ≥ 80` 下保留 `97.26%` 轨迹，Gold 组真实成功率 **`84.47%`** vs Non-Gold 组 **`17.40%`**，成功率净提升 **`+67.07 pp`**，失败轨迹富集倍率高达 **`5.32×`**。
- **扰动稳定性**：所有 `±0.10` 权重扰动下，评分与默认排名的 **Spearman 秩相关系数均 `≥ 0.974`**，且 16 组配置全部保持正向成功率提升（`+11.57 pp` 至 `+70.35 pp`），证明可解释评分框架不依赖脆弱的超参微调。
- **物理校准建议**：适度提高活跃度权重（如 `smooth_minus_10: 0.25/0.35/0.23/0.17` 或 `active_dominant: 0.20/0.55/0.15/0.10`）可将原始分数对成败的 ROC-AUC 从 `0.6224` 提升至 **`0.6448–0.6655`**、失败富集倍率提至 **`5.47×`**；反之过度加权平滑度（`smooth_dominant: 0.55/0.20`）会使提升骤降至 `+11.57 pp`。这印证了在真实遥操作中，**“停滞/犹豫”比“高频抖动”更强烈地指向任务失败**。
- **阈值权衡**：`Gold ≥ 80` 正好位于留存率与筛选纯度的最优拐点（留存 `97.26%`、富集 `5.32×`）；阈值提高到 `85` 时留存骤降至 `87.36%`、富集度反而滑落至 `2.91×`。

- 产物：[weight_sensitivity.csv](weight_sensitivity.csv) · [threshold_sensitivity.csv](threshold_sensitivity.csv) · [报告图](../figures/stage5_extensions/stage5_weight_sensitivity.png)

---

## 三、方向 3：VLA 新数据集（`libero_plus`）即插即用扩展与 Sim-vs-Real 物理对比

### 3.1 零核心代码改动接入 224 万帧 VLA 基准数据集

为验证本平台 Bronze → Silver → Gold 契约的声明式扩展能力，仅在 `config/datasets.yaml` 中新增 20 行 `libero_plus`（`lerobot/libero_plus`，Franka Panda 20 Hz）字段映射，**未改动任何一行核心 ETL 或评分代码**，直接复用生产级 `inspect_schema`、`job1_etl_clean` 与 `job2_quality_scoring` 完成全量接入：

- **Schema 校验**：`VALID`（2 个无视频 Parquet 分片，101.64 MiB，40 个操作任务，0 字段缺失或越界）。
- **端到端清洗**：`2,238,036` 帧 / `14,347` 条轨迹在 **123.18 s** 内完成清洗与运动学计算（**18,169 帧/秒**，0 损坏帧、0 重复帧、0 时序断裂）。
- **平台总规模跃升**：全平台由原先 6 个数据集（`5,517,057` 帧 / `21,679` 条轨迹）平滑扩展至 **7 个数据集、`7,755,093` 帧（+40.6%）、`36,026` 条轨迹（+66.2%）**。
- **质量分层**：`libero_plus` 取得 **99.93% Gold**（均值 `89.06` 分，居 7 个数据集首位）、`0.07% Silver`、`0.0% Reject`。

### 3.2 真机遥操作（DROID）vs. VLA 仿真基准（LIBERO-Plus）物理分布鸿沟

采用量纲自适应的夹爪切换阈值（各数据集 `P99-P01` 夹爪跨度的 5%，公平对齐 DROID `[0, 1]` 归一化夹爪与 LIBERO `[0, 0.039m]` 米制指宽），在全量 `14,347` 条 LIBERO-Plus 与 `15,741` 条 DROID 轨迹上定量揭示 Sim-to-Real 物理分布差异：

| 物理 / 运动学指标 | LIBERO-Plus（VLA 基准，14,347 条） | DROID（真机遥操作，15,741 条） | 物理对比解读 |
| --- | ---: | ---: | --- |
| 平均静止发呆率（`mean_idle_pct`） | **`0.20%`** | **`6.64%`** | 真机人类遥操作的犹豫停滞高达仿真基准的 **33.2 倍** |
| 平均轨迹帧长（`mean_ep_len`） | `156.0` 帧 | `287.0` 帧 | VLA 基准任务更紧凑（缩短 45.6%） |
| 平均路径直率（`straightness_ratio`） | **`0.3220`** | `0.2754` | VLA 轨迹更干脆高效（高 **+16.9%**，总路径少 30.1%） |
| 平均夹爪切换次数（`gripper_toggles`） | **`13.10` 次** | **`28.34` 次** | 真机存在 **2.16 倍**的反复试探与重抓抖动 |
| 平均末端速度 / 中位 P95 Jerk | `2.19 m/s` / `927.9` | `0.62 m/s` / `163.5` | 20 Hz 仿真控制器响应更高频干脆 |

- 产物：[vla_quality_comparison.csv](vla_quality_comparison.csv) · [vla_sim_vs_real_kinematics.csv](vla_sim_vs_real_kinematics.csv) · [vla_libero_plus_report.json](vla_libero_plus_report.json) · [报告图](../figures/stage5_extensions/stage5_vla_libero_comparison.png)

---

## 四、方向 4：Structured Streaming 极限饱和拐点与乱序 Watermark 实测

### 4.1 高负载吞吐天花板与延迟饱和拐点（5,000 → 150,000 行/秒，3 次重复）

针对阶段 4 报告中“500–5,000 行/秒尚未触及单机延迟拐点”的未决问题，使用预序列化极速 JSON 回放器在 `5k / 25k / 75k / 150k 行/秒` 四档下连续发布 20 个微批文件（最高单次 150 万帧），精准测出 4 vCPU 云主机的流式处理饱和拐点：

| 目标速率（行/秒） | 实发速率均值（行/秒） | Spark 有效处理吞吐（行/秒） | 微批均值（ms） | 交付至完成均值（ms） | 最大单文件延迟（ms） | 峰值积压文件数 | 停发后清空（s） |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5,000 | 5,000 | `4,491 ± 145` | `1,119` | **`1,670 ± 167`** | `2,124` | `2.67` | **`2.04`** |
| 25,000 | 24,986 | `22,437 ± 587` | `1,292` | **`1,935 ± 195`** | `2,556` | `3.00` | **`1.90`** |
| **75,000（拐点）** | 75,188 | **`51,613 ± 16,530`** | **`2,508`** | **`5,883 ± 4,311`**（跃升 **3.0×**） | `7,957` | **`7.67`** | **`6.92`**（跃升 **3.6×**） |
| **150,000（饱和）** | 149,307 | **`79,803 ± 20,163`**（4 核天花板） | **`2,945`** | **`6,939 ± 1,689`**（**4.2×**） | **`12,083`** | **`9.00`** | **`10.83`**（**5.3×**） |

**系统结论**：在 `≤ 25,000 行/秒` 区间，Spark 保持近似线性消费与 `< 2s` 稳定端到端延迟；进入 `75,000 行/秒` 后明显越过饱和拐点，延迟跳升 **3.0×**、积压飙升至 7.7 个文件；在 `150,000 行/秒` 极限负载下触及单机 ~80k 行/秒处理天花板，但全部 150 万帧仍以 **100% 精确对齐、零丢数**完成清空。

### 4.2 乱序事件 Event-Time + Watermark 语义与状态内存权衡（`2s / 5s / 10s`）

在生产级 `build_monitoring_query_df`（2 秒窗口、1 秒滑动）上同步注入精确已知数量的准时事件（`0s` 延迟，1,000 条）、中度迟到事件（`5.2s` 延迟，500 条）与严重迟到事件（`9.5s` 延迟，500 条），实测三档 Watermark 的精确截断语义与 Spark State Store 峰值内存占用：

| Watermark 延迟 | 准时事件 (`0s`) 接收率 | 中度迟到 (`5.2s`) 接收率 | 严重迟到 (`9.5s`) 接收率 | Spark 水位线丢弃窗口数 | State Store 峰值状态行（内存开销） |
| :---: | ---: | ---: | ---: | ---: | ---: |
| **`2 seconds`** | **100.0%** | **0.0%**（全丢弃） | **0.0%**（全丢弃） | 20 | **6**（1.00×） |
| **`5 seconds`（生产默认）** | **100.0%** | **100.0%**（全补算） | **0.0%**（全丢弃） | 10 | **10**（1.67×） |
| **`10 seconds`** | **100.0%** | **100.0%**（全补算） | **100.0%**（全补算） | 0 | **22**（**3.67×**） |

**工程结论**：三档 Watermark 呈现出完美的阶梯式截断语义，同时直观揭示了流式系统的核心权衡——将 Watermark 从 `2s` 放宽至 `10s` 虽然实现 100% 迟到数据召回，但会使 State Store 状态行数膨胀 **3.67 倍**；生产默认的 `5s` Watermark 在覆盖中度网络抖动（`5.2s`）与控制状态内存（仅 1.67×）之间取得了最佳平衡。

- 产物：[streaming_saturation_summary.csv](streaming_saturation_summary.csv) · [streaming_watermark_verification.csv](streaming_watermark_verification.csv) · [报告图](../figures/stage5_extensions/stage5_streaming_saturation_watermark.png)

---

## 五、复现命令与测试核验

```bash
# 1. 运行全套单元测试（12 项原测试 + 7 项阶段 5 新测试 = 19 passed）
pytest -q

# 2. 复现方向 1：分区优化闭环 + UDF 与 AQE 基准
python -m src.benchmarks.bench_partition_optimization --silver-dir <SILVER_DIR> --output-dir outputs/stage5_extensions
python -m src.benchmarks.bench_udf_and_aqe --mode all --silver-dir <SILVER_DIR> --output-dir outputs/stage5_extensions

# 3. 复现方向 2：跨量纲消融、16 维 GBT+CV 与权重敏感性分析
python -m src.spark_jobs.job5_mllib_advanced --episode-catalog /srv/lerobot/v1/dashboard_cache/episode_catalog.parquet --silver-dir <SILVER_DIR> --output-dir outputs/stage5_extensions

# 4. 复现方向 3 & 4：VLA libero_plus 接入与流式饱和拐点/Watermark 验证
python -m src.spark_jobs.job6_vla_extension --raw-dir /srv/lerobot/v1/raw --output-dir outputs/stage5_extensions
python -m src.benchmarks.bench_streaming_stress_watermark --mode all --silver-dir <SILVER_DIR> --output-dir outputs/stage5_extensions

# 5. 重新渲染全部 6 张 300 DPI PNG 与矢量 PDF 图表
python -m src.benchmarks.plot_stage5_extensions --input-dir outputs/stage5_extensions --figure-dir outputs/figures/stage5_extensions
```
