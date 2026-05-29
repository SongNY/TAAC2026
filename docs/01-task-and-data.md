# 任务定义与数据结构

post-click CVR（点击后转化率）预测。给定用户特征、广告/物料特征以及 4 个行为序列域，预测用户在点击后是否会发生转化。

## 任务定义

- 二分类：未转化 vs 转化
- 评估指标：**AUC**
- 正样本率（CVR）≈ 10%~12%
- 每个 user 在数据集中只有 1 条样本（无用户重复）

## 数据规模

| | Train | Test |
|--|-------|------|
| 样本数 | 2,099,956 | 523,244 |
| 时间范围 | 02/28 08:35 ~ 03/04 09:49 | 03/04 01:49 ~ 03/04 06:49 |
| 时间跨度 | **4.1 天** | **5 小时** |
| Unique users | 2,099,956（1 条/人） | 523,244（1 条/人） |
| Unique items | 231,479 | 106,627 |
| CVR rate | 10.17%（213,518） | 无标签 |
| parquet files | 1000 | 200 |

- Test 紧接 Train 之后（train max_ts 与 test min_ts 仅差 1 秒）→ 这是**时间切分**而非随机切分。
- 因此随机切分的离线 valid 会与 train 同分布、偏乐观；时间切分更能反映真实泛化。

## 特征构成

| 类型 | 数量 | 说明 |
|------|------|------|
| user_int | 46 | 离散特征，部分是 array 多值 |
| item_int | 14 | 离散特征（fid5–16, 81–85） |
| user_dense | 10 | 稠密特征，总维 ≈ 623，其中 fid62–66 值域可达千万级、未归一化 |
| 行为序列 | 4 域 | domain_a / b / c / d，每个 position 内含多个 fid |

- item 侧特征**不出现在行为序列**中（fid 编号体系完全不同）。
- user_dense 中 fid61/87 是预训练向量（稳定），fid89–91 是正交化编码（稳定），fid62–66 是计数类（分布漂移大，需 log1p）。

## 序列域主 ID 与基数

| 域 | 主 ID fid | 全量 unique（实测） | Embedding 方式 |
|----|----------|------|---------------|
| seq_a | fid38 | 831,189 | Semantic ID（3×256 RQ-Kmeans） |
| seq_b | fid69 | 77.4M | Semantic ID / DoubleHash（老版本） |
| seq_c | fid47 | 109.1M（父节点 fid29 8.2M 被 skip） | Semantic ID / DoubleHash（老版本） |
| seq_d | fid23 | 622,880 | 普通 Embedding |

## 关键约束（竞赛平台）

- **训练**：80GB VRAM
- **推理**：19GB VRAM（H20 / Hopper），30 分钟超时，约 52W 样本
- 每天 3 次 eval 提交（15:59:59 AOE 重置）
- 单模型，**不允许 ensemble**
- 训练 / 推理共享缓存配额

## Train/Test 分布偏移总结

1. **Dense fid62–66**：test max 比 train 大 37%~124%（计数类长尾），log1p 可缓解。
2. **domain_d 序列长度**：test median 明显更短（2680 → 1637），截断到固定长度后影响消失。
3. **Item int fid11/16/7/12/8**：test 出现 train 未见过的新 ID（冷启动）。
4. **User int fid3/56/66**：test 有少量新 ID。
5. **预训练向量 fid61/87 与编码特征 fid89–91**：train/test 分布高度一致，是稳定信号。

> 建模启示：用时间切分做 validation；对 fid62–66 做鲁棒归一化（log1p +可选 RobustScaler）；item 侧 embedding 需要冷启动处理（UNK 行 + mask 训练）。
