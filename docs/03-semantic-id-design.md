# Semantic ID（RQ-Kmeans）设计

用 3 层 × 256 codebook 的残差量化（RQ-Kmeans）语义 ID，替代 4 个序列域叶子（fid38/69/47/23）的 DoubleHash / 超大 Embedding 表。设计对齐工业范式 TIGER（NeurIPS 2023）与 OneRec（2025）。

## 动机

domain_b（fid69，143M vocab）和 domain_c（fid47，278M vocab）原先用 DoubleHash（50W bucket × 2 表 × emb_dim=64 ≈ 64M 参数/域）。两个问题：

1. 参数巨大（共 128M），却靠 hash collision 牺牲表达力。
2. 与"每 epoch reset embedding"策略冲突——MLM 的 contrastive / hash_ce target 就是 embedding 表本身，reset 后变随机噪声。

## 方案

- **离线**：对每个 leaf_id 收集其 sideinfo（实测 100% N:1 决定关系），做 3 层残差 K-means，每层 256 簇，得到每个 leaf 的 `(c1, c2, c3) ∈ [0,256)³`。
- **在线**：`SemanticIDEmbedding(leaf_id) = table_0[c1] + table_1[c2] + table_2[c3]`
  - 三张小 `nn.Embedding(256, 64)` 共 ~49K 参数（vs DoubleHash 64M，缩 ~1300×）。
  - 容量 `256³ = 16M` unique ID。
  - 与 reset 完全兼容：三张小表跟随每 epoch reinit；leaves/codes 是 buffer 不动。

## 超参数

- num_levels = 3，num_clusters = 256，emb_dim = 跟随主模型（64）。
- content vector：log1p + 列标准化。
- sideinfo 选取（依附率）：
  - seq_a（7 维）：[40,41,42,43,44,45,46]，96–100%
  - seq_b（11 维）：[70,71,72,73,74,75,76,77,78,79,88]，100%
  - seq_c（9 维，含父节点 fid29）：[29,30,31,32,33,34,35,36,37]，100%
  - seq_d（8 维）：[17,18,19,20,21,22,24,25]，**56–94%（最弱）**

> fid29 处理：不做硬层级（44K uniq 还需二次压缩），而是放进 content vector——标准化后判别力强，K-means 第一层会自然按 fid29 聚类。

## RQ-Kmeans 实测质量（3 层 × 256，content log1p + standardize）

| 域 | 初始 ‖X‖ | L1 残差 | L2 残差 | L3 残差 | 复原率 | codebook 满载率 |
|---|---|---|---|---|---|---|
| seq_a | 2.25 | 0.16 | 0.05 | 0.02 | **99.1%** | 256×3 / 256×3 |
| seq_b | 4.02 | 0.44 | 0.21 | 0.13 | 96.8% | 256×3 / 256×3 |
| seq_c | 4.87 | 0.31 | 0.15 | 0.09 | 98.2% | 256×3 / 256×3 |
| seq_d | 2.54 | 0.31 | 0.12 | 0.06 | 97.7% | 256×3 / 256×3 |

所有 4 域三层 256/256 全利用，复原率 96.8%–99.1%。seq_d 单 sideinfo 依附弱，但 8 维联合 RQ 仍达 97.7%——K-means 抗噪能力强，依附弱 ≠ 不可量化。

## 参数收益（全 4 域实测 unique）

| 域 | 实测 unique | 改前（估） | 改后 Semantic ID | 节省 |
|---|---|---|---|---|
| seq_a (fid38) | 831K | nn.Embedding ≈ 53M | 49K | −99.9% |
| seq_b (fid69) | 77.4M | DoubleHash 64M | 49K | −99.9% |
| seq_c (fid47) | 109.1M | DoubleHash 64M | 49K | −99.9% |
| seq_d (fid23) | 623K | nn.Embedding 42M | 49K | −99.9% |
| **总计** | **187.9M** | **≈223M 学习参数** | **196K** | **−223M** |

## MLM 4 种模式（全部 reset-safe）

| 模式 | 触发条件 | target | 与 reset 兼容 |
|---|---|---|---|
| **ce** | vocab ≤ 10K | one-hot，独立 Linear head | ✅ |
| **semantic_id** | embedding 是 SemanticIDEmbedding | 离线 RQ code (c1,c2,c3)，3 × CE | ✅ |
| **hash_codes** | 10K < vocab ≤ 10M，非 DoubleHash | 3 个固定 prime hash code × 256 桶，3 × CE | ✅ |
| **hash_ce**（legacy） | DoubleHash 特征 | DoubleHash emb 表行 | ❌ |

启用 Semantic ID 后：fid69/fid47 → semantic_id；中基数 fid → hash_codes；低基数 fid → ce。**全部与 reset 兼容，彻底摆脱"对随机 embedding 做 contrastive"的陷阱。**

hash_codes 细节：3 个 prime (2654435761, 40503, 4294967291)，每层 256 桶，`target_code_k = (id * prime_k + 17*(k+1)) % 256`。

## MLM 辅助任务的 dense 分头

三个并列辅助任务（user_int CE / item_int CE / user_dense cosine 回归）各用独立 `aux_proj`（Linear → LN → SiLU），避免共享 dense 时三个不同优化方向互相拉扯。

## 调用流程

```bash
# 步骤 1：离线训 codebook（一次性）
python3 train_semantic_id.py \
    --data_dir $TRAIN_DATA_PATH \
    --out_dir   $CKPT_PATH/semantic_id_codebooks

# 步骤 2：训模型时启用
SEMANTIC_ID_DIR=$CKPT_PATH/semantic_id_codebooks python3 train.py
# 或 --semantic_id_dir 命令行参数
```

未设置 `SEMANTIC_ID_DIR` 或 npz 不存在时，自动回退 DoubleHash。

## 已知限制

1. 依赖 sklearn（`train_semantic_id.py` 用 MiniBatchKMeans）。
2. 未见 leaf 的处理：fallback 到 code (0,0,0) 的零向量。序列侧冷启动比例低（seq_a/d <1%，seq_b/c 6–9% token），可接受。
3. codebook 与训练数据耦合：换训练数据需重训 codebook。
4. content vector 取 sideinfo 首次出现值——因 sideinfo 与 leaf 100% 决定关系，"首次"与"任一次"等价。
