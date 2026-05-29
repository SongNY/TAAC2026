# HyFormer + MLM

**AUC = 0.846681**

PCVRHyFormer：4 个行为序列域独立 evolution + query decoding 的混合 Transformer，配合 4 域 Semantic ID、MLM 联合训练、per-domain 时间 FiLM gate 与 SeqGate。

## 架构要点

- **4 序列域独立编码**：seq_a/b/c/d 各自 evolution，再做 query decoding。
- **Semantic ID**（4 域全开）：fid38/69/47/23 用 3×256 RQ-Kmeans codebook，参数 −99.9%，与 epoch reset 兼容。详见 [`../docs/03-semantic-id-design.md`](../docs/03-semantic-id-design.md)。
- **MLM 联合训练**：4 种 reset-safe mode（ce / semantic_id / hash_codes / hash_ce），per-domain mask 调度（0.30 → 实测 unseen floor，前 3 epoch 线性衰减）。
- **per-domain 时间特征**：每域独立的 hour / dow / time_bucket embedding，经 FiLM gate（条件于 sideinfo + time_emb），β 用 `tanh` squash、init=−0.4。
- **SeqGate（NLIR-lite）**：per-domain 门控。
- **UE 拆分 + count_pair 加权**：user_dense 拆 UE（fid61/87/89-91）与 count（fid62-66），count 与同名 user_int 做 alpha 加权。
- **AMP bf16**；reinit_cardinality_threshold=1000（保护低基数语义）。

## 配置

```python
ns_tokenizer_type = 'rankmixer'
user_ns_tokens = 5; item_ns_tokens = 2; num_queries = 2
emb_skip_threshold = 1_000_000
use_amp = True
seq_max_lens = 'seq_a:512,seq_b:512,seq_c:512,seq_d:512'
enable_semantic_id = True      # 4 域全开
batch_size = 512               # infer 256
aux_mlm_weight = 0.1           # MLM joint
unk_id_mask_rate = {'seq_a':0.006, 'seq_b':0.060, 'seq_c':0.085, 'seq_d':0.001}  # 按实测 unseen
num_epochs = 5; save_epoch_start = 3
```

> 注：所有 active config 在 `train.py` 的 `parse_args()` 之后以 `args.xxx = value` 强制覆盖，`run.sh` 保持原样。

## 文件

| 文件 | 作用 |
|---|---|
| `train.py` | 训练入口（含 override + schema 准备） |
| `model.py` | PCVRHyFormer + SemanticIDEmbedding + DoubleHash stub |
| `trainer.py` | AMP + MLM joint + per-domain mask 调度 + reinit |
| `pretrain_mlm.py` | MLMWrapper（4 mode head） |
| `train_semantic_id.py` | 离线 RQ-Kmeans codebook 训练（缓存命中即跳过） |
| `dataset.py` | parquet 加载，OOB clip → vocab_size（UNK 行） |
| `infer.py` | bf16 autocast 推理 + codebook 优先从 ckpt 加载 |
| `run.sh` | 启动脚本 |
| `ns_groups.json` | （可选）GroupNSTokenizer 的特征分组配置 |

## 运行

```bash
# 1) 离线训 codebook（一次性）
python3 train_semantic_id.py --data_dir $TRAIN_DATA_PATH --out_dir $CKPT/semantic_id_codebooks
# 2) 训练
SEMANTIC_ID_DIR=$CKPT/semantic_id_codebooks bash run.sh
# 3) 推理
python3 infer.py
```
