# PCVR-TokenFormer

post-click CVR（点击后转化率）预测的三个模型版本与配套数据分析。任务来自一个广告转化预测竞赛：给定用户特征、广告物料特征与 4 个行为序列域，预测用户点击后是否转化（二分类，指标 AUC）。

## 模型版本

| 目录 | 模型 | AUC | 一句话 |
|---|---|---|---|
| [`hyformer-mlm/`](hyformer-mlm/) | HyFormer + MLM | 0.846681 | 4 域独立编码 + Semantic ID + MLM 联合训练 + 时间 FiLM gate |
| [`tokenformer/`](tokenformer/) | **TokenFormer** | **0.849059** | 统一 token 序列 + per-field F 段 + 序列按时间排序 + user_dense 融合 token + V fused token |
| [`tokenformer-nsp-mlm/`](tokenformer-nsp-mlm/) | TokenFormer + NSP + vMLM/fMLM | — | 在 TokenFormer 上加 F-MLM / V-MLM / T-NSP 三类自监督 aux loss |

三个版本演进关系：HyFormer+MLM（0.8467）→ TokenFormer 把所有特征统一成 token 序列（0.8491）→ 在 TokenFormer 上叠加预训练式 aux loss。

## 核心方法

- **Semantic ID（RQ-Kmeans）**：4 域高基数叶子 ID（最高 278M vocab）用 3×256 残差量化 codebook 表示，参数 −99.9%，且与"每 epoch reset embedding"策略兼容。
- **MLM / NSP 联合训练**：4 种 reset-safe MLM mode；TokenFormer 版进一步加 F-MLM / V-MLM / T-NSP。
- **序列按时间排序交错**：4 域 concat 后按 timestamp 排序，消除 cross-domain 串接的怪异 causal inductive bias。
- **冷启动处理**：未见 ID 走统一 UNK 行 + NS fid mask 训练，训练 / 推理一致。
- **AMP bf16**：训练与推理均用 autocast。

## 文档

| 文档 | 内容 |
|---|---|
| [docs/01-task-and-data.md](docs/01-task-and-data.md) | 任务定义、数据规模、特征构成、约束、train/test 分布偏移 |
| [docs/02-sequence-fid-hierarchy.md](docs/02-sequence-fid-hierarchy.md) | 4 序列域 fid 层级与叶子/sideinfo 依附关系 |
| [docs/03-semantic-id-design.md](docs/03-semantic-id-design.md) | Semantic ID（RQ-Kmeans）完整设计与参数收益 |
| [docs/04-data-distribution-analysis.md](docs/04-data-distribution-analysis.md) | 逐 fid 基数 / unseen 比例 / dense 分布漂移实测 |
| [docs/05-sequence-time-budget.md](docs/05-sequence-time-budget.md) | 序列时间预算分析与 time-budget 改造方向 |
| [docs/06-experiment-log.md](docs/06-experiment-log.md) | 里程碑、失败教训、通用工程要点 |

## 代码结构（每个版本一致）

```
train.py             训练入口（active config 在 parse_args 后强制覆盖）
model.py             PCVRHyFormer + SemanticIDEmbedding
tokenformer.py       TokenFormerModel（仅 tokenformer / tokenformer-nsp-mlm）
trainer.py           AMP + MLM/aux loss 调度 + epoch reset
pretrain_mlm.py      MLMWrapper（多 mode head）
train_semantic_id.py 离线 RQ-Kmeans codebook 训练
dataset.py           parquet 加载 + OOB→UNK 行
infer.py             bf16 autocast 推理
run.sh               启动脚本
ns_groups.json       （可选）特征分组配置
```

## 运行

```bash
cd <version_dir>
# 1) 离线训 codebook（一次性，依赖 scikit-learn）
python3 train_semantic_id.py --data_dir $TRAIN_DATA_PATH --out_dir $CKPT/semantic_id_codebooks
# 2) 训练
SEMANTIC_ID_DIR=$CKPT/semantic_id_codebooks bash run.sh
# 3) 推理
python3 infer.py
```

依赖：PyTorch、pyarrow / pandas（parquet）、scikit-learn（codebook）、tqdm。

## License

MIT，见 [LICENSE](LICENSE)。
