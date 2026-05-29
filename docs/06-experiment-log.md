# 实验日志：里程碑、失败教训、决策

按 AUC 记录的关键节点。核心方法论：**一次只改一个变量**，confounded experiment 无法定位收益来源。

## 系列里程碑

| 版本 | AUC | infer | 备注 |
|---|---|---|---|
| HyFormer v1（4 域 + RankMixer） | 0.843393 | 581s | 长期 baseline |
| 过度工程化版本 | 0.829158 | 1742s | 反例：堆叠组件反而掉分 |
| HyFormer + reset 调优 | 0.846555 | - | +0.0029（option A reset + reinit threshold） |
| **HyFormer + MLM**（`hyformer-mlm/`） | **0.846681** | - | +SeqGate + FiLM time emb + tanh(β) |
| TokenFormer 首版 | 0.847055 | 997s | +0.000374（首次引入 TokenFormer） |
| **TokenFormer 大改造**（`tokenformer/`） | **0.849059** | - | per_field + ResSwiGLU + time interleave + F-F bidi + V fused token |
| TokenFormer + NSP + vMLM/fMLM（`tokenformer-nsp-mlm/`） | 实验中 | - | 在 0.849 基础上加 4 类 aux loss |

从 0.843 → 0.849 的累计提升 ≈ **+0.0057**，主要来自：高基数 ID 的 Semantic ID 化、MLM 联合训练、TokenFormer 的统一 token 化与时间对齐。

## 0.849059（TokenFormer）相对首版 TokenFormer（0.847）的改动

1. **F 段 per-field tokenization + ResSwiGLU**：user_int 46 / item_int 14 各 1 token，过 ResSwiGLU。
2. **user_dense 拆 2 tokens**：UE token（预训练向量 fid61/87/89-91）+ count token（计数 fid62-66），各过 ResSwiGLU；count_pair 加权前各加 LN 稳定 magnitude。
3. **F 段 segment embedding**：区分 user_int / user_dense / item_int（三者都在同一位置，靠 segment 显式区分）。
4. **F-F 双向 attention**：F 全在同一位置 → FM-style 对称，causal mask 无意义，强制双向。
5. **T 段 time-aligned interleaving**：4 域 concat 后按 time_bucket 排序，加 segment_emb 标原 domain，消除 cross-domain 串接的怪异 causal inductive bias。
6. **V 段 fused 单 token**：按类别切片 → cat + Linear + LN → softmax 加权（item 偏置占一半）→ ResSwiGLU 残差。
7. **SWA windows = [64, 32]**。
8. 配置：bs=512, lr=1e-4, num_epochs=6, save_epoch_start=3。

完整 stream：`F(62) + V(1) + T(1536) + 2×SEP = 1601` tokens。

## 失败尝试合集（避免重复踩坑）

- ❌ **sample-level hour features**：训练 hour 全分布，test 只有凌晨数小时 → 分布坍缩，−0.008 AUC。
- ❌ **DIN target attention**（use_target_attention=True）：−0.013（full）/ −0.0013（lean）。本数据 uid 零重叠 + item 6% 冷启 → target attention 信号弱。
- ❌ **seq_b/c Semantic ID 高基数化**：中性（与 emb_skip 零向量等价，codebook 256³=16M 对 86M/126M 太粗）。
- ❌ **d_model=80 + 更多 block + dropout=0.1**：容量提升但不收敛 / over-regularize。
- ❌ **alltrain mode**（去掉 valid 信号，盲跑）。
- ❌ **ns_tokenizer_type='group'**（需要 ns_groups.json，结构性变化）。
- ❌ **RoPE base 调整 / rel_seconds_log1p**（per-worker anchor 不一致 → train/infer skew）。
- ❌ **item_id token 共用 seq_c Semantic ID**：−0.007（codebook 训练数据与 item_id 分布不同 → skew）。
- ❌ **V duplicate 不池化**（item token 不 mean）：−0.0022（V/F 同源 shortcut）。
- ❌ **SWA [256,128]**：窗口过大引入远距离噪声。
- ❌ **V duplicate + bs=768 + lr=1.5e-4 同时改**：−0.003，confounded experiment（3 个改动叠加无法定位）。

## 通用工程要点

1. **mask → UNK 行 + dataset OOB → UNK 行一致**：训练 / 推理对未见 ID 走同一行（最后一行 UNK），让 UNK 行被 mask 训练反复更新，推理冷启时直接受益。
2. **NS fid mask**（item 侧高冷启 fid，按实测 unseen 比例）：仅在 training 启用。
3. **MLM mask 调度**：每域 0.30 → 实测 unseen tokens floor，前 3 epoch 线性衰减。
4. **AMP bf16**：train + infer 都用 autocast，不用 GradScaler（bf16 指数范围 = fp32）；infer sigmoid 前 `.float()` 提精度，推理快 ~18%。
5. **batch_size**：train 512 / infer 256（infer 小一档防 GPU oversubscribe OOM）。
6. **结论**：在已有一堆增强的强 baseline 上，单个组件的边际收益通常只有 +0.0001~+0.001 量级，需要严格的单变量对照才能区分信号与噪声。
