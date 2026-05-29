# TokenFormer + NSP + vMLM/fMLM

在 [`tokenformer`](../tokenformer/)（AUC=0.849059）基础上，加 4 类自监督 aux loss：F-MLM、V-MLM、T-NSP。目标是用预训练式辅助任务进一步提炼 token 表示。

> 主干（F per-field / time interleave / V fused token / BFTS）与 [`tokenformer`](../tokenformer/) 完全一致；本版只增加 aux loss 头与训练调度。

## 三类 aux loss

| loss | 含义 | 输入 → target |
|---|---|---|
| **F-MLM** | item_int 被 NS fid mask 替换为 UNK 的位置，从 **F 段** 输出 `X^L` 预测原始 int_id | per-fid：ResSwiGLU + post-LN + `Linear(d_model, vocab+1)` |
| **V-MLM** | 同样 mask 位置，从 **V token** 输出 `X^L` 预测原始 int_id | per-fid：ResSwiGLU + post-LN + `Linear(d_model, vocab+1)` |
| **T-NSP** | 序列侧的"next-sequence prediction"：预测被 mask 的序列 token 的 3 个 semantic code + 所属 domain | 共享 1 个 ResSwiGLU + post-LN，接 3 个 code head + 1 个 domain head（仅当 4 域都有 SemanticIDEmbedding 时启用） |

- F-MLM / V-MLM 共用同一批被 NS fid mask 的 item_int 位置——F 段从字段自身上下文恢复、V 段从融合表示恢复，互为对照。
- head 结构遵循 BERT MLM head 范式（pre-RMSNorm → SwiGLU → post-LN → Linear）。

## aux loss 权重调度

3 个 aux loss 的权重在 **2 个 epoch 内线性 decay 到 0**（init → final）：

```python
aux_decay_specs = {
    'f_mlm': (0.005, 0.0),
    'v_mlm': (0.005, 0.0),
    't_nsp': (0.010, 0.0),
}
# decay_steps = 2 * len(train_loader)
```

设计意图：早期用自监督信号引导表示学习，后期退火让主 BCE loss 主导，避免 aux loss 长期干扰排序目标。

trainer 每步产出的 loss dict：`{'total', 'bce', 'f_mlm', 'v_mlm', 't_nsp', 'lr'}`（任意 aux 可缺省）。

## 配置

与 [`tokenformer`](../tokenformer/) 相同，主要差异：

```python
batch_size = 512          # 4 类 aux loss 配 bs=512
# aux loss 由 tokenformer.py 自带，trainer 负责权重调度
```

## 文件

与 [`tokenformer`](../tokenformer/) 相同。差异集中在：
- `tokenformer.py`：新增 F-MLM / V-MLM / T-NSP 头与前向 aux loss 计算（约第 649–726、1205+ 行）。
- `trainer.py`：新增 aux loss 权重 decay 调度（`_aux_decay_specs`）与 loss 聚合。

## 状态与后续

- 本版序列长度仍为 a/b/c/d = 256/256/512/512。
- 下一步可结合 [`../docs/05-sequence-time-budget.md`](../docs/05-sequence-time-budget.md) 的 time-budget 方案（512/512/512/1536 + 统一截取最近 1536），降低 seq_d 信息丢失。
