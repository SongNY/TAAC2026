# TokenFormer

**AUC = 0.849059** —— 本仓库最佳单模型。

把 user 特征、item 特征、4 域行为序列统一成一个 token 序列，用单一 Transformer（BFTS：bottom full attention + 上层 sliding-window attention）建模。核心创新：F 段 per-field token 化、序列**按时间排序**交错、user_dense 融合成独立 token、V 段 fused 单 token。

## 架构要点

stream 布局：`F + V + T + 2×SEP = 1601` tokens

- **F 段（62 tokens，per-field tokenization + ResSwiGLU）**
  - user_int 46 fid 各 1 token，item_int 14 fid 各 1 token（每 token：emb_lookup → optional Linear → I + SwiGLU(RMSNorm(I))）。
  - **user_dense 拆 2 tokens**：UE token（预训练向量 fid61/87/89-91）+ count token（计数 fid62-66）；count_pair 加权前 dense/int 各加 LN 稳定 magnitude。
  - **segment embedding** 区分 user_int(0) / user_dense(1) / item_int(2)——F 全在同一位置，靠 segment 显式区分 source。
  - **F-F 双向 attention**（所有层）：F 全在同位置 → FM-style 对称，causal 无意义。
- **T 段（1536 tokens，time-aligned interleaving）**
  - 4 域 concat 后按 `time_bucket` 排序（stable argsort），padding 排到最前、有效 token 按时序升序紧邻 V。
  - 加 segment_emb 标记原 domain（a/b/c/d），消除 cross-domain 串接的怪异 causal inductive bias。
- **V 段（1 token，fused）**
  - 从 F_tokens 切 ui/ud/ii 三类 → 各 cat + Linear + LN → softmax 加权和（w_init 使 item 偏置占一半）→ ResSwiGLU 残差。
- **BFTS**：4 blocks，bottom 2 层 full causal（+ F-F 双向），上 2 层 SWA + discard F（+ F-F 双向），SWA windows = [64, 32]。

复用 [`hyformer-mlm`](../hyformer-mlm/) 的 Semantic ID、dataset、UNK 行机制；emb 表与 RankMixerNSTokenizer 共享（state_dict 兼容）。

## 配置

```python
use_tokenformer = True
tokenformer_num_blocks = 4
tokenformer_num_full_attn = 2          # bottom 2 层 full attention
tokenformer_swa_windows = [64, 32]
tokenformer_per_field = True
batch_size = 512; lr = 1e-4
num_epochs = 6; save_epoch_start = 3
seq_max_lens = 'seq_a:256,seq_b:256,seq_c:512,seq_d:512'
```

> TokenFormer 路径下 `aux_mlm_weight = 0`（MLM aux loss 在本版关闭，由 NSP/vMLM/fMLM 版本接管，见 [`../tokenformer-nsp-mlm/`](../tokenformer-nsp-mlm/)）。

## 文件

与 [`hyformer-mlm`](../hyformer-mlm/) 相同，额外多一个 `tokenformer.py`（`TokenFormerModel`，drop-in 替换 `PCVRHyFormer`）。`train.py` 用 `inspect.signature` 精确过滤 kwargs，避免 HyFormer 专属参数漏传给 TokenFormer。

## 已知失败尝试

- ❌ item_id token 共用 seq_c Semantic ID：−0.007（codebook 与 item_id 分布不同 → skew）。
- ❌ V duplicate 不池化：−0.0022（V/F 同源 shortcut）。
- ❌ SWA [256,128]：窗口过大引入远距离噪声。
- ❌ V duplicate + bs=768 + lr=1.5e-4 同时改：−0.003（confounded）。

完整脉络见 [`../docs/06-experiment-log.md`](../docs/06-experiment-log.md)。
