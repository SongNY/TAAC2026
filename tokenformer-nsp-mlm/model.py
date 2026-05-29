"""PCVRHyFormer: A hybrid transformer model for post-click conversion rate prediction."""

import logging
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, List, NamedTuple, Tuple, Optional, Union


# 当 semantic_id_codes 传入且对应 domain 在此 dict 中时，该 domain 的 leaf fid
# 位置会用 SemanticIDEmbedding 替换原本的 nn.Embedding。
# 4 个域的 leaf 全部走 SemanticID，codebook 在 USER_CACHE_PATH 已有 0509 训好的：
#   seq_a (fid38, 831K leaves) / seq_b (fid69, 77M) / seq_c (fid47, 109M) / seq_d (fid23, 623K)
LEAF_FID_PER_DOMAIN: Dict[str, int] = {
    'seq_a': 38,
    'seq_b': 69,
    'seq_c': 47,
    'seq_d': 23,
}

# user_dense 特征分组（详见 project_data_analysis_2026_05_13.md）
# UE 类：大维度预训练 user embedding，独立投影
UE_DENSE_FIDS = {61, 87, 89, 90, 91}
# Count 类：跟 user_int 同 fid 重复（int 是分桶，dense 是原始计数），需要 pair 加权
COUNT_PAIR_FIDS = {62, 63, 64, 65, 66}


# Stub class —— 0513 不使用 DoubleHash（emb_skip_threshold=1M 直接跳过高基数），
# 但 pretrain_mlm.py 从 0509 拷过来会 import + isinstance 检查。
# 留个空实现避免 ImportError；isinstance 在 0513 永远返回 False。
class DoubleHashEmbedding(nn.Module):
    pass


class SemanticIDEmbedding(nn.Module):
    """3-level RQ-Kmeans 语义 ID embedding，用来替代超高基数 leaf 的 nn.Embedding/skip。

    每个 leaf_id 离线被映射为 (c1, c2, c3) ∈ [0, num_clusters)^3。
    Embedding(leaf_id) = table_0[c1] + table_1[c2] + table_2[c3]。
    未见过的 leaf_id 退化到 (0, 0, 0) → 三个 codebook 第 0 行的 emb 之和（init=0）。

    超参数 (默认 3×256, TIGER NeurIPS 2023 同款配置):
      学习参数 = 3 × 256 × emb_dim = 49K（vs 原本 vocab × emb_dim = 几十 M）
      容量上限 = 256^3 ≈ 16M unique ID
    """

    def __init__(
        self,
        leaves: np.ndarray,
        codes: np.ndarray,
        num_clusters: int,
        num_levels: int,
        emb_dim: int,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        self.num_clusters = num_clusters
        self.num_levels = num_levels
        self.emb_dim = emb_dim
        self.padding_idx = padding_idx

        N = int(len(leaves))
        assert codes.shape == (N, num_levels), \
            f"codes shape {codes.shape} mismatch with leaves={N} levels={num_levels}"
        if N > 0:
            assert int(codes.max()) < num_clusters and int(codes.min()) >= 0, \
                f"codes out of range [0, {num_clusters})"

        # 按 leaf_id 升序排序，便于 torch.searchsorted 做二分查找
        order = np.argsort(leaves)
        leaves_sorted = leaves[order].astype(np.int64)
        codes_sorted = codes[order].astype(np.int64)

        # 第 0 行作为 fallback：(0, 0, 0)，未见过的 leaf_id 走这条
        codes_with_fallback = np.concatenate([
            np.zeros((1, num_levels), dtype=np.int64),
            codes_sorted,
        ], axis=0)  # (N+1, num_levels)

        self.register_buffer('leaves', torch.from_numpy(leaves_sorted))
        self.register_buffer('codes', torch.from_numpy(codes_with_fallback))
        self.N = N

        # 三个小可学习 embedding 表
        self.tables = nn.ModuleList([
            nn.Embedding(num_clusters, emb_dim, padding_idx=0)
            for _ in range(num_levels)
        ])
        for table in self.tables:
            nn.init.normal_(table.weight, mean=0, std=0.02)
            table.weight.data[0].zero_()

        # 兼容 reinit / get_sparse_params 的 .weight 访问
        self.weight = self.tables[0].weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, ...) int leaf id → (..., emb_dim)。"""
        pad_mask = (x == self.padding_idx)
        x_long = x.long().contiguous()
        pos = torch.searchsorted(self.leaves, x_long)
        pos_clamped = pos.clamp(max=self.N - 1) if self.N > 0 else torch.zeros_like(pos)
        is_known = (pos < self.N) & (self.leaves[pos_clamped] == x_long) if self.N > 0 \
                   else torch.zeros_like(x_long, dtype=torch.bool)
        # compact_idx: 0 = fallback 行, 1..N = 已知 leaf
        compact_idx = torch.where(is_known, pos + 1, torch.zeros_like(pos))
        codes = self.codes[compact_idx]  # (..., num_levels)

        out = self.tables[0](codes[..., 0])
        for k in range(1, self.num_levels):
            out = out + self.tables[k](codes[..., k])

        # padding 位置清零
        out = out.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        return out

    def lookup_codes(self, x: torch.Tensor) -> torch.Tensor:
        """给 leaf id x 返回 (B, ..., num_levels) codes（用于 T-MLM target）。
        未知 leaf → fallback row 0 的 codes (=(0,0,0) by init)。"""
        x_long = x.long().contiguous()
        pos = torch.searchsorted(self.leaves, x_long)
        pos_clamped = pos.clamp(max=self.N - 1) if self.N > 0 else torch.zeros_like(pos)
        is_known = (pos < self.N) & (self.leaves[pos_clamped] == x_long) if self.N > 0 \
                   else torch.zeros_like(x_long, dtype=torch.bool)
        compact_idx = torch.where(is_known, pos + 1, torch.zeros_like(pos))
        return self.codes[compact_idx]  # (..., num_levels)


class ModelInput(NamedTuple):
    user_int_feats: torch.Tensor
    item_int_feats: torch.Tensor
    user_dense_feats: torch.Tensor
    item_dense_feats: torch.Tensor
    seq_data: dict        # {domain: tensor [B, S, L]}
    seq_lens: dict        # {domain: tensor [B]}
    seq_time_buckets: dict  # {domain: tensor [B, L]}
    # Sample 级时间特征（仅 hour）
    hour_of_day: Optional[torch.Tensor] = None       # (B,) int 1..24
    # Per-position 时间特征（seq 各域，每个 token 自带）
    seq_pos_hour: Optional[dict] = None     # {domain: (B, L) int 1..24}
    seq_pos_dow: Optional[dict] = None      # {domain: (B, L) int 1..7}
    seq_pos_tod: Optional[dict] = None      # {domain: (B, L) int 1..4}


# ═══════════════════════════════════════════════════════════════════════════════
# Rotary Position Embedding (RoPE)
# ═══════════════════════════════════════════════════════════════════════════════


class RotaryEmbedding(nn.Module):
    """Precomputes and caches RoPE cos/sin values.

    Attributes:
        dim: Rotary embedding dimension.
        max_seq_len: Maximum sequence length for cache.
        base: Base frequency for rotary encoding.
    """

    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        # Precompute inv_freq: (dim // 2,)
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq, persistent=False)

        # Precompute cache
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, dtype=self.inv_freq.dtype, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)  # (seq_len, dim // 2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (seq_len, dim)
        self.register_buffer('cos_cached', emb.cos().unsqueeze(0), persistent=False)  # (1, seq_len, dim)
        self.register_buffer('sin_cached', emb.sin().unsqueeze(0), persistent=False)  # (1, seq_len, dim)

    def forward(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes cos/sin values for the given sequence length.

        Returns pre-computed slices from the cache. The cache is built once
        in __init__ with max_seq_len; no runtime expansion is performed so
        that the forward pass remains compatible with torch.compile().
        """
        cos = self.cos_cached[:, :seq_len, :].to(device)
        sin = self.sin_cached[:, :seq_len, :].to(device)
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Swaps and negates the first and second halves of the last dimension."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope_to_tensor(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Applies Rotary Position Embedding to a single tensor.

    Args:
        x: (B, num_heads, L, head_dim)
        cos: (1, L_max, head_dim) or (B, L, head_dim) for batch-specific positions.
        sin: Same shape as cos.

    Returns:
        Rotated tensor of shape (B, num_heads, L, head_dim).
    """
    L = x.shape[2]
    cos_ = cos[:, :L, :].unsqueeze(1)  # (*, 1, L, head_dim)
    sin_ = sin[:, :L, :].unsqueeze(1)
    return x * cos_ + rotate_half(x) * sin_


# ═══════════════════════════════════════════════════════════════════════════════
# HyFormer Basic Components
# ═══════════════════════════════════════════════════════════════════════════════


class SwiGLU(nn.Module):
    """SwiGLU activation: x1 * SiLU(x2)."""

    def __init__(self, d_model: int, hidden_mult: int = 4) -> None:
        super().__init__()
        hidden_dim = d_model * hidden_mult
        self.fc = nn.Linear(d_model, 2 * hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc(x)
        x1, x2 = x.chunk(2, dim=-1)
        x = x1 * F.silu(x2)
        x = self.fc_out(x)
        return x


class SeqGate(nn.Module):
    """NLIR-lite: 单边非线性乘性 gate (GLU 风格)，防 Sequential Collapse Propagation.

    参考腾讯 TokenFormer (multi-field + sequential unification)。
    在 seq tokens 进入跟 multi-field tokens (NS) 的 cross-attention 之前过滤:
      h' = h * sigmoid(Linear(h))     (single-sided gating)

    维度不变 (d_model → d_model)，残差形式保留信号:
      output = h * (alpha + (1 - alpha) * sigmoid(Linear(h)))
    alpha 是 learnable 偏置，初始 0.5，保证刚开始 ≈ identity。
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.gate_linear = nn.Linear(d_model, d_model)
        self.alpha = nn.Parameter(torch.tensor(0.0))   # sigmoid(0)=0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D)  or (B, D)
        alpha = torch.sigmoid(self.alpha)
        gate = torch.sigmoid(self.gate_linear(x))
        return x * (alpha + (1 - alpha) * gate)


class RoPEMultiheadAttention(nn.Module):
    """Multi-head attention with Rotary Position Embedding support.

    Manually projects Q/K/V and reshapes for multi-head, then injects RoPE
    after projection and before dot-product. Uses F.scaled_dot_product_attention
    for efficient computation.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        rope_on_q: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.rope_on_q = rope_on_q
        self.dropout = dropout

        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.W_g = nn.Linear(d_model, d_model)

        nn.init.zeros_(self.W_g.weight)
        nn.init.constant_(self.W_g.bias, 1.0)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        q_rope_cos: Optional[torch.Tensor] = None,
        q_rope_sin: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> tuple:
        """Computes multi-head attention with optional RoPE.

        Args:
            query: (B, Lq, D)
            key: (B, Lk, D)
            value: (B, Lk, D)
            key_padding_mask: (B, Lk), True indicates padding positions.
            attn_mask: (Lq, Lk) or (B*num_heads, Lq, Lk), additive mask.
            rope_cos: (1, L, head_dim), RoPE for KV side (also used for Q
                unless q_rope_* is provided).
            rope_sin: Same shape as rope_cos.
            q_rope_cos: (B, Lq, head_dim) or (1, Lq, head_dim), Q-specific
                RoPE for cross-attention with gathered positions.
            q_rope_sin: Same shape as q_rope_cos.
            need_weights: Compatibility parameter, not used.

        Returns:
            Tuple of (output, None).
        """
        B, Lq, _ = query.shape
        Lk = key.shape[1]

        # 1. Linear projection
        Q = self.W_q(query)  # (B, Lq, D)
        K = self.W_k(key)    # (B, Lk, D)
        V = self.W_v(value)  # (B, Lk, D)

        # 2. Reshape to (B, num_heads, L, head_dim)
        Q = Q.view(B, Lq, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)

        # 3. Apply RoPE independently to Q and K
        if rope_cos is not None and rope_sin is not None:
            # K always uses rope_cos/rope_sin (KV-side positional encoding)
            K = apply_rope_to_tensor(K, rope_cos, rope_sin)

            if self.rope_on_q:
                # Q side: prefer dedicated q_rope_cos/sin (top_k positions in LongerEncoder cross-attn)
                q_cos = q_rope_cos if q_rope_cos is not None else rope_cos
                q_sin = q_rope_sin if q_rope_sin is not None else rope_sin
                Q = apply_rope_to_tensor(Q, q_cos, q_sin)

        # 4. Convert key_padding_mask to SDPA format
        sdpa_attn_mask = None
        if key_padding_mask is not None:
            # key_padding_mask: (B, Lk), True = padding
            # SDPA expects (B, 1, 1, Lk) bool mask, True = attend
            sdpa_attn_mask = ~key_padding_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, Lk)
            sdpa_attn_mask = sdpa_attn_mask.expand(B, self.num_heads, Lq, Lk)

        if attn_mask is not None:
            # attn_mask: additive float mask (Lq, Lk), -inf means do not attend
            # Convert to bool: positions that are not -inf are True
            bool_attn = (attn_mask == 0)  # (Lq, Lk)
            bool_attn = bool_attn.unsqueeze(0).unsqueeze(0).expand(B, self.num_heads, Lq, Lk)
            if sdpa_attn_mask is not None:
                sdpa_attn_mask = sdpa_attn_mask & bool_attn
            else:
                sdpa_attn_mask = bool_attn

        # 5. Scaled Dot-Product Attention
        dropout_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            Q, K, V,
            attn_mask=sdpa_attn_mask,
            dropout_p=dropout_p,
        )  # (B, num_heads, Lq, head_dim)

        # Replace NaN from all-padding softmax with 0 (zero vectors preserve original input via residual)
        out = torch.nan_to_num(out, nan=0.0)

        # 6. Reshape back and output projection
        out = out.transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        G = self.W_g(query)
        out = out * torch.sigmoid(G)
        out = self.W_o(out)

        return out, None


class CrossAttention(nn.Module):
    """Cross-attention module.

    Query comes from global tokens (Q tokens), Key/Value comes from sequence
    tokens. Only applies RoPE to KV side (rope_on_q=False).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        ln_mode: str = 'pre'
    ) -> None:
        super().__init__()
        self.ln_mode = ln_mode

        self.attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=False,
        )

        if ln_mode in ['pre', 'post']:
            self.norm_q = nn.LayerNorm(d_model)
            self.norm_kv = nn.LayerNorm(d_model)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Computes cross-attention between query tokens and sequence tokens.

        Args:
            query: (B, Nq, D), query tokens.
            key_value: (B, L, D), sequence tokens.
            key_padding_mask: (B, L), True indicates padding positions.
            rope_cos: (1, L, head_dim), KV-side RoPE cosine values.
            rope_sin: (1, L, head_dim), KV-side RoPE sine values.

        Returns:
            Output tensor of shape (B, Nq, D).
        """
        residual = query

        if self.ln_mode == 'pre':
            query = self.norm_q(query)
            key_value = self.norm_kv(key_value)

        out, _ = self.attn(
            query=query,
            key=key_value,
            value=key_value,
            key_padding_mask=key_padding_mask,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
        )

        out = residual + out

        if self.ln_mode == 'post':
            out = self.norm_q(out)

        return out


class RankMixerBlock(nn.Module):
    """HyFormer Query Boosting block.

    Performs three steps:
    1. Token Mixing: Parameter-free tensor reshaping.
    2. Per-token FFN: Shared-parameter feedforward network.
    3. Residual connection: Q_boost = Q + Q_e.

    Constraint: d_model must be divisible by n_total in 'full' mode.
    """

    def __init__(
        self,
        d_model: int,
        n_total: int,  # T = Nq + Nns
        hidden_mult: int = 4,
        dropout: float = 0.0,
        mode: str = 'full'  # 'full' | 'ffn_only' | 'none'
    ) -> None:
        super().__init__()
        self.T = n_total
        self.D = d_model
        self.mode = mode

        if mode == 'none':
            # Pure identity mapping, no submodules created
            return

        if mode == 'full':
            if d_model % n_total != 0:
                raise ValueError(
                    f"d_model={d_model} must be divisible by T={n_total} for token mixing."
                )
            self.d_sub = d_model // n_total

        # Per-token FFN (shared parameters) — used by both 'full' and 'ffn_only'
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * hidden_mult)
        self.fc2 = nn.Linear(d_model * hidden_mult, d_model)
        self.dropout = nn.Dropout(dropout)
        # Post-LN after residual to stabilize stacked block outputs
        self.post_norm = nn.LayerNorm(d_model)

    def token_mixing(self, Q: torch.Tensor) -> torch.Tensor:
        """Performs parameter-free token mixing via reshape and transpose.

        Steps:
        1. Splits channels into T subspaces: (B, T, D) -> (B, T, T, d_sub).
        2. Swaps token and subspace axes: (B, token, h, d_sub) -> (B, h, token, d_sub).
        3. Flattens back: (B, T, D).

        Args:
            Q: (B, T, D)

        Returns:
            Mixed tensor of shape (B, T, D).
        """
        B, T, D = Q.shape

        # (B, T, D) -> (B, T, T, d_sub)
        Q_split = Q.view(B, T, self.T, self.d_sub)

        # (B, token, h, d_sub) -> (B, h, token, d_sub)
        Q_rewired = Q_split.transpose(1, 2).contiguous()

        # (B, T, T, d_sub) -> (B, T, D)
        Q_hat = Q_rewired.view(B, T, D)
        return Q_hat

    def forward(self, Q: torch.Tensor) -> torch.Tensor:
        """Applies query boosting: token mixing, FFN, and residual connection.

        Args:
            Q: (B, T, D) where T = Nq + Nns.

        Returns:
            Boosted tensor of shape (B, T, D).
        """
        if self.mode == 'none':
            return Q

        # Token Mixing (parameter-free rewire) or identity
        if self.mode == 'full':
            Q_hat = self.token_mixing(Q)
        else:  # 'ffn_only'
            Q_hat = Q

        # Per-token FFN
        x = self.norm(Q_hat)
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        Q_e = self.fc2(x)

        # Residual from original Q
        Q_boost = Q + Q_e
        Q_boost = self.post_norm(Q_boost)
        return Q_boost


class MultiSeqQueryGenerator(nn.Module):
    """Multi-sequence query generation module.

    Generates Q tokens independently for each sequence:
      use_target_attention=True (DIN):
        GlobalInfo_i = Concat(NS_flat, target_mean)               ← 只用 DIN target mean
      use_target_attention=False (legacy 0843):
        GlobalInfo_i = Concat(NS_flat, mean_pool(Seq_i))          ← 兼容老接口
    Q_i = [FFN_{i,1}(GlobalInfo_i), ..., FFN_{i,N}(GlobalInfo_i)]
    """

    def __init__(
        self,
        d_model: int,
        num_ns: int,
        num_queries: int,
        num_sequences: int,
        hidden_mult: int = 4,
        use_target_attention: bool = False,
        num_heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.num_sequences = num_sequences
        self.d_model = d_model
        self.use_target_attention = use_target_attention

        # 无论 DIN 开关，都只 1 个 pool（DIN 用 target_mean，无 DIN 用 seq_mean）
        n_pool = 1
        global_info_dim = (num_ns + n_pool) * d_model

        # LayerNorm on global_info to prevent gradient explosion from large-dim concat
        self.global_info_norm = nn.LayerNorm(global_info_dim)

        # Target-aware attention: item NS tokens attend to each sequence (DIN-style)
        if use_target_attention:
            self.target_cross_attns = nn.ModuleList([
                CrossAttention(d_model, num_heads, dropout, ln_mode='pre')
                for _ in range(num_sequences)
            ])

        # Each sequence has N independent FFNs
        self.query_ffns_per_seq = nn.ModuleList([
            nn.ModuleList([
                nn.Sequential(
                    nn.Linear(global_info_dim, d_model * hidden_mult),
                    nn.SiLU(),
                    nn.Linear(d_model * hidden_mult, d_model),
                    nn.LayerNorm(d_model),
                )
                for _ in range(num_queries)
            ])
            for _ in range(num_sequences)
        ])

    @staticmethod
    def _pool_seq(seq: torch.Tensor, padding_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """对 seq 做 mean / max pooling（ignore padding 位置）。
        seq: (B, L, D); padding_mask: (B, L) True=padding
        return (mean_pool, max_pool) each (B, D)"""
        valid = (~padding_mask).unsqueeze(-1).float()
        seq_sum = (seq * valid).sum(dim=1)
        seq_count = valid.sum(dim=1).clamp(min=1)
        seq_mean = seq_sum / seq_count
        # masked max: padding 位置先 -inf 再 max
        seq_for_max = seq + padding_mask.unsqueeze(-1).float() * (-1e9)
        seq_max = seq_for_max.max(dim=1)[0]
        return seq_mean, seq_max

    def forward(
        self,
        ns_tokens: torch.Tensor,
        seq_tokens_list: list,
        seq_padding_masks: list,
        item_ns_tokens: Optional[torch.Tensor] = None,
    ) -> list:
        """Generates query tokens for each sequence.

        Args:
            ns_tokens: (B, M, D), shared NS tokens.
            seq_tokens_list: List of (B, L_i, D) tensors, length S.
            seq_padding_masks: List of (B, L_i) masks, length S. True
                indicates padding.
            item_ns_tokens: (B, Ni, D), item NS tokens for DIN target attention.
                Only used when self.use_target_attention=True.

        Returns:
            List of (B, Nq, D) query token tensors, length S.
        """
        B = ns_tokens.shape[0]
        ns_flat = ns_tokens.view(B, -1)  # (B, M*D)

        q_tokens_list = []
        for i in range(self.num_sequences):
            parts = [ns_flat]

            if self.use_target_attention and item_ns_tokens is not None:
                # DIN: 仅 target_mean（Ni=2 时 mean/max 高度冗余，去掉 max 简化）
                target_out = self.target_cross_attns[i](
                    item_ns_tokens, seq_tokens_list[i], seq_padding_masks[i])
                target_mean = target_out.mean(dim=1)
                parts.append(target_mean)
            else:
                # Legacy 0843：仅 seq mean
                seq_mean, _ = self._pool_seq(seq_tokens_list[i], seq_padding_masks[i])
                parts.append(seq_mean)

            global_info = torch.cat(parts, dim=-1)
            global_info = self.global_info_norm(global_info)

            queries = [ffn(global_info) for ffn in self.query_ffns_per_seq[i]]
            q_tokens = torch.stack(queries, dim=1)  # (B, Nq, D)
            q_tokens_list.append(q_tokens)

        return q_tokens_list


# ═══════════════════════════════════════════════════════════════════════════════
# Sequence Encoders
# ═══════════════════════════════════════════════════════════════════════════════


class SwiGLUEncoder(nn.Module):
    """Efficient attention-free sequence encoder.

    Structure: x + Dropout(SwiGLU(LN(x))).
    """

    def __init__(
        self,
        d_model: int,
        hidden_mult: int = 4,
        dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.swiglu = SwiGLU(d_model, hidden_mult)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        **kwargs
    ) -> torch.Tensor:
        """Applies the SwiGLU encoder with residual connection.

        Args:
            x: (B, L, D)
            key_padding_mask: (B, L), True indicates padding. Not used by
                this encoder variant.
            **kwargs: Absorbs rope_cos/rope_sin and other unused parameters.

        Returns:
            Tuple of (output tensor of shape (B, L, D), key_padding_mask).
        """
        residual = x
        x = self.norm(x)
        x = self.swiglu(x)
        x = self.dropout(x)
        x = residual + x
        return x, key_padding_mask


class TransformerEncoder(nn.Module):
    """High-capacity sequence encoder with self-attention and RoPE.

    Structure: Standard Transformer Encoder Layer (Pre-LN).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        hidden_mult: int = 4,
        dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.self_attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=True,
        )

        hidden_dim = d_model * hidden_mult
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout)
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Applies one Transformer encoder layer.

        Args:
            x: (B, L, D)
            key_padding_mask: (B, L), True indicates padding positions.
            rope_cos: (1, L, head_dim), RoPE cosine values.
            rope_sin: (1, L, head_dim), RoPE sine values.

        Returns:
            Tuple of (output tensor of shape (B, L, D), key_padding_mask).
        """
        # Self-Attention (Pre-LN) with RoPE
        residual = x
        x = self.norm1(x)
        x, _ = self.self_attn(
            query=x,
            key=x,
            value=x,
            key_padding_mask=key_padding_mask,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
        )
        x = residual + x

        # FFN (Pre-LN)
        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = residual + x

        return x, key_padding_mask

class LongerEncoder(nn.Module):
    """Top-K compressed sequence encoder.

    Adapts behavior based on input length:
    - L > top_k (first MultiSeqHyFormerBlock): Cross Attention.
      Q = latest top_k tokens, K/V = all seq tokens -> output (B, top_k, D).
    - L <= top_k (subsequent MultiSeqHyFormerBlocks): Self Attention.
      Q = K = V = top_k tokens -> output (B, top_k, D).

    Causal mask is only applied among top_k tokens (self-attention layers);
    the first cross-attention layer does not use a causal mask since Q and K
    have different lengths.

    Returns (output, new_key_padding_mask) so downstream can update the mask.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        top_k: int = 50,
        hidden_mult: int = 4,
        dropout: float = 0.0,
        causal: bool = False
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.causal = causal

        # Pre-LN for attention
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)

        # Shared RoPEMHA for both cross and self attention
        self.attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=True,
        )

        # FFN (Pre-LN + residual)
        self.ffn_norm = nn.LayerNorm(d_model)
        hidden_dim = d_model * hidden_mult
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout)
        )

    def _gather_top_k(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Selects the latest top_k valid tokens from each sample.

        Args:
            x: (B, L, D)
            key_padding_mask: (B, L), True indicates padding.

        Returns:
            top_k_tokens: (B, top_k, D)
            new_padding_mask: (B, top_k), True indicates padding.
            position_indices: (B, top_k), original position index for each
                selected token, used for Q-side RoPE.
        """
        B, L, D = x.shape
        device = x.device

        # Valid lengths per sample
        valid_len = (~key_padding_mask).sum(dim=1)  # (B,)

        # Start position for each sample: max(valid_len - top_k, 0)
        actual_k = torch.clamp(valid_len, max=self.top_k)  # (B,)
        start_pos = valid_len - actual_k  # (B,)

        # Build gather indices: (B, top_k)
        offsets = torch.arange(self.top_k, device=device).unsqueeze(0).expand(B, -1)  # (B, top_k)
        indices = start_pos.unsqueeze(1) + offsets  # (B, top_k)

        # For samples with valid_len < top_k, early indices may exceed valid range;
        # clamp to [0, L-1] and handle via mask below
        indices = torch.clamp(indices, min=0, max=L - 1)

        # Gather: (B, top_k, D)
        indices_expanded = indices.unsqueeze(-1).expand(-1, -1, D)  # (B, top_k, D)
        top_k_tokens = torch.gather(x, dim=1, index=indices_expanded)

        # New padding mask: first (top_k - actual_k) positions are padding
        new_valid_len = actual_k  # (B,)
        pad_count = self.top_k - new_valid_len  # (B,)
        pos_indices = torch.arange(self.top_k, device=device).unsqueeze(0)  # (1, top_k)
        new_padding_mask = pos_indices < pad_count.unsqueeze(1)  # (B, top_k)

        # Zero out tokens at padding positions
        top_k_tokens = top_k_tokens * (~new_padding_mask).unsqueeze(-1).float()

        # position_indices for Q-side RoPE
        position_indices = indices  # (B, top_k)

        return top_k_tokens, new_padding_mask, position_indices

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Applies the LongerEncoder with adaptive cross/self attention.

        Args:
            x: (B, L, D), sequence tokens.
            key_padding_mask: (B, L), True indicates padding.
            rope_cos: (1, L, head_dim), RoPE cosine values (length must cover
                original sequence length L).
            rope_sin: (1, L, head_dim), RoPE sine values.

        Returns:
            output: (B, top_k, D), compressed sequence.
            new_key_padding_mask: (B, top_k), updated padding mask.
        """
        B, L, D = x.shape

        if L > self.top_k:
            # === Cross Attention mode (first MultiSeqHyFormerBlock) ===
            # 1. Extract latest top_k tokens as query
            q, new_mask, q_pos_indices = self._gather_top_k(x, key_padding_mask)

            # 2. Pre-LN
            q_normed = self.norm_q(q)
            kv_normed = self.norm_kv(x)

            # 3. Build Q-side RoPE cos/sin by gathering from global cos/sin at top_k positions
            q_rope_cos = None
            q_rope_sin = None
            if rope_cos is not None and rope_sin is not None:
                # rope_cos: (1, L_max, head_dim), q_pos_indices: (B, top_k)
                head_dim = rope_cos.shape[2]
                # Expand to batch dimension
                cos_expanded = rope_cos.expand(B, -1, -1)  # (B, L_max, head_dim)
                sin_expanded = rope_sin.expand(B, -1, -1)
                idx = q_pos_indices.unsqueeze(-1).expand(-1, -1, head_dim)  # (B, top_k, head_dim)
                q_rope_cos = torch.gather(cos_expanded, 1, idx)  # (B, top_k, head_dim)
                q_rope_sin = torch.gather(sin_expanded, 1, idx)

            # 4. Cross Attention (no causal mask since Q and K have different lengths)
            attn_out, _ = self.attn(
                query=q_normed,
                key=kv_normed,
                value=kv_normed,
                key_padding_mask=key_padding_mask,  # Original (B, L) mask
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                q_rope_cos=q_rope_cos,
                q_rope_sin=q_rope_sin,
            )
            out = q + attn_out  # Residual based on q
        else:
            # === Self Attention mode (subsequent MultiSeqHyFormerBlocks) ===
            new_mask = key_padding_mask

            # Pre-LN (Q and KV share norm_q)
            x_normed = self.norm_q(x)

            # Causal mask
            attn_mask = None
            if self.causal:
                attn_mask = nn.Transformer.generate_square_subsequent_mask(
                    L, device=x.device
                )

            attn_out, _ = self.attn(
                query=x_normed,
                key=x_normed,
                value=x_normed,
                key_padding_mask=key_padding_mask,
                attn_mask=attn_mask,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
            )
            out = x + attn_out

        # FFN (Pre-LN + residual)
        residual = out
        out = self.ffn_norm(out)
        out = self.ffn(out)
        out = residual + out

        return out, new_mask


def create_sequence_encoder(
    encoder_type: str,
    d_model: int,
    num_heads: int = 4,
    hidden_mult: int = 4,
    dropout: float = 0.0,
    top_k: int = 50,
    causal: bool = False
) -> nn.Module:
    """Creates a sequence encoder of the specified type.

    Args:
        encoder_type: One of 'swiglu', 'transformer', or 'longer'.
        d_model: Model dimension.
        num_heads: Number of attention heads (used by transformer/longer).
        hidden_mult: FFN expansion multiplier.
        dropout: Dropout rate.
        top_k: Compression length for LongerEncoder (only used by longer).
        causal: Whether to use causal mask in LongerEncoder (only used by
            longer).

    Returns:
        A sequence encoder module.
    """
    if encoder_type == 'swiglu':
        return SwiGLUEncoder(d_model, hidden_mult, dropout)
    elif encoder_type == 'transformer':
        return TransformerEncoder(d_model, num_heads, hidden_mult, dropout)
    elif encoder_type == 'longer':
        return LongerEncoder(d_model, num_heads, top_k, hidden_mult, dropout, causal)
    else:
        raise ValueError(f"Unknown encoder type: {encoder_type}")


# ═══════════════════════════════════════════════════════════════════════════════
# HyFormer Blocks
# ═══════════════════════════════════════════════════════════════════════════════


class MultiSeqHyFormerBlock(nn.Module):
    """Multi-sequence HyFormer block.

    Each of the S sequences independently performs Sequence Evolution and
    Query Decoding, then all Q tokens and shared NS tokens are merged for
    joint Query Boosting.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_queries: int,
        num_ns: int,
        num_sequences: int,
        seq_encoder_type: str = 'swiglu',
        hidden_mult: int = 4,
        dropout: float = 0.0,
        top_k: int = 50,
        causal: bool = False,
        rank_mixer_mode: str = 'full'
    ) -> None:
        super().__init__()
        self.num_sequences = num_sequences
        self.num_queries = num_queries
        self.num_ns = num_ns

        # Independent sequence encoder per sequence
        self.seq_encoders = nn.ModuleList([
            create_sequence_encoder(
                encoder_type=seq_encoder_type,
                d_model=d_model,
                num_heads=num_heads,
                hidden_mult=hidden_mult,
                dropout=dropout,
                top_k=top_k,
                causal=causal
            )
            for _ in range(num_sequences)
        ])

        # Independent cross-attention per sequence
        self.cross_attns = nn.ModuleList([
            CrossAttention(
                d_model=d_model,
                num_heads=num_heads,
                dropout=dropout,
                ln_mode='pre'
            )
            for _ in range(num_sequences)
        ])

        # RankMixer: input token count = Nq * S + Nns
        n_total = num_queries * num_sequences + num_ns
        self.mixer = RankMixerBlock(
            d_model=d_model,
            n_total=n_total,
            hidden_mult=hidden_mult,
            dropout=dropout,
            mode=rank_mixer_mode
        )

    def forward(
        self,
        q_tokens_list: list,
        ns_tokens: torch.Tensor,
        seq_tokens_list: list,
        seq_padding_masks: list,
        rope_cos_list: Optional[List[torch.Tensor]] = None,
        rope_sin_list: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[list, torch.Tensor, list, list]:
        """Processes one multi-sequence HyFormer block step.

        Args:
            q_tokens_list: List of (B, Nq, D) tensors, length S.
            ns_tokens: (B, Nns, D)
            seq_tokens_list: List of (B, L_i, D) tensors, length S.
            seq_padding_masks: List of (B, L_i) masks, length S.
            rope_cos_list: List of (1, L_i, head_dim) tensors, length S.
            rope_sin_list: List of (1, L_i, head_dim) tensors, length S.

        Returns:
            A tuple (next_q_list, next_ns, next_seq_list, next_masks), where
            next_q_list is a list of (B, Nq, D) updated query tensors,
            next_ns is (B, Nns, D) updated non-sequence tokens,
            next_seq_list is a list of (B, L_i', D) encoded sequence tensors,
            and next_masks is a list of (B, L_i') updated padding masks.
        """
        S = self.num_sequences
        Nq = self.num_queries

        # 1. Independent Sequence Evolution per sequence
        next_seqs = []
        next_masks = []
        for i in range(S):
            rc = rope_cos_list[i] if rope_cos_list is not None else None
            rs = rope_sin_list[i] if rope_sin_list is not None else None
            result = self.seq_encoders[i](
                seq_tokens_list[i], seq_padding_masks[i],
                rope_cos=rc, rope_sin=rs,
            )
            next_seq_i, mask_i = result
            next_seqs.append(next_seq_i)
            next_masks.append(mask_i)

        # 2. Independent Query Decoding per sequence
        decoded_qs = []
        for i in range(S):
            rc = rope_cos_list[i] if rope_cos_list is not None else None
            rs = rope_sin_list[i] if rope_sin_list is not None else None
            decoded_q_i = self.cross_attns[i](
                q_tokens_list[i], next_seqs[i], next_masks[i],
                rope_cos=rc, rope_sin=rs,
            )
            decoded_qs.append(decoded_q_i)

        # 3. Token Fusion: concatenate all decoded_q + ns_tokens
        combined = torch.cat(decoded_qs + [ns_tokens], dim=1)  # (B, Nq*S + Nns, D)

        # 4. Query Boosting
        boosted = self.mixer(combined)  # (B, Nq*S + Nns, D)

        # 5. Split back into per-sequence Q and NS
        next_q_list = []
        offset = 0
        for i in range(S):
            next_q_list.append(boosted[:, offset:offset + Nq, :])
            offset += Nq
        next_ns = boosted[:, offset:, :]

        return next_q_list, next_ns, next_seqs, next_masks


# ═══════════════════════════════════════════════════════════════════════════════
# PCVRHyFormer Main Model
# ═══════════════════════════════════════════════════════════════════════════════


class GroupNSTokenizer(nn.Module):
    """NS tokenizer used by ns_tokenizer_type='group'.

    Groups discrete features by fid, applies shared embedding with mean
    pooling per multi-valued feature, then projects each group to a single
    NS token (one token per group).
    """

    def __init__(self, feature_specs: List[Tuple[int, int, int]],
                 groups: List[List[int]], emb_dim: int, d_model: int,
                 emb_skip_threshold: int = 0) -> None:
        super().__init__()
        self.feature_specs = feature_specs
        self.groups = groups
        self.emb_dim = emb_dim
        self.emb_skip_threshold = emb_skip_threshold

        # One embedding table per fid (None if skipped by emb_skip_threshold
        # or if vocab_size <= 0 / no vocab info).
        embs = []
        for vs, offset, length in feature_specs:
            skip = int(vs) <= 0 or (emb_skip_threshold > 0 and int(vs) > emb_skip_threshold)
            if skip:
                embs.append(None)
            else:
                embs.append(nn.Embedding(int(vs) + 1, emb_dim, padding_idx=0))
        self.embs = nn.ModuleList([e for e in embs if e is not None])
        # Map from fid index to position in self.embs (or -1 if filtered)
        self._emb_index = []
        real_idx = 0
        for e in embs:
            if e is not None:
                self._emb_index.append(real_idx)
                real_idx += 1
            else:
                self._emb_index.append(-1)

        # Per-group projection: num_fids_in_group * emb_dim -> d_model (with LayerNorm)
        self.group_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(len(group) * emb_dim, d_model),
                nn.LayerNorm(d_model),
            )
            for group in groups
        ])

    def forward(self, int_feats: torch.Tensor) -> torch.Tensor:
        """Embeds and projects grouped discrete features into NS tokens.

        Args:
            int_feats: (B, total_int_dim), concatenated integer features.

        Returns:
            Tokens of shape (B, num_groups, D).
        """
        tokens = []
        for group, proj in zip(self.groups, self.group_projs):
            fid_embs = []
            for fid_idx in group:
                vs, offset, length = self.feature_specs[fid_idx]
                emb_real_idx = self._emb_index[fid_idx]
                if emb_real_idx == -1:
                    # Filtered high-cardinality feature: output zero vector
                    fid_emb = int_feats.new_zeros(int_feats.shape[0], self.emb_dim)
                else:
                    emb_layer = self.embs[emb_real_idx]
                    if length == 1:
                        # Single-value feature: direct lookup
                        fid_emb = emb_layer(int_feats[:, offset].long())  # (B, emb_dim)
                    else:
                        # Multi-value feature: lookup then mean pooling (ignoring padding=0)
                        vals = int_feats[:, offset:offset + length].long()  # (B, length)
                        emb_all = emb_layer(vals)  # (B, length, emb_dim)
                        mask = (vals != 0).float().unsqueeze(-1)  # (B, length, 1)
                        count = mask.sum(dim=1).clamp(min=1)  # (B, 1)
                        fid_emb = (emb_all * mask).sum(dim=1) / count  # (B, emb_dim)
                fid_embs.append(fid_emb)
            cat_emb = torch.cat(fid_embs, dim=-1)  # (B, num_fids*emb_dim)
            tokens.append(F.silu(proj(cat_emb)).unsqueeze(1))  # (B, 1, D)
        return torch.cat(tokens, dim=1)  # (B, num_groups, D)


class RankMixerNSTokenizer(nn.Module):
    """NS Tokenizer following the RankMixer paper's approach.

    All group embedding vectors are concatenated into a single long vector,
    then equally split into num_ns_tokens segments, each projected to d_model.
    This allows num_ns_tokens to be chosen freely (independent of group count).
    """

    def __init__(
        self,
        feature_specs: List[Tuple[int, int, int]],
        groups: List[List[int]],
        emb_dim: int,
        d_model: int,
        num_ns_tokens: int,
        emb_skip_threshold: int = 0,
    ) -> None:
        """Initializes RankMixerNSTokenizer.

        Args:
            feature_specs: [(vocab_size, offset, length), ...] per feature.
            groups: List of feature index groups (defines semantic ordering).
            emb_dim: Embedding dimension per feature.
            d_model: Output token dimension.
            num_ns_tokens: Number of NS tokens to produce (T segments).
            emb_skip_threshold: Skip embedding for features with vocab > threshold.
        """
        super().__init__()
        self.feature_specs = feature_specs
        self.groups = groups
        self.emb_dim = emb_dim
        self.num_ns_tokens = num_ns_tokens
        self.emb_skip_threshold = emb_skip_threshold

        # One embedding table per fid (None if skipped by emb_skip_threshold
        # or if vocab_size <= 0 / no vocab info).
        embs = []
        for vs, offset, length in feature_specs:
            skip = int(vs) <= 0 or (emb_skip_threshold > 0 and int(vs) > emb_skip_threshold)
            if skip:
                embs.append(None)
            else:
                embs.append(nn.Embedding(int(vs) + 1, emb_dim, padding_idx=0))
        self.embs = nn.ModuleList([e for e in embs if e is not None])
        # Map from fid index to position in self.embs (or -1 if filtered)
        self._emb_index = []
        real_idx = 0
        for e in embs:
            if e is not None:
                self._emb_index.append(real_idx)
                real_idx += 1
            else:
                self._emb_index.append(-1)

        # Compute total embedding dim: sum of all fids across all groups
        total_num_fids = sum(len(g) for g in groups)
        total_emb_dim = total_num_fids * emb_dim

        # Pad total_emb_dim to be divisible by num_ns_tokens
        self.chunk_dim = math.ceil(total_emb_dim / num_ns_tokens)
        self.padded_total_dim = self.chunk_dim * num_ns_tokens
        self._pad_size = self.padded_total_dim - total_emb_dim

        # Per-chunk projection: chunk_dim -> d_model with LayerNorm
        self.token_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.chunk_dim, d_model),
                nn.LayerNorm(d_model),
            )
            for _ in range(num_ns_tokens)
        ])

        logging.info(
            f"RankMixerNSTokenizer: {total_num_fids} fids, "
            f"total_emb_dim={total_emb_dim}, chunk_dim={self.chunk_dim}, "
            f"num_ns_tokens={num_ns_tokens}, pad={self._pad_size}"
        )

    def forward(self, int_feats: torch.Tensor) -> torch.Tensor:
        """Embeds all features, concatenates, splits, and projects.

        Args:
            int_feats: (B, total_int_dim) concatenated integer features.

        Returns:
            (B, num_ns_tokens, d_model) tensor.
        """
        # 1. Embed all fids in group order → flat cat
        all_embs = []
        for group in self.groups:
            for fid_idx in group:
                vs, offset, length = self.feature_specs[fid_idx]
                emb_real_idx = self._emb_index[fid_idx]
                if emb_real_idx == -1:
                    fid_emb = int_feats.new_zeros(int_feats.shape[0], self.emb_dim)
                else:
                    emb_layer = self.embs[emb_real_idx]
                    if length == 1:
                        fid_emb = emb_layer(int_feats[:, offset].long())
                    else:
                        vals = int_feats[:, offset:offset + length].long()
                        emb_all = emb_layer(vals)
                        mask = (vals != 0).float().unsqueeze(-1)
                        count = mask.sum(dim=1).clamp(min=1)
                        fid_emb = (emb_all * mask).sum(dim=1) / count
                all_embs.append(fid_emb)

        cat_emb = torch.cat(all_embs, dim=-1)  # (B, total_emb_dim)

        # 2. Pad if needed
        if self._pad_size > 0:
            cat_emb = F.pad(cat_emb, (0, self._pad_size))  # (B, padded_total_dim)

        # 3. Split into num_ns_tokens chunks and project each
        chunks = cat_emb.split(self.chunk_dim, dim=-1)  # list of (B, chunk_dim)
        tokens = []
        for chunk, proj in zip(chunks, self.token_projs):
            tokens.append(F.silu(proj(chunk)).unsqueeze(1))  # (B, 1, d_model)

        return torch.cat(tokens, dim=1)  # (B, num_ns_tokens, d_model)


class PCVRHyFormer(nn.Module):
    """PCVRHyFormer model for post-click conversion rate prediction.

    Combines MultiSeqHyFormerBlock and MultiSeqQueryGenerator to process
    multiple input sequences with non-sequence features.
    """

    def __init__(
        self,
        # Data schema
        user_int_feature_specs: List[Tuple[int, int, int]],
        item_int_feature_specs: List[Tuple[int, int, int]],
        user_dense_dim: int,
        item_dense_dim: int,
        seq_vocab_sizes: "dict[str, List[int]]",  # {domain: [vocab_size_per_fid, ...]}
        # NS grouping config (grouped by fid index)
        user_ns_groups: List[List[int]],
        item_ns_groups: List[List[int]],
        # Model hyperparameters
        d_model: int = 64,
        emb_dim: int = 64,
        num_queries: int = 1,
        num_hyformer_blocks: int = 2,
        num_heads: int = 4,
        seq_encoder_type: str = 'transformer',
        hidden_mult: int = 4,
        dropout_rate: float = 0.01,
        seq_top_k: int = 50,
        seq_causal: bool = False,
        action_num: int = 1,
        num_time_buckets: int = 65,
        rank_mixer_mode: str = 'full',
        use_rope: bool = False,
        rope_base: float = 10000.0,
        emb_skip_threshold: int = 0,
        seq_id_threshold: int = 10000,
        # NS tokenizer variant
        ns_tokenizer_type: str = 'rankmixer',
        user_ns_tokens: int = 0,
        item_ns_tokens: int = 0,
        # 语义 ID（替代超大 vocab 的 leaf fid 的 nn.Embedding/skip 行为）
        # seq_sideinfo_fids: {domain: [fid_at_pos_0, fid_at_pos_1, ...]} 来自 dataset
        # semantic_id_codes: {domain: {'leaves', 'codes', 'num_clusters', 'num_levels'}}
        seq_sideinfo_fids: Optional[Dict[str, List[int]]] = None,
        semantic_id_codes: Optional[Dict[str, Dict[str, Any]]] = None,
        # 新增：user_dense 的 per-fid 维度，用于 UE 分离 + count fid pair 加权
        # [(fid, dim), ...] 顺序跟 user_dense_feats 拼接顺序一致
        user_dense_feature_dims: Optional[List[Tuple[int, int]]] = None,
        # DIN target attention：item_ns_tokens 当 query attend 到每个 seq
        # 关闭时 GlobalInfo 仍包含 seq mean + seq max；开启再 +target mean + target max
        use_target_attention: bool = False,
        # NLIR-lite seq gate（防 Sequential Collapse Propagation, TokenFormer 思路）
        # 在 seq token 出 _embed_seq_domain 之前过一道 GLU gating
        use_seq_gating: bool = False,
        # MLM / unk-id mask 相关（默认全关，保持与 0843 baseline 等价）
        # unk_id_mask_rate 接受 float 或 dict[str, float]：
        #   float: 所有域统一这个 mask 率
        #   dict:  per-domain 不同的 mask 率（推荐实测值）
        unk_id_mask_rate: "Union[float, Dict[str, float]]" = 0.0,
        user_int_fids: Optional[List[int]] = None,
        item_int_fids: Optional[List[int]] = None,
    ) -> None:
        super().__init__()

        self.d_model = d_model
        self.emb_dim = emb_dim
        self.action_num = action_num
        self.num_queries = num_queries
        self.unk_id_mask_rate = unk_id_mask_rate
        # Per-fid 名字用于 forward 路径里 mask（来自 train/test 实测 unseen 比例 2026-05-13）
        self._user_int_fids = list(user_int_fids) if user_int_fids else []
        self._item_int_fids = list(item_int_fids) if item_int_fids else []
        # MLM 用：每个 fid 的 schema 信息 (fid, vocab_size, length)
        # 这两个属性 MLMWrapper.compute_loss 会读
        self._schema_user_int = [
            (fid, vs, l) for (vs, o, l), fid in
            zip(user_int_feature_specs, self._user_int_fids)
        ] if self._user_int_fids else []
        self._schema_item_int = [
            (fid, vs, l) for (vs, o, l), fid in
            zip(item_int_feature_specs, self._item_int_fids)
        ] if self._item_int_fids else []
        # MLM 给 sideinfo fid 顺序的查询用
        self._mlm_seq_sideinfo_fids = dict(seq_sideinfo_fids) if seq_sideinfo_fids else {}
        self.use_target_attention = use_target_attention
        # 实测 train/test unseen records 比例（详见 project_data_analysis_2026_05_13.md）
        # 仅在 self.training 时才生效；mask_rate 设为实测值
        self._ns_fid_mask_rates: Dict[str, float] = {
            'item_int_feats_16': 0.07,   # 实测 6.39%
            'item_int_feats_11': 0.02,   # 实测 1.58%
            'item_int_feats_7':  0.005,
            'item_int_feats_12': 0.005,
            'item_int_feats_8':  0.003,
        }
        self.seq_domains = sorted(seq_vocab_sizes.keys())  # deterministic order
        self.num_sequences = len(self.seq_domains)
        self.num_time_buckets = num_time_buckets
        self.rank_mixer_mode = rank_mixer_mode
        self.use_rope = use_rope
        self.emb_skip_threshold = emb_skip_threshold
        self.seq_id_threshold = seq_id_threshold
        self.ns_tokenizer_type = ns_tokenizer_type

        # ================== NS Tokens Construction ==================

        if ns_tokenizer_type == 'group':
            # Original: one NS token per group
            self.user_ns_tokenizer = GroupNSTokenizer(
                feature_specs=user_int_feature_specs,
                groups=user_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                emb_skip_threshold=emb_skip_threshold,
            )
            num_user_ns = len(user_ns_groups)

            self.item_ns_tokenizer = GroupNSTokenizer(
                feature_specs=item_int_feature_specs,
                groups=item_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                emb_skip_threshold=emb_skip_threshold,
            )
            num_item_ns = len(item_ns_groups)
        elif ns_tokenizer_type == 'rankmixer':
            # RankMixer paper style: all embeddings cat → split → project
            # 0 means auto: fall back to group count
            if user_ns_tokens <= 0:
                user_ns_tokens = len(user_ns_groups)
            if item_ns_tokens <= 0:
                item_ns_tokens = len(item_ns_groups)
            self.user_ns_tokenizer = RankMixerNSTokenizer(
                feature_specs=user_int_feature_specs,
                groups=user_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                num_ns_tokens=user_ns_tokens,
                emb_skip_threshold=emb_skip_threshold,
            )
            num_user_ns = user_ns_tokens

            self.item_ns_tokenizer = RankMixerNSTokenizer(
                feature_specs=item_int_feature_specs,
                groups=item_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                num_ns_tokens=item_ns_tokens,
                emb_skip_threshold=emb_skip_threshold,
            )
            num_item_ns = item_ns_tokens
        else:
            raise ValueError(f"Unknown ns_tokenizer_type: {ns_tokenizer_type}")

        # User dense feature projection (if available)
        self.has_user_dense = user_dense_dim > 0
        if self.has_user_dense:
            self.user_dense_proj = nn.Sequential(
                nn.Linear(user_dense_dim, d_model),
                nn.LayerNorm(d_model),
            )

        # ===== UE 分离 + count fid pair 加权 =====
        # 仅当传入 user_dense_feature_dims（new path）才启用，否则 fallback 到老 user_dense_proj
        self._use_ue_split = (user_dense_feature_dims is not None
                              and self.has_user_dense)
        self._ue_dense_indices: List[Tuple[int, int]] = []      # [(offset, dim), ...]
        self._count_dense_indices: List[Tuple[int, int, int]] = []  # [(offset, dim, fid), ...]
        if self._use_ue_split:
            offset = 0
            ue_total_dim = 0
            for fid, dim in user_dense_feature_dims:
                if fid in UE_DENSE_FIDS:
                    self._ue_dense_indices.append((offset, dim))
                    ue_total_dim += dim
                elif fid in COUNT_PAIR_FIDS:
                    self._count_dense_indices.append((offset, dim, fid))
                offset += dim

            # UE 投影
            if ue_total_dim > 0:
                self.ue_dense_proj = nn.Sequential(
                    nn.Linear(ue_total_dim, d_model),
                    nn.LayerNorm(d_model),
                )
            else:
                self.ue_dense_proj = None

            # Count pair：per-fid dense projection + learnable alpha
            self.count_pair_dense_projs = nn.ModuleDict()
            self.count_pair_alphas = nn.ParameterDict()
            # 同时记录每个 count fid 在 user_int 中的位置（offset, length, vs）
            # 以便复用 user_ns_tokenizer 的 int emb 表
            self._count_fid_to_int_specs_idx: Dict[int, int] = {}
            fid_to_specs_idx = {fid: i for i, fid in enumerate(self._user_int_fids)} \
                if self._user_int_fids else {}
            for off, dim, fid in self._count_dense_indices:
                if fid in fid_to_specs_idx:
                    self._count_fid_to_int_specs_idx[fid] = fid_to_specs_idx[fid]
                    self.count_pair_dense_projs[str(fid)] = nn.Linear(dim, emb_dim)
                    # init alpha=0.5（sigmoid(0)=0.5），让 int 和 dense 平等开始
                    self.count_pair_alphas[str(fid)] = nn.Parameter(torch.tensor(0.0))

            n_pairs = len(self.count_pair_dense_projs)
            if n_pairs > 0:
                self.count_pair_proj = nn.Sequential(
                    nn.Linear(emb_dim * n_pairs, d_model),
                    nn.LayerNorm(d_model),
                )
            else:
                self.count_pair_proj = None
            logging.info(
                f"[UE split] enabled: ue_dim={ue_total_dim}, "
                f"count_pair_fids={len(self._count_dense_indices)}, "
                f"int-emb-reused={n_pairs}"
            )

        # Item dense feature projection (if available)
        self.has_item_dense = item_dense_dim > 0
        if self.has_item_dense:
            self.item_dense_proj = nn.Sequential(
                nn.Linear(item_dense_dim, d_model),
                nn.LayerNorm(d_model),
            )

        # ================== Time context features (Beijing 时区) ==================
        # Sample 级 vs Seq 级**用法不同**（前者决定 label，后者决定 seq attention），
        # 且 seq 查表次数比 sample 多 ~1500x，共享会让 sample 视角学不到自己的语义。
        # → 分开两套表。
        # 1-indexed (0 留 padding)：hour 1-24, dow 1-7, time-of-day 1-4

        # Sample 级 hour emb（当前 use_time_features=True 时 sample_hour 仍硬编码 None；
        # 留这张表是为兼容旧 state_dict，参数小）
        self.sample_hour_emb = nn.Embedding(24 + 1, d_model, padding_idx=0)

        # Seq per-position: 每个域**独立**emb（hour + dow），不共享
        # 4 × (25 + 8) × D = 4 × 33 × 64 = 8.4K 参数（极小）
        self.per_domain_hour_embs = nn.ModuleDict({
            d: nn.Embedding(24 + 1, d_model, padding_idx=0)
            for d in self.seq_domains
        })
        self.per_domain_dow_embs = nn.ModuleDict({
            d: nn.Embedding(7 + 1, d_model, padding_idx=0)
            for d in self.seq_domains
        })

        # NLIR-lite seq gate (per-domain，防 SCP)
        # 4 × (D × D + D) = 4 × (4096 + 64) = 16.6K 参数（小）
        self.use_seq_gating = use_seq_gating
        if use_seq_gating:
            self.per_domain_seq_gates = nn.ModuleDict({
                d: SeqGate(d_model) for d in self.seq_domains
            })

        # FiLM-style input-dependent gating for time emb fusion:
        #   α_eff(token) = sigmoid(gate_proj · [sideinfo_proj_out ; time_emb]) + tanh(β)
        #   token_emb += α_eff * time_emb
        # - per-token gating：不同 item 在不同时间得到不同时间权重
        # - tanh(β)：global baseline，硬限 ±1 防爆（β 任意值 → tanh ∈ (-1,1)）
        # - β init=-0.4 → tanh(-0.4)≈-0.38 → 初始 α_eff ≈ sigmoid(0)+(-0.38) = 0.12（软启动）
        # - α_eff 实际范围 ⊂ (-1, 2)，安全且仍有 amplify/mute 灵活度
        # 参数：3 branches × 4 domains × [Linear(2D,1)=2D+1 params + 1 β] ≈ 1.6K params，可忽略
        self.gate_time_bucket = nn.ModuleDict({
            d: nn.Linear(2 * d_model, 1) for d in self.seq_domains
        })
        self.gate_pos_hour = nn.ModuleDict({
            d: nn.Linear(2 * d_model, 1) for d in self.seq_domains
        })
        self.gate_pos_dow = nn.ModuleDict({
            d: nn.Linear(2 * d_model, 1) for d in self.seq_domains
        })
        self.beta_time_bucket = nn.ParameterDict({
            d: nn.Parameter(torch.tensor(-0.4)) for d in self.seq_domains
        })
        self.beta_pos_hour = nn.ParameterDict({
            d: nn.Parameter(torch.tensor(-0.4)) for d in self.seq_domains
        })
        self.beta_pos_dow = nn.ParameterDict({
            d: nn.Parameter(torch.tensor(-0.4)) for d in self.seq_domains
        })

        # Total NS token count
        self.num_ns = (num_user_ns + (1 if self.has_user_dense else 0)
                       + num_item_ns + (1 if self.has_item_dense else 0))

        # ================== Check d_model % T == 0 constraint (full mode only) ==================
        T = num_queries * self.num_sequences + self.num_ns
        if rank_mixer_mode == 'full' and d_model % T != 0:
            valid_T_values = [t for t in range(1, d_model + 1) if d_model % t == 0]
            raise ValueError(
                f"d_model={d_model} must be divisible by T=num_queries*num_sequences+num_ns="
                f"{num_queries}*{self.num_sequences}+{self.num_ns}={T}. "
                f"Valid T values for d_model={d_model}: {valid_T_values}"
            )

        # ================== Seq Tokens Embedding ==================
        # seq_id_threshold decides which features inside the seq tokenizer are
        # treated as id features (they receive extra dropout). It is fully
        # independent of emb_skip_threshold (which skips Embedding creation).
        self.seq_id_emb_dropout = nn.Dropout(dropout_rate * 2)

        # 闭包变量给 _make_seq_embs 用（避免改它的签名不太多）
        _semantic_id_codes = semantic_id_codes or {}
        _seq_sideinfo_fids = seq_sideinfo_fids or {}

        def _make_seq_embs(domain_name, vocab_sizes):
            """Create embedding list. 优先级: SemanticID > skip(vs=0/超阈值) > nn.Embedding。"""
            sideinfo_fids = _seq_sideinfo_fids.get(domain_name, [])
            leaf_fid = LEAF_FID_PER_DOMAIN.get(domain_name)
            sem_data = _semantic_id_codes.get(domain_name)

            embs_raw = []
            sem_count = 0
            for pos, vs in enumerate(vocab_sizes):
                # 该位置是该域的 leaf fid 且 codebook 已加载 → 用 SemanticID
                is_leaf = (
                    sem_data is not None
                    and leaf_fid is not None
                    and pos < len(sideinfo_fids)
                    and sideinfo_fids[pos] == leaf_fid
                )
                if is_leaf:
                    embs_raw.append(SemanticIDEmbedding(
                        leaves=sem_data['leaves'],
                        codes=sem_data['codes'],
                        num_clusters=sem_data['num_clusters'],
                        num_levels=sem_data['num_levels'],
                        emb_dim=emb_dim,
                        padding_idx=0,
                    ))
                    sem_count += 1
                    logging.info(
                        f"    [{domain_name}] fid{leaf_fid} (vs={vs}) → SemanticIDEmbedding "
                        f"({sem_data['num_levels']}×{sem_data['num_clusters']}, "
                        f"{len(sem_data['leaves'])} known IDs)"
                    )
                    continue

                skip = int(vs) <= 0 or (emb_skip_threshold > 0 and int(vs) > emb_skip_threshold)
                if skip:
                    embs_raw.append(None)
                else:
                    embs_raw.append(nn.Embedding(int(vs) + 1, emb_dim, padding_idx=0))
            if sem_count > 0:
                logging.info(f"    [{domain_name}] total {sem_count} SemanticID layer(s)")
            module_list = nn.ModuleList([e for e in embs_raw if e is not None])
            # Map from position index to real index in module_list (-1 if skipped)
            index_map = []
            real_idx = 0
            for e in embs_raw:
                if e is not None:
                    index_map.append(real_idx)
                    real_idx += 1
                else:
                    index_map.append(-1)
            is_id = [int(vs) > seq_id_threshold for vs in vocab_sizes]
            return module_list, index_map, is_id

        # ================== Dynamic Sequence Embeddings ==================
        self._seq_embs = nn.ModuleDict()
        self._seq_emb_index = {}    # domain -> index_map
        self._seq_is_id = {}        # domain -> is_id list
        self._seq_vocab_sizes = {}  # domain -> vocab_sizes list
        self._seq_proj = nn.ModuleDict()

        for domain in self.seq_domains:
            vs = seq_vocab_sizes[domain]
            embs, idx_map, is_id = _make_seq_embs(domain, vs)
            self._seq_embs[domain] = embs
            self._seq_emb_index[domain] = idx_map
            self._seq_is_id[domain] = is_id
            self._seq_vocab_sizes[domain] = vs
            self._seq_proj[domain] = nn.Sequential(
                nn.Linear(len(vs) * emb_dim, d_model),
                nn.LayerNorm(d_model),
            )

        # ================== Time Interval Bucket Embedding (per-domain) ==================
        # 4 × 65 × D = 4 × 65 × 64 = 16.6K 参数（小）
        # 之前是 1 张共享表 self.time_embedding，现在每个域独立学
        if num_time_buckets > 0:
            self.per_domain_time_bucket_embs = nn.ModuleDict({
                d: nn.Embedding(num_time_buckets, d_model, padding_idx=0)
                for d in self.seq_domains
            })

        # ================== HyFormer Components ==================
        # MultiSeqQueryGenerator with optional DIN target attention
        self.query_generator = MultiSeqQueryGenerator(
            d_model=d_model,
            num_ns=self.num_ns,
            num_queries=num_queries,
            num_sequences=self.num_sequences,
            hidden_mult=hidden_mult,
            use_target_attention=use_target_attention,
            num_heads=num_heads,
            dropout=dropout_rate,
        )

        # MultiSeqHyFormerBlock stack
        self.blocks = nn.ModuleList([
            MultiSeqHyFormerBlock(
                d_model=d_model,
                num_heads=num_heads,
                num_queries=num_queries,
                num_ns=self.num_ns,
                num_sequences=self.num_sequences,
                seq_encoder_type=seq_encoder_type,
                hidden_mult=hidden_mult,
                dropout=dropout_rate,
                top_k=seq_top_k,
                causal=seq_causal,
                rank_mixer_mode=rank_mixer_mode,
            )
            for _ in range(num_hyformer_blocks)
        ])

        # ================== RoPE ==================
        if use_rope:
            head_dim = d_model // num_heads
            self.rotary_emb = RotaryEmbedding(dim=head_dim, base=rope_base)
        else:
            self.rotary_emb = None

        # Output projection: 只用 Q tokens + NS tokens（不再 cat seq_pool）
        # 实验显示 cat seq_pool 反而 -0.013 AUC，可能架构对小数据集 overfit
        q_total_dim = num_queries * self.num_sequences * d_model
        ns_total_dim = self.num_ns * d_model
        output_input_dim = q_total_dim + ns_total_dim
        self.output_proj = nn.Sequential(
            nn.Linear(output_input_dim, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )
        # seq_pool 仍然算（mean+max+last）供 MLM aux 用；output_proj 不用
        self.seq_pool_per_domain = 3
        self.seq_pool_dim = self.num_sequences * d_model * self.seq_pool_per_domain

        # Dropout
        self.emb_dropout = nn.Dropout(dropout_rate)

        # Classifier
        self.clsfier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(d_model, action_num)
        )

        # Initialize parameters
        self._init_params()

        # Log emb_skip_threshold filtering stats
        if emb_skip_threshold > 0:
            def _count_filtered(vocab_sizes, emb_index):
                filtered = sum(1 for idx in emb_index if idx == -1)
                return filtered, len(vocab_sizes)
            for domain in self.seq_domains:
                f, t = _count_filtered(self._seq_vocab_sizes[domain], self._seq_emb_index[domain])
                if f > 0:
                    logging.info(f"emb_skip_threshold={emb_skip_threshold}: {domain} skipped {f}/{t} features")
            for name, tokenizer in [
                ("user_ns", self.user_ns_tokenizer),
                ("item_ns", self.item_ns_tokenizer),
            ]:
                f = sum(1 for idx in tokenizer._emb_index if idx == -1)
                t = len(tokenizer._emb_index)
                if f > 0:
                    logging.info(f"emb_skip_threshold={emb_skip_threshold}: {name} skipped {f}/{t} features")

    def _init_params(self) -> None:
        """Applies Xavier initialization to all embedding weights."""
        for domain in self.seq_domains:
            for emb in self._seq_embs[domain]:
                nn.init.xavier_normal_(emb.weight.data)
                emb.weight.data[0, :] = 0

        for tokenizer in [self.user_ns_tokenizer, self.item_ns_tokenizer]:
            for emb in tokenizer.embs:
                nn.init.xavier_normal_(emb.weight.data)
                emb.weight.data[0, :] = 0

        if self.num_time_buckets > 0:
            for emb in self.per_domain_time_bucket_embs.values():
                nn.init.xavier_normal_(emb.weight.data)
                emb.weight.data[0, :] = 0

    def reinit_high_cardinality_params(
        self, cardinality_threshold: int = 1000
    ) -> "set[int]":
        """Reinitializes only high-cardinality embeddings.

        按快手原则（service-individual 类 reset，service-group 类保留）：
        - SemanticIDEmbedding (codebook): 永远跳过（256 行/表，强 group 共享语义）
        - 低基数 emb (vs <= threshold): 跳过（按行被高频更新，无过拟合风险）
        - 高基数 emb (vs > threshold): reset（防个体过拟合）
        - time / hour / dow / tod emb: 不在迭代里，自动跳过

        Args:
            cardinality_threshold: vocab_size 超过这值才 reset。
                推荐 1000：vs ≤ 1000 跳过（低基数高频更新无过拟合），> 1000 才 reset。
                调用方通常通过 args.reinit_cardinality_threshold 控制。
        """
        reinit_count = 0
        skip_count = 0
        reinit_ptrs = set()

        for emb_list, vocab_sizes, emb_index in [
            (self._seq_embs[d], self._seq_vocab_sizes[d], self._seq_emb_index[d])
            for d in self.seq_domains
        ]:
            for i, vs in enumerate(vocab_sizes):
                real_idx = emb_index[i]
                if real_idx == -1:
                    # Skipped by emb_skip_threshold, no embedding to reinit
                    continue
                emb = emb_list[real_idx]
                # SemanticIDEmbedding：codebook 类，绝对不 reset
                # 256 行 × 3 表共享百万 leaf，每行被几千万样本更新，强 group 语义
                if isinstance(emb, SemanticIDEmbedding):
                    skip_count += 1
                    continue
                if int(vs) > cardinality_threshold:
                    nn.init.xavier_normal_(emb.weight.data)
                    emb.weight.data[0, :] = 0
                    reinit_ptrs.add(emb.weight.data_ptr())
                    reinit_count += 1
                else:
                    skip_count += 1

        for tokenizer, specs in [
            (self.user_ns_tokenizer, self.user_ns_tokenizer.feature_specs),
            (self.item_ns_tokenizer, self.item_ns_tokenizer.feature_specs),
        ]:
            for i, (vs, offset, length) in enumerate(specs):
                real_idx = tokenizer._emb_index[i]
                if real_idx == -1:
                    continue
                emb = tokenizer.embs[real_idx]
                if int(vs) > cardinality_threshold:
                    nn.init.xavier_normal_(emb.weight.data)
                    emb.weight.data[0, :] = 0
                    reinit_ptrs.add(emb.weight.data_ptr())
                    reinit_count += 1
                else:
                    skip_count += 1

        # per_domain_time_bucket_embs / per_domain_hour_embs / per_domain_dow_embs
        # 都不在迭代里，自动跳过 reset（时间语义不该 reset）
        if self.num_time_buckets > 0:
            skip_count += len(self.per_domain_time_bucket_embs)

        logging.info(f"Re-initialized {reinit_count} high-cardinality Embeddings "
                     f"(vocab>{cardinality_threshold}), kept {skip_count}")
        return reinit_ptrs

    def get_sparse_params(self) -> List[nn.Parameter]:
        """Returns all embedding table parameters (optimized with Adagrad)."""
        sparse_params = set()
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                sparse_params.add(module.weight.data_ptr())
        return [p for p in self.parameters() if p.data_ptr() in sparse_params]

    def get_dense_params(self) -> List[nn.Parameter]:
        """Returns all non-embedding parameters (optimized with AdamW)."""
        sparse_ptrs = {p.data_ptr() for p in self.get_sparse_params()}
        return [p for p in self.parameters() if p.data_ptr() not in sparse_ptrs]

    def _embed_seq_domain(
        self,
        seq: torch.Tensor,
        sideinfo_embs: nn.ModuleList,
        proj: nn.Module,
        is_id: List[bool],
        emb_index: List[int],
        time_bucket_ids: torch.Tensor,
        domain_name: str,
        vocab_sizes: Optional[List[int]] = None,
        unk_rate: float = 0.0,
        pos_hour: Optional[torch.Tensor] = None,
        pos_dow: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Dict[int, torch.Tensor]]]:
        """Embeds a sequence domain. 用 per-domain time emb 表（每个域独立学）。
        time_bucket / hour / dow 三个时间特征都按 domain_name 查各自的表。"""
        B, S, L = seq.shape
        emb_list = []
        do_mask = self.training and unk_rate > 0 and vocab_sizes is not None
        unk_masks = {} if do_mask else None
        for i in range(S):
            real_idx = emb_index[i] if i < len(emb_index) else -1
            if real_idx == -1:
                # Feature skipped by emb_skip_threshold: output zero vector
                emb_list.append(seq.new_zeros(B, L, self.emb_dim, dtype=torch.float))
            else:
                ids = seq[:, i, :]  # (B, L)
                # Training: 随机把部分非 padding 的 ID 替换成 UNK (= vocab_size，最后一行)
                # 配合 dataset 把 OOB ID 也 clip 到 vocab_size，训练 mask 跟推理冷启走同一行。
                # 对 SemanticIDEmbedding：x=vs 不在 leaves → fallback row 0 → 零向量（设计如此）
                if do_mask:
                    id_mask = torch.rand_like(ids, dtype=torch.float) < unk_rate
                    id_mask = id_mask & (ids > 0)
                    vs_i = int(vocab_sizes[i]) if i < len(vocab_sizes) else 0
                    if vs_i > 0 and id_mask.any():
                        ids = ids.clone()
                        ids[id_mask] = vs_i  # UNK row
                        if unk_masks is not None:
                            unk_masks[i] = id_mask
                emb = sideinfo_embs[real_idx]
                e = emb(ids)  # (B, L, emb_dim)
                if is_id[i] and self.training:
                    e = self.seq_id_emb_dropout(e)
                emb_list.append(e)
        cat_emb = torch.cat(emb_list, dim=-1)  # (B, L, S*emb_dim)
        token_emb = F.gelu(proj(cat_emb))  # (B, L, D)

        # 保存 sideinfo_proj 输出作为 gate 的 context（time emb 加之前）
        sideinfo_proj_out = token_emb  # (B, L, D)

        # Per-domain time_bucket（每个域有独立的 65 桶 emb 表）
        # FiLM-style 门控：α_eff = sigmoid(gate(sideinfo, time_emb)) + tanh(β)
        # tanh(β) 硬限 ±1 防爆
        if self.num_time_buckets > 0:
            tb_emb = self.per_domain_time_bucket_embs[domain_name](time_bucket_ids)
            gate = torch.sigmoid(self.gate_time_bucket[domain_name](
                torch.cat([sideinfo_proj_out, tb_emb], dim=-1)))  # (B, L, 1)
            token_emb = token_emb + (gate + torch.tanh(self.beta_time_bucket[domain_name])) * tb_emb

        # Per-domain per-position hour（每个域独立的 25 桶 emb 表）
        if pos_hour is not None:
            h_emb = self.per_domain_hour_embs[domain_name](pos_hour.long().clamp(0, 24))
            gate = torch.sigmoid(self.gate_pos_hour[domain_name](
                torch.cat([sideinfo_proj_out, h_emb], dim=-1)))
            token_emb = token_emb + (gate + torch.tanh(self.beta_pos_hour[domain_name])) * h_emb

        # Per-domain per-position day-of-week（每个域独立的 8 桶 emb 表）
        if pos_dow is not None:
            d_emb = self.per_domain_dow_embs[domain_name](pos_dow.long().clamp(0, 7))
            gate = torch.sigmoid(self.gate_pos_dow[domain_name](
                torch.cat([sideinfo_proj_out, d_emb], dim=-1)))
            token_emb = token_emb + (gate + torch.tanh(self.beta_pos_dow[domain_name])) * d_emb

        # NLIR-lite gating（防 SCP）：在 seq token 进入跨域 attention 之前过一道 GLU
        if self.use_seq_gating:
            token_emb = self.per_domain_seq_gates[domain_name](token_emb)

        return token_emb, unk_masks

    def _build_user_dense_tok(
        self, user_dense_feats: torch.Tensor, user_int_feats: torch.Tensor
    ) -> torch.Tensor:
        """构造 user_dense_tok (B, 1, d_model)。
        启用 UE-split 时：UE 投影 + count fid 跟 user_int pair 加权
        否则：fallback 到老的 user_dense_proj"""
        if not self._use_ue_split:
            return F.silu(self.user_dense_proj(user_dense_feats)).unsqueeze(1)

        parts: List[torch.Tensor] = []

        # UE 部分：原始投影
        if self.ue_dense_proj is not None and self._ue_dense_indices:
            ue_parts = [user_dense_feats[:, off:off + d]
                        for off, d in self._ue_dense_indices]
            ue_combined = torch.cat(ue_parts, dim=-1)  # (B, ue_total_dim)
            parts.append(self.ue_dense_proj(ue_combined))   # (B, d_model)

        # Count pair 部分
        if self.count_pair_proj is not None and self._count_dense_indices:
            count_pairs: List[torch.Tensor] = []
            for off, dim, fid in self._count_dense_indices:
                if str(fid) not in self.count_pair_dense_projs:
                    continue  # 这个 fid 在 user_int 里没找到对应位置
                # Dense 侧：log1p 抑制长尾
                dense_vals = user_dense_feats[:, off:off + dim]
                dense_log = torch.sign(dense_vals) * torch.log1p(torch.abs(dense_vals))
                dense_emb = self.count_pair_dense_projs[str(fid)](dense_log)  # (B, emb_dim)

                # Int 侧：复用 user_ns_tokenizer 的 emb 表（不双倍参数）
                int_specs_idx = self._count_fid_to_int_specs_idx[fid]
                int_emb_list_idx = self.user_ns_tokenizer._emb_index[int_specs_idx]
                if int_emb_list_idx < 0:
                    # 这个 fid 在 NS tokenizer 被 emb_skip 跳过 → 用 dense 单独
                    pair_emb = dense_emb
                else:
                    int_emb_table = self.user_ns_tokenizer.embs[int_emb_list_idx]
                    vs_int, int_offset, int_length = self.user_ns_tokenizer.feature_specs[int_specs_idx]
                    int_ids = user_int_feats[:, int_offset:int_offset + int_length].long()
                    int_emb = int_emb_table(int_ids)  # (B, int_length, emb_dim)
                    # 多值 mean pooling 忽略 padding=0
                    mask = (int_ids != 0).float().unsqueeze(-1)
                    int_emb_pool = (int_emb * mask).sum(1) / mask.sum(1).clamp(min=1)  # (B, emb_dim)

                    # Pair 加权：alpha 是可学的 scalar，sigmoid 限制 [0,1]
                    alpha = torch.sigmoid(self.count_pair_alphas[str(fid)])
                    pair_emb = alpha * int_emb_pool + (1 - alpha) * dense_emb
                count_pairs.append(pair_emb)

            if count_pairs:
                count_combined = torch.cat(count_pairs, dim=-1)  # (B, n_pairs * emb_dim)
                parts.append(self.count_pair_proj(count_combined))  # (B, d_model)

        if not parts:
            # 极端情况都没有 → 退回原始
            return F.silu(self.user_dense_proj(user_dense_feats)).unsqueeze(1)
        return F.silu(sum(parts)).unsqueeze(1)  # (B, 1, d_model)

    def _resolve_unk_rate(self, domain: str) -> float:
        """从 self.unk_id_mask_rate（float 或 dict）解析出该域的 rate。"""
        r = self.unk_id_mask_rate
        if isinstance(r, dict):
            return float(r.get(domain, 0.0))
        return float(r)

    def _build_time_context(self, inputs: "ModelInput") -> Optional[torch.Tensor]:
        """Sample 级时间上下文 (B, d_model)。仅 hour，没字段就返 None。"""
        if inputs.hour_of_day is None:
            return None
        return self.sample_hour_emb(inputs.hour_of_day.long().clamp(0, 24))  # (B, d_model)

    def _make_padding_mask(
        self, seq_len: torch.Tensor, max_len: int
    ) -> torch.Tensor:
        """Generates a padding mask from sequence lengths."""
        device = seq_len.device
        idx = torch.arange(max_len, device=device).unsqueeze(0)  # (1, max_len)
        return idx >= seq_len.unsqueeze(1)  # (B, max_len)

    def _run_multi_seq_blocks(
        self,
        q_tokens_list: list,
        ns_tokens: torch.Tensor,
        seq_tokens_list: list,
        seq_masks_list: list,
        apply_dropout: bool = True
    ) -> torch.Tensor:
        """Runs the multi-sequence block stack with dropout and output projection."""
        if apply_dropout:
            q_tokens_list = [self.emb_dropout(q) for q in q_tokens_list]
            ns_tokens = self.emb_dropout(ns_tokens)
            seq_tokens_list = [self.emb_dropout(s) for s in seq_tokens_list]

        curr_qs = q_tokens_list
        curr_ns = ns_tokens
        curr_seqs = seq_tokens_list
        curr_masks = seq_masks_list

        for block in self.blocks:
            # Precompute RoPE cos/sin for each sequence
            rope_cos_list = None
            rope_sin_list = None
            if self.rotary_emb is not None:
                rope_cos_list = []
                rope_sin_list = []
                device = curr_seqs[0].device
                for seq_i in curr_seqs:
                    seq_len = seq_i.shape[1]
                    cos, sin = self.rotary_emb(seq_len, device)
                    rope_cos_list.append(cos)
                    rope_sin_list.append(sin)

            curr_qs, curr_ns, curr_seqs, curr_masks = block(
                q_tokens_list=curr_qs,
                ns_tokens=curr_ns,
                seq_tokens_list=curr_seqs,
                seq_padding_masks=curr_masks,
                rope_cos_list=rope_cos_list,
                rope_sin_list=rope_sin_list,
            )

        # Output: 只用 Q + NS（不再 cat seq_pool 到主任务，避免 overfit）
        B = curr_qs[0].shape[0]
        all_q = torch.cat(curr_qs, dim=1)  # (B, Nq*S, D)
        q_flat = all_q.view(B, -1)         # (B, Nq*S*D)
        ns_flat = curr_ns.view(B, -1)      # (B, Nns*D)
        combined = torch.cat([q_flat, ns_flat], dim=-1)
        output = self.output_proj(combined)  # (B, D)

        # 仍然算 seq_pool（mean+max+last）供 MLM aux 用，主任务不读
        seq_pools = []
        for seq, mask in zip(curr_seqs, curr_masks):
            valid = (~mask).float()
            valid_mask = valid.unsqueeze(-1)
            seq_mean = (seq * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1)
            seq_for_max = seq + mask.unsqueeze(-1).float() * (-1e9)
            seq_max = seq_for_max.max(dim=1)[0]
            L_ = seq.shape[1]
            positions = torch.arange(L_, device=seq.device, dtype=torch.float).unsqueeze(0)
            masked_positions = positions * valid - 1e9 * (1 - valid)
            last_idx = masked_positions.argmax(dim=1)
            last_pool = seq[torch.arange(B, device=seq.device), last_idx]
            seq_pools.extend([seq_mean, seq_max, last_pool])
        seq_pool_flat = torch.cat(seq_pools, dim=-1) if seq_pools else \
                        curr_qs[0].new_zeros(B, 0)

        return output, curr_seqs, curr_masks, (q_flat, ns_flat, seq_pool_flat)

    def _apply_ns_fid_mask(
        self, int_feats: torch.Tensor,
        feature_specs: List[Tuple[int, int, int]],
        fid_list: List[int], prefix: str,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, Dict[str, Any]]]:
        """Per-fid mask（仅 training）：把指定 fid 在 batch 维上随机替换成 UNK (= vocab_size 最后一行)。
        配合 dataset OOB clip 到 vocab_size，训练 mask 跟推理冷启走同一 UNK 行。
        返回 (masked_feats, ns_unk_masks, ns_orig_info)
          ns_unk_masks = {col_name: (B,) bool}
          ns_orig_info = {col_name: {'orig': (B,) or (B, length) long, 'offset': int, 'length': int, 'vs': int, 'fid_idx': int}}
        ns_orig_info 给 MLM head 用：原值 + slice 位置 + vocab_size。
        """
        ns_unk_masks: Dict[str, torch.Tensor] = {}
        ns_orig_info: Dict[str, Dict[str, Any]] = {}
        if not self.training or not self._ns_fid_mask_rates or not fid_list:
            return int_feats, ns_unk_masks, ns_orig_info
        masked = int_feats.clone()
        for fid_idx, ((vs, offset, length), fid) in enumerate(zip(feature_specs, fid_list)):
            col_name = f'{prefix}_{fid}'
            rate = self._ns_fid_mask_rates.get(col_name, 0.0)
            if rate > 0 and int(vs) > 0:
                unk_idx = int(vs)  # UNK = nn.Embedding(vs+1) 的最后一行
                sample_mask = torch.rand(masked.shape[0], device=masked.device) < rate
                # 保存 mask 之前的原值（用作 MLM target）
                if length == 1:
                    orig_vals = int_feats[:, offset].clone().long()  # (B,)
                    masked[sample_mask, offset] = unk_idx
                else:
                    orig_vals = int_feats[:, offset:offset + length].clone().long()  # (B, length)
                    masked[sample_mask, offset:offset + length] = unk_idx
                ns_unk_masks[col_name] = sample_mask
                ns_orig_info[col_name] = {
                    'orig': orig_vals,
                    'offset': offset,
                    'length': length,
                    'vs': int(vs),
                    'fid_idx': fid_idx,
                }
        return masked, ns_unk_masks, ns_orig_info

    def forward(self, inputs: ModelInput):
        """Forward pass。
        训练时返回 (logits, extras_dict)，含 MLM 需要的中间产物；
        评估/推理时返回 logits（保持 0843 的契约）。"""
        # 1. NS tokens: grouped projection（先做 per-fid mask）
        user_int, user_unk_masks, _ = self._apply_ns_fid_mask(
            inputs.user_int_feats,
            self.user_ns_tokenizer.feature_specs,
            self._user_int_fids, 'user_int_feats')
        item_int, item_unk_masks, _ = self._apply_ns_fid_mask(
            inputs.item_int_feats,
            self.item_ns_tokenizer.feature_specs,
            self._item_int_fids, 'item_int_feats')
        ns_unk_masks = {**user_unk_masks, **item_unk_masks}

        user_ns = self.user_ns_tokenizer(user_int)   # (B, num_user_groups, D)
        item_ns = self.item_ns_tokenizer(item_int)   # (B, num_item_groups, D)

        # 全局时间上下文，sum 进 user_dense_tok（不增加 NS 数）
        time_tok = self._build_time_context(inputs)  # (B, D) or None

        ns_parts = [user_ns]
        if self.has_user_dense:
            # 用 mask 后的 user_int 保持前向链一致（虽然当前 count fid 不在 mask 列表）
            user_dense_tok = self._build_user_dense_tok(
                inputs.user_dense_feats, user_int)
            if time_tok is not None:
                user_dense_tok = user_dense_tok + time_tok.unsqueeze(1)
            ns_parts.append(user_dense_tok)
        # 构建 item-side parts，DIN 开关下额外 cat 成 item_ns_tokens 作 target query
        item_parts = [item_ns]
        if self.has_item_dense:
            item_dense_tok = F.silu(self.item_dense_proj(inputs.item_dense_feats)).unsqueeze(1)
            item_parts.append(item_dense_tok)
        item_ns_tokens = torch.cat(item_parts, dim=1) if self.use_target_attention else None

        ns_parts.extend(item_parts)
        ns_tokens = torch.cat(ns_parts, dim=1)  # (B, num_ns, D)

        # 2. Embed each sequence domain
        seq_tokens_list = []
        seq_masks_list = []
        unk_masks_per_domain: Dict[str, Dict[int, torch.Tensor]] = {}
        for domain in self.seq_domains:
            pos_hour = (inputs.seq_pos_hour or {}).get(domain) if inputs.seq_pos_hour else None
            pos_dow = (inputs.seq_pos_dow or {}).get(domain) if inputs.seq_pos_dow else None
            tokens, unk_masks = self._embed_seq_domain(
                inputs.seq_data[domain],
                self._seq_embs[domain], self._seq_proj[domain],
                self._seq_is_id[domain], self._seq_emb_index[domain],
                inputs.seq_time_buckets[domain],
                domain_name=domain,
                vocab_sizes=self._seq_vocab_sizes.get(domain),
                unk_rate=self._resolve_unk_rate(domain),
                pos_hour=pos_hour, pos_dow=pos_dow)
            seq_tokens_list.append(tokens)
            mask = self._make_padding_mask(inputs.seq_lens[domain], inputs.seq_data[domain].shape[2])
            seq_masks_list.append(mask)
            if unk_masks:
                unk_masks_per_domain[domain] = unk_masks

        # 3. Q tokens（DIN 开关传 item_ns_tokens）
        q_tokens_list = self.query_generator(
            ns_tokens, seq_tokens_list, seq_masks_list,
            item_ns_tokens=item_ns_tokens)

        # 4. Blocks + output projection
        output, final_seqs, final_masks, raw_parts = self._run_multi_seq_blocks(
            q_tokens_list, ns_tokens, seq_tokens_list, seq_masks_list,
            apply_dropout=self.training
        )

        # 5. Classifier
        logits = self.clsfier(output)  # (B, action_num)

        if self.training:
            extras = {
                '_curr_seqs': final_seqs,
                '_curr_masks': final_masks,
                '_raw_parts': raw_parts,
                '_output': output,
                '_unk_masks_per_domain': unk_masks_per_domain,
                '_ns_unk_masks': ns_unk_masks,
            }
            return logits, extras
        return logits

    def predict(self, inputs: ModelInput) -> Tuple[torch.Tensor, torch.Tensor]:
        """Runs inference without dropout, returning both logits and embeddings."""
        # Reuses forward logic but without dropout
        user_ns = self.user_ns_tokenizer(inputs.user_int_feats)
        item_ns = self.item_ns_tokenizer(inputs.item_int_feats)

        # 全局时间上下文（跟 forward 一致）
        time_tok = self._build_time_context(inputs)

        ns_parts = [user_ns]
        if self.has_user_dense:
            user_dense_tok = self._build_user_dense_tok(
                inputs.user_dense_feats, inputs.user_int_feats)
            if time_tok is not None:
                user_dense_tok = user_dense_tok + time_tok.unsqueeze(1)
            ns_parts.append(user_dense_tok)

        # 构建 item_parts 并组装 item_ns_tokens（DIN 开关下作为 target query）
        item_parts = [item_ns]
        if self.has_item_dense:
            item_dense_tok = F.silu(self.item_dense_proj(inputs.item_dense_feats)).unsqueeze(1)
            item_parts.append(item_dense_tok)
        item_ns_tokens = torch.cat(item_parts, dim=1) if self.use_target_attention else None

        ns_parts.extend(item_parts)
        ns_tokens = torch.cat(ns_parts, dim=1)

        seq_tokens_list = []
        seq_masks_list = []
        for domain in self.seq_domains:
            pos_hour = (inputs.seq_pos_hour or {}).get(domain) if inputs.seq_pos_hour else None
            pos_dow = (inputs.seq_pos_dow or {}).get(domain) if inputs.seq_pos_dow else None
            tokens, _ = self._embed_seq_domain(   # 推理时不需要 unk_masks，丢掉
                inputs.seq_data[domain],
                self._seq_embs[domain], self._seq_proj[domain],
                self._seq_is_id[domain], self._seq_emb_index[domain],
                inputs.seq_time_buckets[domain],
                domain_name=domain,
                vocab_sizes=self._seq_vocab_sizes.get(domain),
                unk_rate=0.0,
                pos_hour=pos_hour, pos_dow=pos_dow)
            seq_tokens_list.append(tokens)
            mask = self._make_padding_mask(inputs.seq_lens[domain], inputs.seq_data[domain].shape[2])
            seq_masks_list.append(mask)

        q_tokens_list = self.query_generator(
            ns_tokens, seq_tokens_list, seq_masks_list,
            item_ns_tokens=item_ns_tokens)

        output, _, _, _ = self._run_multi_seq_blocks(   # 推理时丢掉 raw_parts / final_seqs
            q_tokens_list, ns_tokens, seq_tokens_list, seq_masks_list,
            apply_dropout=False
        )

        logits = self.clsfier(output)
        return logits, output
