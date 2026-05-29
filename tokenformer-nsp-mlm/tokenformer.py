"""TokenFormer: unified token stream for multi-field + sequential recommendation.

Implements the architecture from "TokenFormer: Unify the Multi-Field and
Sequential Recommendation Worlds" (Tencent, arXiv 2604.13737):
  - Unified token stream  X = [F | <SEP> | T | <SEP> | V]
    F = non-sequential static fields (user + item static), all mapped to RoPE
        position 0 so they behave like FM-style symmetric features.
    T = sequential behavior tokens (concat of all sequence domains), each
        carries a chronological time index (re-using seq_time_buckets).
    V = target/candidate item representation; positioned at L_max + 1 and
        used for the final prediction.
  - Unified Interaction Block (UIB) with:
      * BFTS attention: bottom L_f layers do full causal attention, top L_s
        layers do shrinking-window SWA, all with Non-Sequence Token Discarding
        after L_f (Eq. 14/15).
      * NLIR: I_tilde = sigmoid(X·W_G) * A, then I = X + I_tilde (Eq. 16-18).
      * SwiGLU FFN with RMSNorm pre-norm (Eq. 19).

The model is a drop-in replacement for PCVRHyFormer — it accepts the same
ModelInput contract and returns the same (logits) / (logits, extras) signatures.
Sequence embedding (per-domain SemanticID + time bucket + FiLM gate + SeqGate)
is delegated to a private PCVRHyFormer instance whose _embed_seq_domain and
RankMixerNSTokenizer code we directly reuse — this keeps the TokenFormer file
focused on the unified attention path and avoids reimplementing well-tested
embedding logic.
"""

import logging
import math
from typing import Any, Dict, List, NamedTuple, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import (
    COUNT_PAIR_FIDS,
    UE_DENSE_FIDS,
    LEAF_FID_PER_DOMAIN,
    ModelInput,
    PCVRHyFormer,
    RankMixerNSTokenizer,
    GroupNSTokenizer,
    RotaryEmbedding,
    SemanticIDEmbedding,
    SeqGate,
    SwiGLU,
    apply_rope_to_tensor,
    rotate_half,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Building Blocks
# ═══════════════════════════════════════════════════════════════════════════════


class RMSNorm(nn.Module):
    """Llama-style RMSNorm.

    Normalizes by RMS along the last dimension and applies a learnable per-channel
    gain. No bias, no mean-subtraction.
    """

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Keep computation in the input dtype (bf16-friendly).
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class SwiGLUFFN(nn.Module):
    """SwiGLU FFN (Eq. 19): H = (Swish(I~ W1) ⊙ (I~ W2)) W3."""

    def __init__(self, d_model: int, hidden_mult: int = 4) -> None:
        super().__init__()
        hidden_dim = d_model * hidden_mult
        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w2 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class PerFieldResSwiGLUTokenizer(nn.Module):
    """Per-field tokenization with Residual SwiGLU per token.

    每 fid 1 token：
      emb = emb_layer[fid](value)              # (B, emb_dim) [emb 表跟 RankMixerNSTokenizer 共享]
      I   = optional Linear(emb)               # (B, d_model) [emb_dim != d_model 时]
      tok = I + SwiGLU(RMSNorm(I))             # 残差 LLM-style block

    Skipped fids (vs ≤ 0 或 vs > emb_skip_threshold) → 共享 learnable fallback token，
    同样过 ResSwiGLU。
    """

    def __init__(
        self,
        ns_tokenizer: "RankMixerNSTokenizer",
        d_model: int,
        hidden_mult: int = 4,
    ) -> None:
        super().__init__()
        # 引用 emb 表（共享 sparse params，state_dict 兼容）
        self.embs: nn.ModuleList = ns_tokenizer.embs
        self._emb_index: List[int] = list(ns_tokenizer._emb_index)
        self.feature_specs: List[Tuple[int, int, int]] = list(ns_tokenizer.feature_specs)
        self.d_model = d_model
        emb_dim = ns_tokenizer.emb_dim
        # 可选投影 emb_dim → d_model
        self.proj: Optional[nn.Linear] = (
            nn.Linear(emb_dim, d_model, bias=False) if emb_dim != d_model else None
        )
        # Residual SwiGLU block：所有 fid 共享同一个 ResSwiGLU
        # 参数：RMSNorm(D) + SwiGLU(D, hidden_mult) ≈ D + 3*D*hidden_mult*D = D + 3*hidden_mult*D²
        # 64 + 3*4*64² = 49K params，可忽略
        self.res_norm = RMSNorm(d_model)
        self.res_ffn = SwiGLUFFN(d_model, hidden_mult=hidden_mult)
        # Fallback token for skipped fids
        self.fallback = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.fallback, std=0.02)

    def forward(self, int_feats: torch.Tensor) -> torch.Tensor:
        """
        Args:
            int_feats: (B, total_int_dim)
        Returns:
            (B, num_fids, d_model)
        """
        B = int_feats.shape[0]
        tokens: List[torch.Tensor] = []
        for fid_idx, (vs, offset, length) in enumerate(self.feature_specs):
            real_idx = self._emb_index[fid_idx]
            if real_idx < 0:
                tok = self.fallback.to(int_feats.dtype).expand(B, 1, -1)
            else:
                values = int_feats[:, offset:offset + length].long().clamp(min=0, max=int(vs))
                emb_out = self.embs[real_idx](values)         # (B, length, emb_dim)
                if length > 1:
                    emb_out = emb_out.mean(dim=1, keepdim=True)
                if self.proj is not None:
                    emb_out = self.proj(emb_out)              # (B, 1, d_model)
                tok = emb_out
            tokens.append(tok)
        I = torch.cat(tokens, dim=1)                          # (B, num_fids, d_model)
        # ResSwiGLU: token = I + SwiGLU(RMSNorm(I))
        out = I + self.res_ffn(self.res_norm(I))
        return out


def apply_rope_per_sample(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply RoPE rotation with per-sample positions.

    Args:
        x: (B, H, N, HD)
        cos: (B, N, HD)  per-sample, per-position cosine values.
        sin: (B, N, HD)

    Returns:
        Rotated tensor (B, H, N, HD).
    """
    # cos/sin: (B, N, HD) → (B, 1, N, HD) so it broadcasts over heads
    cos_ = cos.unsqueeze(1)
    sin_ = sin.unsqueeze(1)
    return x * cos_ + rotate_half(x) * sin_


# ═══════════════════════════════════════════════════════════════════════════════
# TokenFormer Block
# ═══════════════════════════════════════════════════════════════════════════════


class TokenFormerBlock(nn.Module):
    """Unified Interaction Block.

    Layout (Pre-Norm):
        I_tilde = sigmoid(X W_G) * Attn(RMSNorm(X), mask=BFTS)
        I       = X + I_tilde
        H       = SwiGLU(RMSNorm(I))
        X(l+1)  = I + H

    Attention uses F.scaled_dot_product_attention with an explicit additive
    float mask (BFTS + non-seq discard + padding combined into one).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        hidden_mult: int = 4,
        dropout: float = 0.0,
        window_size: Optional[int] = None,
        discard_F: bool = False,
    ) -> None:
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.window_size = window_size  # None → full causal
        self.discard_F = discard_F
        self.dropout = dropout

        self.norm_attn = RMSNorm(d_model)
        self.norm_ffn = RMSNorm(d_model)

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        # NLIR gate projection (Eq. 16): computed from the (pre-norm) X.
        self.W_g = nn.Linear(d_model, d_model, bias=True)
        # Init bias so sigmoid(g)≈0.5 at start → smooth ramp
        nn.init.zeros_(self.W_g.weight)
        nn.init.zeros_(self.W_g.bias)

        self.ffn = SwiGLUFFN(d_model, hidden_mult)

    def _build_attn_mask(
        self,
        N: int,
        num_F: int,
        padding_mask: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Constructs the additive float mask for SDPA.

        Components combined:
          1. Causal (j <= i).
          2. SWA window: i - j < window_size (only when window_size is set).
          3. Non-Sequence Token Discarding: when discard_F=True, F tokens
             (cols 0..num_F-1) are masked out for query rows i >= num_F.
          4. Padding (KV-side): masked positions cannot be attended.

        Returns:
            (B, 1, N, N) float tensor: 0 = visible, -inf = masked.
            Broadcasts over heads.
        """
        B = padding_mask.shape[0]

        # --- per-position causal + SWA mask (N, N) ---
        # i, j coordinates
        i_idx = torch.arange(N, device=device).unsqueeze(1)  # (N, 1)
        j_idx = torch.arange(N, device=device).unsqueeze(0)  # (1, N)
        causal_ok = (j_idx <= i_idx)                          # (N, N) bool
        if self.window_size is not None:
            window_ok = ((i_idx - j_idx) < self.window_size)
            visible = causal_ok & window_ok
        else:
            visible = causal_ok

        # --- non-sequence token discarding (Eq. 15) ---
        if self.discard_F and num_F > 0:
            # For rows i >= num_F, columns [0, num_F-1] are masked.
            # F tokens themselves still see each other (rows i < num_F).
            row_is_non_F = (i_idx >= num_F)                   # (N, 1)
            col_is_F = (j_idx < num_F)                         # (1, N)
            discard = row_is_non_F & col_is_F                  # (N, N)
            visible = visible & (~discard)

        # --- F-F full attention (bidirectional)：所有层启用
        # F 段全在 RoPE pos 0 → FM-style 退化为 dot-product → 对称
        # 深层即使 T/V 不读 F (discard)，保持 F-F 双向不增加 compute（只是 mask -inf 位置变化）
        # F 段自我更新的 representation 不进 V pool，但保持双向对称语义一致
        if num_F > 0:
            both_F = (i_idx < num_F) & (j_idx < num_F)         # (N, N)
            visible = visible | both_F                          # F-F 总是可见

        # Convert to additive float (broadcast to batch)
        mask_2d = torch.zeros((N, N), device=device, dtype=dtype)
        mask_2d = mask_2d.masked_fill(~visible, float('-inf'))
        mask = mask_2d.unsqueeze(0).unsqueeze(0).expand(B, 1, N, N).clone()

        # --- KV-side padding mask: (B, N) True = valid ---
        # Padded positions (False) cannot be attended to.
        invalid_kv = (~padding_mask).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, N)
        # Add -inf along the K dimension for invalid positions.
        mask = mask.masked_fill(invalid_kv, float('-inf'))

        return mask  # (B, 1, N, N)

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor,
        num_F: int,
        rope_cos: Optional[torch.Tensor],
        rope_sin: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """One UIB pass.

        Args:
            x: (B, N, D)
            padding_mask: (B, N) bool, True = valid token.
            num_F: number of static field tokens at the prefix.
            rope_cos: (B, N, head_dim) per-sample cos values.
            rope_sin: (B, N, head_dim) per-sample sin values.
        """
        B, N, D = x.shape
        residual_x = x

        # === Attention branch (Pre-Norm) ===
        x_normed = self.norm_attn(x)

        Q = self.W_q(x_normed).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.W_k(x_normed).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.W_v(x_normed).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        if rope_cos is not None and rope_sin is not None:
            Q = apply_rope_per_sample(Q, rope_cos, rope_sin)
            K = apply_rope_per_sample(K, rope_cos, rope_sin)

        attn_mask = self._build_attn_mask(
            N=N, num_F=num_F, padding_mask=padding_mask,
            device=x.device, dtype=Q.dtype,
        )  # (B, 1, N, N) float

        dropout_p = self.dropout if self.training else 0.0
        A = F.scaled_dot_product_attention(
            Q, K, V,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=False,
        )  # (B, H, N, HD)

        # Rows whose entire kv set is masked (e.g. padded query positions) produce
        # NaN under softmax. Convert to 0 to preserve residual.
        A = torch.nan_to_num(A, nan=0.0)

        A = A.transpose(1, 2).contiguous().view(B, N, D)
        A = self.W_o(A)

        # NLIR (Eq. 16-18): gate from pre-norm X (current literature also uses
        # the layer input; we use x_normed for stability).
        G = torch.sigmoid(self.W_g(x_normed))
        I_tilde = G * A
        I = residual_x + I_tilde

        # === FFN branch (Pre-Norm) ===
        H = self.ffn(self.norm_ffn(I))
        return I + H


# ═══════════════════════════════════════════════════════════════════════════════
# TokenFormer Model
# ═══════════════════════════════════════════════════════════════════════════════


class TokenFormerModel(nn.Module):
    """Unified-token-stream model. Drop-in replacement for PCVRHyFormer.

    Internally composes a `PCVRHyFormer` to reuse all the well-tested
    feature-embedding code paths (NS tokenizers, _embed_seq_domain with
    SemanticID/time/FiLM/SeqGate, _build_user_dense_tok, reinit/sparse-param
    helpers). The unified attention stack is implemented natively here.
    """

    def __init__(
        self,
        # --- same data-schema args as PCVRHyFormer ---
        user_int_feature_specs: List[Tuple[int, int, int]],
        item_int_feature_specs: List[Tuple[int, int, int]],
        user_dense_dim: int,
        item_dense_dim: int,
        seq_vocab_sizes: "Dict[str, List[int]]",
        user_ns_groups: List[List[int]],
        item_ns_groups: List[List[int]],
        # --- TokenFormer-specific hyperparameters ---
        d_model: int = 64,
        num_heads: int = 4,
        num_blocks: int = 4,
        num_full_attn_layers: int = 2,             # L_f
        swa_windows: Optional[List[int]] = None,   # one per L_s layer
        hidden_mult: int = 4,
        dropout_rate: float = 0.01,
        action_num: int = 1,
        max_position: int = 4096,                  # RoPE cache size
        rope_base: float = 10000.0,
        # --- reuse-from-PCVRHyFormer args ---
        emb_dim: int = 64,
        num_time_buckets: int = 65,
        emb_skip_threshold: int = 0,
        seq_id_threshold: int = 10000,
        ns_tokenizer_type: str = 'rankmixer',
        user_ns_tokens: int = 0,
        item_ns_tokens: int = 0,
        seq_sideinfo_fids: Optional[Dict[str, List[int]]] = None,
        semantic_id_codes: Optional[Dict[str, Dict[str, Any]]] = None,
        user_dense_feature_dims: Optional[List[Tuple[int, int]]] = None,
        use_seq_gating: bool = False,
        unk_id_mask_rate: "Union[float, Dict[str, float]]" = 0.0,
        user_int_fids: Optional[List[int]] = None,
        item_int_fids: Optional[List[int]] = None,
        # Per-field tokenization with Residual SwiGLU per token
        # True: user_int 46/item_int 14 各 1 token，每 token 过 ResSwiGLU
        # False: 走 RankMixerNSTokenizer 压缩成 5+2 NS tokens
        per_field: bool = False,
    ) -> None:
        super().__init__()

        if swa_windows is None:
            swa_windows = [32, 16]

        num_swa_layers = num_blocks - num_full_attn_layers
        if num_swa_layers < 0:
            raise ValueError(
                f"num_full_attn_layers ({num_full_attn_layers}) must be <= "
                f"num_blocks ({num_blocks})"
            )
        if num_swa_layers != len(swa_windows):
            raise ValueError(
                f"swa_windows ({swa_windows}) must have length "
                f"num_blocks - num_full_attn_layers = {num_swa_layers}"
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.num_blocks = num_blocks
        self.num_full_attn_layers = num_full_attn_layers
        self.swa_windows = swa_windows
        self.action_num = action_num
        self.max_position = max_position

        # ─────────────────────────────────────────────────────────────────────
        # Reuse PCVRHyFormer for all embedding paths. We only consume:
        #   - user_ns_tokenizer / item_ns_tokenizer
        #   - has_user_dense / user_dense_proj / _build_user_dense_tok
        #   - has_item_dense / item_dense_proj
        #   - _embed_seq_domain (+ all its tables / FiLM gates / SeqGate)
        #   - _build_time_context / sample_hour_emb
        #   - _apply_ns_fid_mask
        #   - reinit_high_cardinality_params / get_sparse_params / get_dense_params
        # ─────────────────────────────────────────────────────────────────────
        # The composed PCVRHyFormer needs num_hyformer_blocks > 0 to construct
        # its own blocks; we never call them from forward, so set 1 to minimize
        # parameter overhead. Same for num_queries.
        self._inner = PCVRHyFormer(
            user_int_feature_specs=user_int_feature_specs,
            item_int_feature_specs=item_int_feature_specs,
            user_dense_dim=user_dense_dim,
            item_dense_dim=item_dense_dim,
            seq_vocab_sizes=seq_vocab_sizes,
            user_ns_groups=user_ns_groups,
            item_ns_groups=item_ns_groups,
            d_model=d_model,
            emb_dim=emb_dim,
            num_queries=1,
            num_hyformer_blocks=1,
            num_heads=num_heads,
            seq_encoder_type='swiglu',  # cheapest; never executed
            hidden_mult=hidden_mult,
            dropout_rate=dropout_rate,
            seq_top_k=50,
            seq_causal=False,
            action_num=action_num,
            num_time_buckets=num_time_buckets,
            rank_mixer_mode='none',     # avoid d_model%T constraint
            use_rope=False,             # we manage RoPE ourselves
            emb_skip_threshold=emb_skip_threshold,
            seq_id_threshold=seq_id_threshold,
            ns_tokenizer_type=ns_tokenizer_type,
            user_ns_tokens=user_ns_tokens,
            item_ns_tokens=item_ns_tokens,
            seq_sideinfo_fids=seq_sideinfo_fids,
            semantic_id_codes=semantic_id_codes,
            user_dense_feature_dims=user_dense_feature_dims,
            use_target_attention=False,
            use_seq_gating=use_seq_gating,
            unk_id_mask_rate=unk_id_mask_rate,
            user_int_fids=user_int_fids,
            item_int_fids=item_int_fids,
        )

        # Convenience aliases (read-only references; modules remain owned by _inner)
        # T 段使用 timestamp 混合排列（time-aligned interleaving）→ concat 顺序无关
        # 各 domain token 按 time_bucket 排序，segment embedding 标记原 domain
        self.seq_domains: List[str] = list(self._inner.seq_domains)
        self.num_sequences: int = self._inner.num_sequences
        self.num_time_buckets: int = num_time_buckets

        # Per-field tokenizer with ResSwiGLU（共用 _inner 的 emb 表）
        # 开启后 user_int 46 fid + item_int 14 fid 各自 1 token，每 token 过 ResSwiGLU
        self.per_field = per_field
        if per_field:
            self.user_per_field = PerFieldResSwiGLUTokenizer(
                self._inner.user_ns_tokenizer, d_model, hidden_mult=hidden_mult)
            self.item_per_field = PerFieldResSwiGLUTokenizer(
                self._inner.item_ns_tokenizer, d_model, hidden_mult=hidden_mult)
            # user_dense 拆分专用 ResSwiGLU（ue_token + count_token 各过一道）
            # 共享同一个 ResSwiGLU block（两个 token 都走它，节省参数）
            self.user_dense_res_norm = RMSNorm(d_model)
            self.user_dense_res_ffn = SwiGLUFFN(d_model, hidden_mult=hidden_mult)

            # count_pair 内 alpha 加权前的 LN：稳定 dense_emb 和 int_emb_pool 的 magnitude
            # 否则 alpha 名义 0.5 实际可能被一侧 magnitude 支配（90%+ vs <10%）
            # emb_dim 是 inner 用的 fid emb 维度（一般 = d_model）
            _emb_dim = self._inner.user_ns_tokenizer.emb_dim
            self.cp_dense_ln = nn.LayerNorm(_emb_dim)   # for log1p(dense) → Linear → LN
            self.cp_int_ln = nn.LayerNorm(_emb_dim)     # for mean(emb_table(int)) → LN

            # F 段 segment embedding：区分 user_int(0) / user_dense(1) / item_int(2)
            # 3 × D = 192 params。所有 F 段 token 都在 RoPE pos 0，靠 segment 显式标 source
            self.f_segment_emb = nn.Embedding(3, d_model)
            nn.init.normal_(self.f_segment_emb.weight, mean=0.0, std=0.02)

            # V fusion：按类别 (user_int / user_dense / item_int) cat → Linear → LN
            # 比 mean pool 表达力强（每个 fid 在投影中有独立权重）
            num_user_int_fids = len(self.user_per_field.feature_specs)
            num_item_int_fids = len(self.item_per_field.feature_specs)
            # user_dense token 数：UE_split 启用且两条 path 都有 → 2，否则 1
            num_user_dense_toks = 2 if (self._inner._use_ue_split
                                        and self._inner.ue_dense_proj is not None
                                        and self._inner.count_pair_proj is not None) else 1

            self.v_ui_proj = nn.Sequential(
                nn.Linear(num_user_int_fids * d_model, d_model),
                nn.LayerNorm(d_model),
            )
            self.v_ud_proj = nn.Sequential(
                nn.Linear(num_user_dense_toks * d_model, d_model),
                nn.LayerNorm(d_model),
            )
            self.v_ii_proj = nn.Sequential(
                nn.Linear(num_item_int_fids * d_model, d_model),
                nn.LayerNorm(d_model),
            )
            # 3 个 scalar 可学权重 + softmax 归一化
            # 初始 [0, 0, log(2)] → softmax → [0.25, 0.25, 0.5]
            # 偏置 item 占一半（V 是 target anchor），user 部分平分，模型再 fine-tune
            self.v_cat_weights = nn.Parameter(
                torch.tensor([0.0, 0.0, math.log(2.0)]))
            self.v_res_norm = RMSNorm(d_model)
            self.v_res_ffn = SwiGLUFFN(d_model, hidden_mult=hidden_mult)

            logging.info(
                f"[TokenFormer] per_field=True (ResSwiGLU): user_int "
                f"{len(self.user_per_field.feature_specs)} fids, "
                f"item_int {len(self.item_per_field.feature_specs)} fids, "
                f"user_dense split → 2 tokens (ue + count), "
                f"V = category-pool + softmax-weighted-sum + ResSwiGLU (1 token)"
            )
        else:
            self.user_per_field = None
            self.item_per_field = None
            self.user_dense_res_norm = None
            self.user_dense_res_ffn = None
            self.cp_dense_ln = None
            self.cp_int_ln = None
            self.f_segment_emb = None
            self.v_cat_weights = None
            self.v_res_norm = None
            self.v_res_ffn = None
            self.v_ui_proj = None
            self.v_ud_proj = None
            self.v_ii_proj = None

        # Segment embedding: 区分 T 段中 token 来自哪个 domain
        # num_domains 个 emb，每个 D 维 → 4 × 64 = 256 params
        self.segment_emb = nn.Embedding(self.num_sequences, d_model)
        nn.init.normal_(self.segment_emb.weight, mean=0.0, std=0.02)
        # domain → segment_id 映射（按 seq_domains 字母序: a=0, b=1, c=2, d=3）
        self._domain_to_segment = {d: i for i, d in enumerate(self.seq_domains)}

        # ─────────────────────────────────────────────────────────────────────
        # SEP tokens (learnable). Two of them in the layout [F SEP T SEP V].
        # Init small.
        # ─────────────────────────────────────────────────────────────────────
        self.sep_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.sep_token, mean=0.0, std=0.02)

        # ─────────────────────────────────────────────────────────────────────
        # F / V positions: F is fixed at 0, V at L_max + 1.
        # We expose V_position so it stays under max_position.
        # ─────────────────────────────────────────────────────────────────────
        # T positions come from inputs.seq_time_buckets (values 0..num_time_buckets-1).
        # SEP and V positions go beyond. Use:
        #   SEP_before_T  → num_time_buckets        (1 slot after the max bucket)
        #   SEP_before_V  → num_time_buckets + 1
        #   V             → num_time_buckets + 2
        # All << max_position so the RoPE cache covers them.
        self.sep_t_position = num_time_buckets
        self.sep_v_position = num_time_buckets + 1
        self.v_position = num_time_buckets + 2

        # RoPE cache (per-head_dim). max_seq_len must cover v_position+1.
        rope_max = max(max_position, self.v_position + 1)
        self.rotary_emb = RotaryEmbedding(
            dim=self.head_dim, max_seq_len=rope_max, base=rope_base,
        )

        # ─────────────────────────────────────────────────────────────────────
        # Block stack with BFTS schedule:
        #   layers [0, L_f-1]    → window_size=None,        discard_F=False
        #   layers [L_f, L_f+L_s-1] → window=swa_windows[k], discard_F=True
        # ─────────────────────────────────────────────────────────────────────
        blocks = []
        for layer_idx in range(num_blocks):
            if layer_idx < num_full_attn_layers:
                ws = None
                disc = False
            else:
                ws = swa_windows[layer_idx - num_full_attn_layers]
                disc = True
            blocks.append(TokenFormerBlock(
                d_model=d_model,
                num_heads=num_heads,
                hidden_mult=hidden_mult,
                dropout=dropout_rate,
                window_size=ws,
                discard_F=disc,
            ))
        self.blocks = nn.ModuleList(blocks)

        # ─────────────────────────────────────────────────────────────────────
        # Output head: pool V tokens → 双层 ResSwiGLU + post-LN + linear classifier
        # 主任务（BCE）用最深 head：2 个 ResSwiGLU 残差层 + LN + clsfier
        # ─────────────────────────────────────────────────────────────────────
        self.output_norm = RMSNorm(d_model)
        # 2 个 ResSwiGLU 残差层（主任务最深）
        self.cls_pre_norm1 = RMSNorm(d_model)
        self.cls_pre_ffn1 = SwiGLUFFN(d_model, hidden_mult=hidden_mult)
        self.cls_pre_norm2 = RMSNorm(d_model)
        self.cls_pre_ffn2 = SwiGLUFFN(d_model, hidden_mult=hidden_mult)
        # 双层 ResSwiGLU 之后的 LN（BERT MLM head pattern: transform → LN → projection）
        self.cls_post_ln = nn.LayerNorm(d_model)
        # 最终分类头
        self.clsfier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(d_model, action_num),
        )

        # ─────────────────────────────────────────────────────────────────────
        # F-MLM / V-MLM 头：item_int 被 NS fid mask 替换为 UNK 的位置做 prediction
        # 5 个 fid (item_16/11/7/12/8 由 _ns_fid_mask_rates 硬编码)，每 fid 独立头
        # F 头从 F item_int 段对应位置取 X^L，V 头从 V 位置取 X^L
        # 每 fid vocab_size 不同 → per-fid Linear(d_model, vs_fid + 1)
        # ─────────────────────────────────────────────────────────────────────
        # T-MLM heads（参考 paper + 现有 pretrain_mlm.py）:
        # seq 被 mask 的位置预测**原来的 leaf ID** 通过 SemanticID 3 × 256-way codebook 编码
        # 3 个共享 256-way head (跨 4 个 domain) — 跟 pretrain_mlm 'semantic_id' 模式一致
        # 仅在所有 4 个 domain 都有 SemanticIDEmbedding 时启用
        from model import SemanticIDEmbedding as _SemIDEmb
        sem_ok = all(
            len(self._inner._seq_embs[d]) > 0
            and any(isinstance(m, _SemIDEmb) for m in self._inner._seq_embs[d])
            for d in self.seq_domains
        )
        if per_field and sem_ok:
            # T-NSP shared：1 个 ResSwiGLU transform + 4 个 head (3 codes + 1 domain)
            # 不路由（避免 target leakage + train/test mismatch）
            # domain 信息通过 X 自带的 segment_emb 隐式提供
            self.t_nsp_pre_norm = RMSNorm(d_model)
            self.t_nsp_pre_ffn = SwiGLUFFN(d_model, hidden_mult=hidden_mult)
            self.t_nsp_post_ln = nn.LayerNorm(d_model)   # post-transform LN（BERT MLM head style）
            self.t_nsp_code_heads = nn.ModuleList([
                nn.Linear(d_model, 256) for _ in range(3)
            ])
            self.t_nsp_dom_head = nn.Linear(d_model, self.num_sequences)
            logging.info(
                f"[TokenFormer] T-NSP shared: 1 ResSwiGLU + post-LN + "
                f"3 × Linear(D, 256) (next leaf codes) + 1 × Linear(D, {self.num_sequences}) (next domain). "
                f"No leakage."
            )
        else:
            self.t_nsp_pre_norm = None
            self.t_nsp_pre_ffn = None
            self.t_nsp_post_ln = None
            self.t_nsp_code_heads = None
            self.t_nsp_dom_head = None
            if per_field:
                logging.warning(
                    f"[TokenFormer] T-NSP disabled: not all domains have SemanticIDEmbedding"
                )

        # F-MLM / V-MLM 都是 per-fid ResSwiGLU + per-fid post-LN + per-fid Linear
        # 5 个独立 transform path each（输入不同 → 专属 transform 表达力更强）
        # 每 fid: input → ResSwiGLU → LN → Linear (BERT MLM head pattern)
        self.f_mlm_heads: nn.ModuleDict = nn.ModuleDict()
        self.f_mlm_pre_norms: nn.ModuleDict = nn.ModuleDict()
        self.f_mlm_pre_ffns: nn.ModuleDict = nn.ModuleDict()
        self.f_mlm_post_lns: nn.ModuleDict = nn.ModuleDict()    # post-transform LN
        self.v_mlm_heads: nn.ModuleDict = nn.ModuleDict()
        self.v_mlm_pre_norms: nn.ModuleDict = nn.ModuleDict()
        self.v_mlm_pre_ffns: nn.ModuleDict = nn.ModuleDict()
        self.v_mlm_post_lns: nn.ModuleDict = nn.ModuleDict()    # post-transform LN
        # 拿到 item_int 的 mask 规则 + feature_specs
        self._mlm_item_fid_to_specs: Dict[int, Tuple[int, int, int, int]] = {}
        # mapping: fid → (vs, offset, length, fid_idx)
        inner = self._inner
        if per_field and inner._item_int_fids and inner._ns_fid_mask_rates:
            for fid_idx, ((vs, offset, length), fid) in enumerate(
                    zip(inner.item_ns_tokenizer.feature_specs, inner._item_int_fids)):
                col_name = f'item_int_feats_{fid}'
                rate = inner._ns_fid_mask_rates.get(col_name, 0.0)
                if rate > 0 and int(vs) > 0:
                    self._mlm_item_fid_to_specs[fid] = (int(vs), offset, length, fid_idx)
                    fid_key = str(fid)
                    # Per-fid head: d_model → vocab_size + 1（含 UNK 行）
                    self.f_mlm_heads[fid_key] = nn.Linear(d_model, int(vs) + 1)
                    self.v_mlm_heads[fid_key] = nn.Linear(d_model, int(vs) + 1)
                    # F-MLM / V-MLM: per-fid ResSwiGLU + post-LN
                    self.f_mlm_pre_norms[fid_key] = RMSNorm(d_model)
                    self.f_mlm_pre_ffns[fid_key] = SwiGLUFFN(d_model, hidden_mult=hidden_mult)
                    self.f_mlm_post_lns[fid_key] = nn.LayerNorm(d_model)
                    self.v_mlm_pre_norms[fid_key] = RMSNorm(d_model)
                    self.v_mlm_pre_ffns[fid_key] = SwiGLUFFN(d_model, hidden_mult=hidden_mult)
                    self.v_mlm_post_lns[fid_key] = nn.LayerNorm(d_model)
            if self._mlm_item_fid_to_specs:
                logging.info(
                    f"[TokenFormer] F-MLM / V-MLM: per-fid (ResSwiGLU + post-LN + Linear); "
                    f"fids: {list(self._mlm_item_fid_to_specs.keys())}"
                )

        # ─────────────────────────────────────────────────────────────────────
        # MLM-compat schema attributes (read by trainer / MLM wrapper).
        # ─────────────────────────────────────────────────────────────────────
        self._schema_user_int = self._inner._schema_user_int
        self._schema_item_int = self._inner._schema_item_int
        self._mlm_seq_sideinfo_fids = self._inner._mlm_seq_sideinfo_fids
        self.unk_id_mask_rate = unk_id_mask_rate

        logging.info(
            f"[TokenFormer] depth={num_blocks} (L_f={num_full_attn_layers}, "
            f"swa_windows={swa_windows}), d_model={d_model}, heads={num_heads}, "
            f"V_pos={self.v_position}, sep_T_pos={self.sep_t_position}"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Param-group helpers (forward to _inner; blocks/sep/clsfier are dense).
    # ─────────────────────────────────────────────────────────────────────────
    def get_sparse_params(self) -> List[nn.Parameter]:
        """All embedding-table params (Adagrad). Comes entirely from _inner."""
        sparse_set = set()
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                sparse_set.add(module.weight.data_ptr())
        return [p for p in self.parameters() if p.data_ptr() in sparse_set]

    def get_dense_params(self) -> List[nn.Parameter]:
        sparse_ptrs = {p.data_ptr() for p in self.get_sparse_params()}
        return [p for p in self.parameters() if p.data_ptr() not in sparse_ptrs]

    def reinit_high_cardinality_params(self, cardinality_threshold: int = 1000) -> "set":
        return self._inner.reinit_high_cardinality_params(cardinality_threshold)

    # ─────────────────────────────────────────────────────────────────────────
    # Stream construction
    # ─────────────────────────────────────────────────────────────────────────
    def _build_user_dense_tokens_split(
        self, user_dense_feats: torch.Tensor, user_int_feats: torch.Tensor,
    ) -> torch.Tensor:
        """把 user_dense 拆成 (ue_token, count_token) 两个 token，各过 ResSwiGLU。

        复用 _inner 的 ue_dense_proj / count_pair_proj / count_pair_alphas 等组件
        （UE-split + count_pair 加权 逻辑不变，只是输出从 sum→1 token 改成各自 1 token）。
        """
        inner = self._inner

        # fallback：如果没启用 UE split（没传 user_dense_feature_dims），退到 1-token 原路径
        if not inner._use_ue_split:
            tok = inner._build_user_dense_tok(user_dense_feats, user_int_feats)  # (B, 1, D)
            return tok + self.user_dense_res_ffn(self.user_dense_res_norm(tok))

        tokens: List[torch.Tensor] = []

        # UE 部分：5 个 UE fid concat → ue_dense_proj
        if inner.ue_dense_proj is not None and inner._ue_dense_indices:
            ue_parts = [user_dense_feats[:, off:off + d]
                        for off, d in inner._ue_dense_indices]
            ue_combined = torch.cat(ue_parts, dim=-1)               # (B, ue_total_dim)
            ue_token = inner.ue_dense_proj(ue_combined).unsqueeze(1)  # (B, 1, D)
            ue_token = ue_token + self.user_dense_res_ffn(self.user_dense_res_norm(ue_token))
            tokens.append(ue_token)

        # Count Pair 部分：5 个 count fid 各自 int×dense alpha 融合 → count_pair_proj
        if inner.count_pair_proj is not None and inner._count_dense_indices:
            count_pairs: List[torch.Tensor] = []
            for off, dim, fid in inner._count_dense_indices:
                if str(fid) not in inner.count_pair_dense_projs:
                    continue
                dense_vals = user_dense_feats[:, off:off + dim]
                dense_log = torch.sign(dense_vals) * torch.log1p(torch.abs(dense_vals))
                dense_emb = inner.count_pair_dense_projs[str(fid)](dense_log)
                # LN 稳定 dense_emb magnitude（防止支配 alpha mixing）
                dense_emb = self.cp_dense_ln(dense_emb)

                int_specs_idx = inner._count_fid_to_int_specs_idx[fid]
                int_emb_list_idx = inner.user_ns_tokenizer._emb_index[int_specs_idx]
                if int_emb_list_idx < 0:
                    pair_emb = dense_emb
                else:
                    int_emb_table = inner.user_ns_tokenizer.embs[int_emb_list_idx]
                    vs_int, int_offset, int_length = inner.user_ns_tokenizer.feature_specs[int_specs_idx]
                    int_ids = user_int_feats[:, int_offset:int_offset + int_length].long()
                    int_emb = int_emb_table(int_ids)
                    mask = (int_ids != 0).float().unsqueeze(-1)
                    int_emb_pool = (int_emb * mask).sum(1) / mask.sum(1).clamp(min=1)
                    # LN 稳定 int_emb_pool magnitude（跟 dense 一致 unit variance）
                    int_emb_pool = self.cp_int_ln(int_emb_pool)
                    alpha = torch.sigmoid(inner.count_pair_alphas[str(fid)])
                    pair_emb = alpha * int_emb_pool + (1 - alpha) * dense_emb
                count_pairs.append(pair_emb)

            if count_pairs:
                count_combined = torch.cat(count_pairs, dim=-1)              # (B, n_pairs * emb_dim)
                count_token = inner.count_pair_proj(count_combined).unsqueeze(1)  # (B, 1, D)
                count_token = count_token + self.user_dense_res_ffn(self.user_dense_res_norm(count_token))
                tokens.append(count_token)

        if not tokens:
            # 极端 fallback：都没拼到，退到原路径
            tok = inner._build_user_dense_tok(user_dense_feats, user_int_feats)
            return tok + self.user_dense_res_ffn(self.user_dense_res_norm(tok))

        return torch.cat(tokens, dim=1)  # (B, 1 or 2, D)

    def _build_F_tokens(
        self,
        inputs: ModelInput,
        apply_mask: bool,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Builds non-sequential field tokens F = [user_ns | user_dense | item_ns].

        item_dense is moved into V (the target). user_ns/item_ns reuse the
        composed PCVRHyFormer's NS tokenizers exactly.
        """
        inner = self._inner

        if apply_mask:
            user_int, user_unk, _ = inner._apply_ns_fid_mask(
                inputs.user_int_feats,
                inner.user_ns_tokenizer.feature_specs,
                inner._user_int_fids, 'user_int_feats')
            item_int, item_unk, item_orig_info = inner._apply_ns_fid_mask(
                inputs.item_int_feats,
                inner.item_ns_tokenizer.feature_specs,
                inner._item_int_fids, 'item_int_feats')
        else:
            user_int = inputs.user_int_feats
            item_int = inputs.item_int_feats
            user_unk, item_unk = {}, {}
            item_orig_info = {}

        # user_int / item_int 分支：
        #   per_field=True  → user_int 46 fid + item_int 14 fid 各自 1 token，每 token 过 ResSwiGLU
        #   per_field=False → RankMixerNSTokenizer 压缩成 5+2 NS tokens（老 baseline）
        if self.per_field:
            user_ns = self.user_per_field(user_int)   # (B, 46, D)
            item_ns = self.item_per_field(item_int)   # (B, 14, D)
        else:
            user_ns = inner.user_ns_tokenizer(user_int)   # (B, 5, D)
            item_ns = inner.item_ns_tokenizer(item_int)   # (B, 2, D)

        # Sample-level time context summed into user_dense_tok (matches PCVRHyFormer).
        time_tok = inner._build_time_context(inputs)  # (B, D) or None

        F_parts: List[torch.Tensor] = [user_ns]
        if inner.has_user_dense:
            # per_field=True → user_dense 拆 2 tokens (ue + count)，各过 ResSwiGLU
            # per_field=False → 老 1-token summary
            if self.per_field:
                user_dense_tok = self._build_user_dense_tokens_split(
                    inputs.user_dense_feats, user_int)         # (B, 2, D) or (B, 1, D) fallback
            else:
                user_dense_tok = inner._build_user_dense_tok(
                    inputs.user_dense_feats, user_int)         # (B, 1, D)
            if time_tok is not None:
                user_dense_tok = user_dense_tok + time_tok.unsqueeze(1)
            F_parts.append(user_dense_tok)

        F_parts.append(item_ns)

        F_tokens = torch.cat(F_parts, dim=1)          # (B, num_F, D)

        # F segment embedding：标识 token 来自 user_int(0) / user_dense(1) / item_int(2)
        # per_field=True 时启用：所有 F token 都在 RoPE pos 0，靠 segment 显式区分 source
        if self.per_field and self.f_segment_emb is not None:
            B, num_F, _D = F_tokens.shape
            num_user_int = user_ns.shape[1]                                 # 46 (per-field) or 5 (RankMixer)
            num_user_dense = (user_dense_tok.shape[1]
                              if inner.has_user_dense else 0)               # 1 or 2
            num_item_int = item_ns.shape[1]                                 # 14 (per-field) or 2 (RankMixer)
            assert num_user_int + num_user_dense + num_item_int == num_F, \
                f"F segment counts mismatch: {num_user_int}+{num_user_dense}+{num_item_int} != {num_F}"
            seg_ids = torch.cat([
                F_tokens.new_zeros(B, num_user_int, dtype=torch.long),                    # 0=user_int
                F_tokens.new_full((B, num_user_dense), 1, dtype=torch.long),              # 1=user_dense
                F_tokens.new_full((B, num_item_int), 2, dtype=torch.long),                # 2=item_int
            ], dim=1)
            F_tokens = F_tokens + self.f_segment_emb(seg_ids)

        ns_unk_masks = {**user_unk, **item_unk}
        return F_tokens, ns_unk_masks, item_int, item_orig_info

    def _build_V_tokens(
        self, inputs: ModelInput, item_int: torch.Tensor,
        F_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Builds target token V (1 token).

        per_field=True: 从 F_tokens 按类别 (user_int / user_dense / item_int) pool，
                       学习加权后 ResSwiGLU → 1 个 fused token，融合 user+item 全特征
        per_field=False: v1 老路径，V = item_ns.mean (1 token) 或 item_dense_proj
        """
        inner = self._inner

        # ─── per_field=True：从 F 按类别 cat + Linear + LN → ResSwiGLU ───
        if (self.per_field and F_tokens is not None
                and self.v_cat_weights is not None):
            # F_tokens layout: [user_int_per_field | user_dense_split | item_int_per_field]
            B = F_tokens.shape[0]
            D = F_tokens.shape[-1]
            num_user_int = len(self.user_per_field.feature_specs)
            num_item_int = len(self.item_per_field.feature_specs)
            num_user_dense_toks = F_tokens.shape[1] - num_user_int - num_item_int

            # 类别切片 → flatten → Linear + LN
            ui_flat = F_tokens[:, 0:num_user_int, :].reshape(B, num_user_int * D)
            ud_flat = F_tokens[:, num_user_int:num_user_int + num_user_dense_toks, :].reshape(B, num_user_dense_toks * D)
            ii_flat = F_tokens[:, num_user_int + num_user_dense_toks:, :].reshape(B, num_item_int * D)

            ui_pool = self.v_ui_proj(ui_flat).unsqueeze(1)             # (B, 1, D)
            ud_pool = self.v_ud_proj(ud_flat).unsqueeze(1)             # (B, 1, D)
            ii_pool = self.v_ii_proj(ii_flat).unsqueeze(1)             # (B, 1, D)

            # Softmax 归一化可学权重（init=[0,0,log2] → [0.25, 0.25, 0.5]）
            # item 占一半偏置（V 是 target anchor），模型可以再调整
            w = torch.softmax(self.v_cat_weights, dim=0)
            fused = w[0] * ui_pool + w[1] * ud_pool + w[2] * ii_pool   # (B, 1, D)

            # ResSwiGLU
            V = fused + self.v_res_ffn(self.v_res_norm(fused))          # (B, 1, D)
            return V

        # ─── per_field=False：v1 老路径 ───
        if inner.has_item_dense:
            V = F.silu(inner.item_dense_proj(inputs.item_dense_feats)).unsqueeze(1)
            return V  # (B, 1, D)
        # Fallback: re-pool item_ns into a single token.
        item_ns = inner.item_ns_tokenizer(item_int)
        return item_ns.mean(dim=1, keepdim=True)

    def _build_T_tokens(
        self, inputs: ModelInput,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Dict[int, torch.Tensor]]]:
        """Embeds each sequence domain and concatenates into a unified T stream.

        Returns:
            T_tokens: (B, T_total, D) where T_total = sum_i L_i across domains.
            T_padding: (B, T_total) bool, True = valid token.
            T_positions: (B, T_total) long, chronological time bucket per token.
            unk_masks_per_domain: per-domain id-mask info for MLM.
        """
        inner = self._inner
        token_chunks: List[torch.Tensor] = []
        mask_chunks: List[torch.Tensor] = []
        pos_chunks: List[torch.Tensor] = []
        seg_chunks: List[torch.Tensor] = []
        unk_masks_per_domain: Dict[str, Dict[int, torch.Tensor]] = {}

        # 跟踪 leaf MLM 信息（每 domain 一份原 leaf_id + mask）
        leaf_orig_chunks: List[torch.Tensor] = []
        leaf_mask_chunks: List[torch.Tensor] = []

        for domain in self.seq_domains:
            pos_hour = (inputs.seq_pos_hour or {}).get(domain) if inputs.seq_pos_hour else None
            pos_dow = (inputs.seq_pos_dow or {}).get(domain) if inputs.seq_pos_dow else None

            # ── T-MLM target 保存：embed 前先取该域 leaf fid 的原值 ──
            leaf_fid = LEAF_FID_PER_DOMAIN.get(domain)
            sideinfo_fids = inner._mlm_seq_sideinfo_fids.get(domain, [])
            leaf_pos_in_sideinfo = (sideinfo_fids.index(leaf_fid)
                                    if leaf_fid in sideinfo_fids else -1)
            if leaf_pos_in_sideinfo >= 0:
                # seq_data[domain]: (B, S, L), 第 leaf_pos 行是 leaf ID
                leaf_orig = inputs.seq_data[domain][:, leaf_pos_in_sideinfo, :].clone().long()  # (B, L)
            else:
                leaf_orig = None

            tokens, unk_masks = inner._embed_seq_domain(
                inputs.seq_data[domain],
                inner._seq_embs[domain],
                inner._seq_proj[domain],
                inner._seq_is_id[domain],
                inner._seq_emb_index[domain],
                inputs.seq_time_buckets[domain],
                domain_name=domain,
                vocab_sizes=inner._seq_vocab_sizes.get(domain),
                unk_rate=inner._resolve_unk_rate(domain) if self.training else 0.0,
                pos_hour=pos_hour,
                pos_dow=pos_dow,
            )  # tokens: (B, L_i, D)

            B, L_i, D = tokens.shape
            device = tokens.device

            mask = ~inner._make_padding_mask(inputs.seq_lens[domain], L_i)  # True = valid
            # Position: per-token chronological bucket. Clamp into [0, num_time_buckets-1]
            pos = inputs.seq_time_buckets[domain].long().clamp(
                min=0, max=max(self.num_time_buckets - 1, 0)
            )
            # Segment id: 同一 domain 内所有 token 共享一个 segment_id
            seg_id = torch.full((B, L_i), self._domain_to_segment[domain],
                                dtype=torch.long, device=device)

            # Leaf MLM mask：unk_masks[leaf_pos_in_sideinfo] is (B, L) bool indicating masked positions
            if leaf_orig is not None and unk_masks and leaf_pos_in_sideinfo in unk_masks:
                leaf_mask = unk_masks[leaf_pos_in_sideinfo]            # (B, L) bool
            else:
                leaf_mask = torch.zeros((B, L_i), dtype=torch.bool, device=device)
                if leaf_orig is None:
                    leaf_orig = torch.zeros((B, L_i), dtype=torch.long, device=device)

            token_chunks.append(tokens)
            mask_chunks.append(mask)
            pos_chunks.append(pos)
            seg_chunks.append(seg_id)
            leaf_orig_chunks.append(leaf_orig)
            leaf_mask_chunks.append(leaf_mask)
            if unk_masks:
                unk_masks_per_domain[domain] = unk_masks

        T_tokens = torch.cat(token_chunks, dim=1)         # (B, T_total, D)
        T_padding = torch.cat(mask_chunks, dim=1)         # (B, T_total)
        T_positions = torch.cat(pos_chunks, dim=1)        # (B, T_total)
        T_segments = torch.cat(seg_chunks, dim=1)         # (B, T_total)
        T_leaf_orig = torch.cat(leaf_orig_chunks, dim=1)  # (B, T_total) leaf id
        T_leaf_mask = torch.cat(leaf_mask_chunks, dim=1)  # (B, T_total) bool

        # ───── Time-aligned interleave ─────
        # 按 time_bucket 排序所有 T token；**padded token 排到最前面**（开头）
        sort_key = T_positions.clone()
        sort_key = torch.where(T_padding, sort_key, torch.full_like(sort_key, -1))
        sort_idx = torch.argsort(sort_key, dim=1, stable=True)   # (B, T_total)

        # 用 sort_idx gather 6 个 tensor
        d_idx = sort_idx.unsqueeze(-1).expand(-1, -1, T_tokens.shape[-1])
        T_tokens    = torch.gather(T_tokens, 1, d_idx)
        T_padding   = torch.gather(T_padding, 1, sort_idx)
        T_positions = torch.gather(T_positions, 1, sort_idx)
        T_segments  = torch.gather(T_segments, 1, sort_idx)
        T_leaf_orig = torch.gather(T_leaf_orig, 1, sort_idx)
        T_leaf_mask = torch.gather(T_leaf_mask, 1, sort_idx)

        # 加 segment embedding：让模型知道每个 token 原本来自哪个 domain
        T_tokens = T_tokens + self.segment_emb(T_segments)

        return T_tokens, T_padding, T_positions, T_segments, T_leaf_orig, T_leaf_mask, unk_masks_per_domain

    def _assemble_stream(
        self,
        F_tokens: torch.Tensor,
        T_tokens: torch.Tensor,
        T_padding: torch.Tensor,
        T_positions: torch.Tensor,
        V_tokens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int, int]:
        """Builds X = [F | SEP | T | SEP | V] plus padding mask + per-sample positions.

        Returns:
            X: (B, N, D)
            padding_mask: (B, N) True = valid token.
            positions: (B, N) long, per-sample RoPE position id.
            num_F, num_sep1_end, num_T_end, num_V_end: section indices.
        """
        B = F_tokens.shape[0]
        device = F_tokens.device
        num_F = F_tokens.shape[1]
        num_T = T_tokens.shape[1]
        num_V = V_tokens.shape[1]

        sep_tok = self.sep_token.to(F_tokens.dtype).expand(B, 1, -1)

        X = torch.cat([F_tokens, sep_tok, T_tokens, sep_tok, V_tokens], dim=1)
        N = X.shape[1]

        # Padding mask
        F_mask = torch.ones((B, num_F), dtype=torch.bool, device=device)
        sep_mask = torch.ones((B, 1), dtype=torch.bool, device=device)
        V_mask = torch.ones((B, num_V), dtype=torch.bool, device=device)
        padding_mask = torch.cat(
            [F_mask, sep_mask, T_padding, sep_mask, V_mask], dim=1
        )  # (B, N)

        # Positions (per sample). F=0, SEP1=sep_t_position, T=time_bucket,
        # SEP2=sep_v_position, V=v_position.
        F_pos = torch.zeros((B, num_F), dtype=torch.long, device=device)
        sep1_pos = torch.full((B, 1), self.sep_t_position, dtype=torch.long, device=device)
        sep2_pos = torch.full((B, 1), self.sep_v_position, dtype=torch.long, device=device)
        V_pos = torch.full((B, num_V), self.v_position, dtype=torch.long, device=device)
        positions = torch.cat(
            [F_pos, sep1_pos, T_positions, sep2_pos, V_pos], dim=1
        )  # (B, N)

        # Section indices (helpful for the V-pool step)
        v_start = num_F + 1 + num_T + 1
        v_end = v_start + num_V
        return X, padding_mask, positions, num_F, v_start, v_end

    def _gather_rope(
        self, positions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gathers RoPE cos/sin at the per-sample positions.

        Args:
            positions: (B, N) long.
        Returns:
            cos, sin: (B, N, head_dim)
        """
        B, N = positions.shape
        # cos_cached / sin_cached: (1, rope_max, head_dim)
        cos_full = self.rotary_emb.cos_cached.to(positions.device)  # (1, rope_max, HD)
        sin_full = self.rotary_emb.sin_cached.to(positions.device)
        HD = cos_full.shape[-1]
        # Expand to (B, rope_max, HD) → gather along dim=1
        cos_exp = cos_full.expand(B, -1, -1)
        sin_exp = sin_full.expand(B, -1, -1)
        idx = positions.unsqueeze(-1).expand(-1, -1, HD)            # (B, N, HD)
        cos = torch.gather(cos_exp, 1, idx)                         # (B, N, HD)
        sin = torch.gather(sin_exp, 1, idx)
        return cos, sin

    # ─────────────────────────────────────────────────────────────────────────
    # Forward
    # ─────────────────────────────────────────────────────────────────────────
    def _run(
        self, inputs: ModelInput, apply_mask: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Shared body for forward/predict.

        Returns (logits, pooled_output, extras).
        """
        # 1-3. Build F, T, V (and capture MLM-relevant masks + item_orig_info for F/V MLM)
        F_tokens, ns_unk_masks, item_int_masked, item_orig_info = self._build_F_tokens(
            inputs, apply_mask=apply_mask)
        (T_tokens, T_padding, T_positions, T_segments,
         T_leaf_orig, T_leaf_mask, unk_masks_per_domain) = self._build_T_tokens(inputs)
        # V 用 F_tokens 按类别 fuse（per_field=True 时），否则走老路径
        V_tokens = self._build_V_tokens(inputs, item_int_masked, F_tokens=F_tokens)

        # 4-7. Assemble unified stream + positions
        X, padding_mask, positions, num_F, v_start, v_end = self._assemble_stream(
            F_tokens, T_tokens, T_padding, T_positions, V_tokens,
        )

        # 记录 F 段中 item_int 的起始位置（F = [user_int, user_dense, item_int]）
        # 用于 F-MLM 时从 X 切片
        if self.per_field and self.user_per_field is not None:
            num_user_int_tok = len(self.user_per_field.feature_specs)
        else:
            num_user_int_tok = self._inner.user_ns_tokenizer.num_ns_tokens \
                if hasattr(self._inner.user_ns_tokenizer, 'num_ns_tokens') \
                else F_tokens.shape[1]  # fallback
        # user_dense token 数 = F.size(1) - num_user_int - num_item_int
        if self.per_field and self.item_per_field is not None:
            num_item_int_tok = len(self.item_per_field.feature_specs)
        else:
            num_item_int_tok = self._inner.item_ns_tokenizer.num_ns_tokens \
                if hasattr(self._inner.item_ns_tokenizer, 'num_ns_tokens') \
                else 0
        item_start_in_F = F_tokens.shape[1] - num_item_int_tok   # item_int 在 F 中的起始 index

        # 8. RoPE per-sample cos/sin
        rope_cos, rope_sin = self._gather_rope(positions)

        # 9. Stack of TokenFormerBlocks (BFTS schedule)
        for block in self.blocks:
            X = block(
                X,
                padding_mask=padding_mask,
                num_F=num_F,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
            )

        # 10. Pool over V tokens (mean over valid V positions; here V is always valid)
        V_slice = X[:, v_start:v_end, :]               # (B, num_V, D)
        pooled = V_slice.mean(dim=1)                   # (B, D)
        pooled = self.output_norm(pooled)

        # 10b. V 表达力增强：双层 ResSwiGLU 残差 + post-LN
        pooled = pooled + self.cls_pre_ffn1(self.cls_pre_norm1(pooled))
        pooled = pooled + self.cls_pre_ffn2(self.cls_pre_norm2(pooled))
        pooled = self.cls_post_ln(pooled)   # BERT MLM head 风格的 post-transform LN

        # 11. Classifier
        logits = self.clsfier(pooled)                  # (B, action_num)

        # ───────────── 12. Aux losses (F-MLM + V-MLM) ─────────────
        # 仅训练时计算（apply_mask=True 才有 mask 信息）
        aux_losses: Dict[str, torch.Tensor] = {}
        if apply_mask and self.f_mlm_heads and item_orig_info:
            # F-MLM: 从 F 段对应 item_int 位置 X^L 预测 original int_id
            # V-MLM: 从 V token X^L 预测 original int_id
            # X 此时是经过所有 block 后的 (B, N, D)
            v_output = X[:, v_start:v_end, :].mean(dim=1)  # (B, D) - V 池化（block 输出）
            f_mlm_losses: List[torch.Tensor] = []
            v_mlm_losses: List[torch.Tensor] = []
            for col_name, info in item_orig_info.items():
                fid = int(col_name.replace('item_int_feats_', ''))
                fid_key = str(fid)
                if fid_key not in self.f_mlm_heads:
                    continue
                fid_idx = info['fid_idx']        # item_int fid 的 index in item_ns_tokenizer
                vs = info['vs']
                length = info['length']
                orig = info['orig']              # (B,) or (B, length) long
                sample_mask = ns_unk_masks[col_name]  # (B,) bool
                if not sample_mask.any():
                    continue
                # 目标 token: F 段 item_int 部分的第 fid_idx 个 token
                if self.per_field:
                    # per_field=True: F item_int 段 = per-fid tokens, fid_idx 直接对应
                    f_pos = item_start_in_F + fid_idx
                    f_tok = X[:, f_pos, :]      # (B, D)
                else:
                    # per_field=False: F item_int 段是 RankMixer NS tokens，fid 跟 NS index 不一一对应
                    # 简化：取 F item_int 段的均值
                    f_tok = X[:, item_start_in_F:item_start_in_F + num_item_int_tok, :].mean(dim=1)
                # F-MLM / V-MLM 各自 per-fid ResSwiGLU 预处理 + post-LN（BERT MLM head 风格）
                f_tok = f_tok + self.f_mlm_pre_ffns[fid_key](self.f_mlm_pre_norms[fid_key](f_tok))
                f_tok = self.f_mlm_post_lns[fid_key](f_tok)
                v_tok = v_output + self.v_mlm_pre_ffns[fid_key](self.v_mlm_pre_norms[fid_key](v_output))
                v_tok = self.v_mlm_post_lns[fid_key](v_tok)
                # 取 masked 样本
                f_tok_m = f_tok[sample_mask]    # (M, D)
                v_tok_m = v_tok[sample_mask]    # (M, D)
                # 目标：原值。length=1 直接，length>1 取首位（CE 处理 multi-value 复杂，简化）
                if length == 1:
                    target = orig[sample_mask]                       # (M,)
                else:
                    target = orig[sample_mask, 0]                    # (M,)
                # 截断超出 vocab 的（理论上 dataset OOB clip 到 vs，不会越界，但保险）
                target = target.clamp(0, vs)
                # 头
                f_logits = self.f_mlm_heads[fid_key](f_tok_m)        # (M, vs+1)
                v_logits = self.v_mlm_heads[fid_key](v_tok_m)
                f_mlm_losses.append(F.cross_entropy(f_logits, target))
                v_mlm_losses.append(F.cross_entropy(v_logits, target))
            if f_mlm_losses:
                aux_losses['f_mlm'] = torch.stack(f_mlm_losses).mean()
            if v_mlm_losses:
                aux_losses['v_mlm'] = torch.stack(v_mlm_losses).mean()

        # T-NSP per-domain: 每个 valid T[i] (i+1 valid) 预测 T[i+1] 的 leaf SemanticID codes
        # 按 next token 的 domain 分别走对应 ResSwiGLU + 3 × Linear head
        # 跟 paper NTP 一致，padding-aware：跳过 (i, i+1) 任一 padded
        if (apply_mask and self.t_nsp_code_heads is not None
                and T_padding is not None and T_padding[:, :-1].any()):
            from model import SemanticIDEmbedding as _SemIDEmb
            num_T = T_tokens.shape[1]
            t_start_nsp = num_F + 1
            X_T_nsp = X[:, t_start_nsp:t_start_nsp + num_T, :]      # (B, num_T, D)

            # (i, i+1) 配对的有效性：两端都 valid
            valid_pair = T_padding[:, :-1] & T_padding[:, 1:]        # (B, num_T-1)
            if valid_pair.any():
                src = X_T_nsp[:, :-1, :]                              # (B, num_T-1, D)
                tgt_leaf = T_leaf_orig[:, 1:]                          # (B, num_T-1) next leaf id
                tgt_seg = T_segments[:, 1:]                            # (B, num_T-1) next domain

                src_flat = src[valid_pair]                             # (M, D)
                tgt_leaf_flat = tgt_leaf[valid_pair]                   # (M,)
                tgt_seg_flat = tgt_seg[valid_pair]                     # (M,) TARGET domain（只作 target lookup）

                # 按 target domain 查 codes（target lookup 用 tgt_seg —— 是 target 计算不算 leak，
                # 网络结构不依赖 tgt_seg）
                codes_target = torch.zeros((src_flat.shape[0], 3),
                                           dtype=torch.long, device=src_flat.device)
                code_valid = torch.zeros(src_flat.shape[0], dtype=torch.bool, device=src_flat.device)
                for seg_idx, domain in enumerate(self.seq_domains):
                    sem_emb = None
                    for m in self._inner._seq_embs[domain]:
                        if isinstance(m, _SemIDEmb):
                            sem_emb = m
                            break
                    if sem_emb is None:
                        continue
                    sel = (tgt_seg_flat == seg_idx)
                    if sel.any():
                        codes_target[sel] = sem_emb.lookup_codes(tgt_leaf_flat[sel]).long()
                        code_valid = code_valid | sel

                if code_valid.any():
                    # Shared transform：1 个 ResSwiGLU + post-LN（BERT MLM head style）
                    src_v = src_flat[code_valid]                      # (M', D)
                    src_v = src_v + self.t_nsp_pre_ffn(self.t_nsp_pre_norm(src_v))
                    src_v = self.t_nsp_post_ln(src_v)                  # post-transform LN

                    # 3 个 code head: 预测 leaf SemanticID codes
                    code_ces = []
                    for k, head in enumerate(self.t_nsp_code_heads):
                        logits_k = head(src_v)                         # (M', 256)
                        code_ces.append(F.cross_entropy(
                            logits_k, codes_target[code_valid, k].clamp(0, 255)))

                    # 1 个 domain head: 预测 next token 的 domain
                    dom_logits = self.t_nsp_dom_head(src_v)            # (M', num_sequences)
                    dom_ce = F.cross_entropy(
                        dom_logits, tgt_seg_flat[code_valid].clamp(0, self.num_sequences - 1))

                    # 合并 3 code + 1 domain → 单一 t_nsp loss
                    aux_losses['t_nsp'] = (torch.stack(code_ces).sum() + dom_ce) / 4.0

        extras: Dict[str, Any] = {
            '_output': pooled,
            '_unk_masks_per_domain': unk_masks_per_domain,
            '_ns_unk_masks': ns_unk_masks,
            '_aux_losses': aux_losses,
            # MLM-specific keys: not produced by TokenFormer; consumers should
            # treat these as None / disable the MLM aux head when running this model.
            '_curr_seqs': None,
            '_curr_masks': None,
            '_raw_parts': None,
        }
        return logits, pooled, extras

    def forward(self, inputs: ModelInput):
        """Training: returns (logits, extras). Eval: returns logits only."""
        logits, _pooled, extras = self._run(inputs, apply_mask=self.training)
        if self.training:
            return logits, extras
        return logits

    def predict(self, inputs: ModelInput) -> Tuple[torch.Tensor, torch.Tensor]:
        """Inference: returns (logits, pooled_embedding)."""
        logits, pooled, _ = self._run(inputs, apply_mask=False)
        return logits, pooled
