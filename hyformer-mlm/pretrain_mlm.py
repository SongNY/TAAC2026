"""MLM pre-training using the full PCVRHyFormer model.

Self-supervised pre-training on behavior sequences:
  1. Mask 15% sequence positions → predict masked token fids
  2. Predict user/item features from model output
  3. Save full model weights → load as initialization for CVR training

Cached to USER_CACHE_PATH for reuse across training runs.
"""

import os
import json
import gc
import logging
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)

# MLM hyperparameters
MLM_MASK_PROB = 0.15
MLM_EPOCHS = 3
MLM_BATCH_SIZE = 256
MLM_LR = 1e-4
MLM_MAX_SEQ_LEN = 512
MLM_NUM_WORKERS = 4


def _get_cache_dir() -> str:
    cache = os.environ.get('USER_CACHE_PATH', '/tmp/w2v_cache')
    mlm_dir = os.path.join(cache, 'mlm_pretrained')
    os.makedirs(mlm_dir, exist_ok=True)
    return mlm_dir


def _mlm_cache_path() -> str:
    return os.path.join(_get_cache_dir(), 'mlm_weights.pt')


def _mlm_cached() -> bool:
    return os.path.exists(_mlm_cache_path())


class MLMWrapper(nn.Module):
    """Wraps PCVRHyFormer with MLM prediction heads.

    During MLM pre-training:
      1. Mask random seq positions (replace embeddings with zeros)
      2. Run full PCVRHyFormer forward (without CVR classifier)
      3. Use output to predict:
         - Masked seq token fids (per domain, per fid)
         - User int features
         - Item int features
         - User dense features
    """

    def __init__(self, model, schema: dict, mask_prob: float = 0.15):
        super().__init__()
        self.model = model
        self.mask_prob = mask_prob
        self.d_model = model.d_model

        # MLM heads per domain per fid:
        # - semantic_id: SemanticIDEmbedding-wrapped leaf → predict 3 codes via 3 CE heads (reset-safe)
        # - ce: vocab <= 10K → full softmax CE (reset-safe, head 独立)
        # - hash_codes: 10K < vocab <= 10M → 3 个随机 hash → 3 × CE(256) (reset-safe, 与 embedding 表解耦)
        # - hash_ce: DoubleHash features → sampled softmax on hash bucket index (legacy; SemanticID 启用后基本走不到)
        from model import DoubleHashEmbedding, SemanticIDEmbedding
        CONTRASTIVE_THRESHOLD = 10000
        DOUBLEHASH_VOCAB_MIN = 10000000  # must match model.py
        # hash_codes 模式的固定 prime（Knuth multiplicative + Mersenne）
        self._hash_codes_primes = (2654435761, 40503, 4294967291)
        self._hash_codes_nbuckets = 256
        self._hash_codes_nlevels = 3
        self.mlm_heads = nn.ModuleDict()
        self._mlm_fid_mode = {}
        self._mlm_fid_vocab = {}
        self._mlm_hash_size = {}  # for hash_ce mode
        seq_cfg = schema['seq']
        for domain in model.seq_domains:
            cfg = seq_cfg[domain]
            ts_fid = cfg['ts_fid']
            sideinfo = [(fid, vs) for fid, vs in cfg['features'] if fid != ts_fid]
            heads = nn.ModuleList()
            modes = []
            vocabs = []
            emb_index_map = model._seq_emb_index.get(domain, [])
            for fi, (fid, vs) in enumerate(sideinfo):
                # 检查该 fid 在模型里是否被替换成了 SemanticIDEmbedding
                emb_real_idx = emb_index_map[fi] if fi < len(emb_index_map) else -1
                emb_table = (
                    model._seq_embs[domain][emb_real_idx]
                    if emb_real_idx != -1 else None
                )
                if isinstance(emb_table, SemanticIDEmbedding):
                    # 语义 ID 模式：每层 code 一个 CE head，共 num_levels 个
                    num_levels = emb_table.num_levels
                    num_clusters = emb_table.num_clusters
                    level_heads = nn.ModuleList([
                        nn.Linear(self.d_model, num_clusters)
                        for _ in range(num_levels)
                    ])
                    heads.append(level_heads)
                    modes.append("semantic_id")
                elif vs > DOUBLEHASH_VOCAB_MIN:
                    # DoubleHash feature: predict hash bucket via sampled softmax
                    hash_size = 500000  # must match model.py _doublehash_size
                    heads.append(nn.Linear(self.d_model, model.emb_dim))
                    modes.append("hash_ce")
                    self._mlm_hash_size[(domain, fid)] = hash_size
                elif vs > CONTRASTIVE_THRESHOLD:
                    # 10K-10M: 3 个 prime hash 映射到 3 个 256 桶 code → 3 × CE
                    # 跟 SemanticID 结构对偶（只是 code 是随机 hash 不是 RQ-Kmeans 学的），
                    # 不依赖 embedding 表，reset 完全不影响。
                    level_heads = nn.ModuleList([
                        nn.Linear(self.d_model, self._hash_codes_nbuckets)
                        for _ in range(self._hash_codes_nlevels)
                    ])
                    heads.append(level_heads)
                    modes.append("hash_codes")
                else:
                    heads.append(nn.Linear(self.d_model, vs + 1))
                    modes.append("ce")
                vocabs.append(vs)
            self.mlm_heads[domain] = heads
            self._mlm_fid_mode[domain] = modes
            self._mlm_fid_vocab[domain] = vocabs
            mode_counts = {m: modes.count(m) for m in set(modes)}
            logging.info(f"MLM heads [{domain}]: {mode_counts}")
        self._contrastive_temp = 0.07

        # MLM auxiliary projection: independent from CVR's output_proj
        # 三个并列的辅助任务 (user_int / item_int / user_dense) 各用独立 aux_proj,
        # 避免共享 dense 互相干扰（不同 head 的优化目标不一样）。
        # raw_parts = (q_flat, ns_flat, seq_pool_flat)
        num_sequences = len(model.seq_domains)
        q_dim = model.num_queries * num_sequences * self.d_model
        ns_dim = model.num_ns * self.d_model
        # 跟 model 的 seq_pool_per_domain 对齐（mean+max+last = 3）；
        # 若 model 未暴露则 fallback 到老的 2（mean+max）
        if hasattr(model, 'seq_pool_dim'):
            seq_pool_dim = int(model.seq_pool_dim)
        else:
            seq_pool_dim = num_sequences * self.d_model * 2
        aux_input_dim = q_dim + ns_dim + seq_pool_dim

        def _make_aux_proj():
            return nn.Sequential(
                nn.Linear(aux_input_dim, self.d_model),
                nn.LayerNorm(self.d_model),
                nn.SiLU(),
            )

        self.aux_proj_user_int = _make_aux_proj()
        self.aux_proj_item_int = _make_aux_proj()
        self.aux_proj_user_dense = _make_aux_proj()

        # Auxiliary heads: predict user/item features from aux_output
        # Skip high-cardinality features (vocab > 10K) to avoid huge Linear layers
        _AUX_VOCAB_MAX = 10000
        # Fids with UNK mask get 10x loss weight
        _unk_fids = set(model._ns_fid_mask_rates.keys()) if hasattr(model, '_ns_fid_mask_rates') else set()

        self._user_int_plan = []  # [(head_idx, dim, vs, loss_weight)]
        user_heads = []
        for fid, vs, dim in schema.get('user_int', []):
            if vs <= _AUX_VOCAB_MAX:
                w = 1.0 if f'user_int_feats_{fid}' not in _unk_fids else 10.0
                self._user_int_plan.append((len(user_heads), dim, vs, w))
                user_heads.append(nn.Linear(self.d_model, vs))
            else:
                self._user_int_plan.append((-1, dim, vs, 0.0))  # skip
        self.user_int_heads = nn.ModuleList(user_heads)

        self._item_int_plan = []
        item_heads = []
        for fid, vs, dim in schema.get('item_int', []):
            if vs <= _AUX_VOCAB_MAX:
                w = 1.0 if f'item_int_feats_{fid}' not in _unk_fids else 10.0
                self._item_int_plan.append((len(item_heads), dim, vs, w))
                item_heads.append(nn.Linear(self.d_model, vs))
            else:
                self._item_int_plan.append((-1, dim, vs, 0.0))
        self.item_int_heads = nn.ModuleList(item_heads)
        user_dense_dim = sum(dim for fid, dim in schema['user_dense'])
        self.user_dense_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, user_dense_dim),
        ) if user_dense_dim > 0 else None

        # A3: Cross-domain prediction — domain i predicts domain j's mean representation
        num_domains = len(model.seq_domains)
        if num_domains > 1:
            self.cross_domain_heads = nn.ModuleList([
                nn.Linear(self.d_model, self.d_model)
                for _ in range(num_domains)
            ])
        else:
            self.cross_domain_heads = None

        # cross_domain task 的 target 是另一域 encoder 输出聚合，间接依赖 embedding。
        # epoch reset 后前 N 步 embedding 是随机的 → target 无意义。
        # 用 step counter 跳过 reset 后前 cross_domain_warmup_steps 步的 cross_domain loss。
        self.cross_domain_warmup_steps = 500
        self._steps_since_reset = 0

        # Length bucket prediction removed — seq length is already known from padding mask

        # Store domain sideinfo for masking
        self._domain_sideinfo = {}
        for domain in model.seq_domains:
            cfg = seq_cfg[domain]
            ts_fid = cfg['ts_fid']
            self._domain_sideinfo[domain] = [
                (fid, vs) for fid, vs in cfg['features'] if fid != ts_fid
            ]

    def mask_seq_data(self, batch: dict) -> Tuple[dict, dict]:
        """Mask sequence data in-place and return (original_seq_data, mask_flags).

        Call this BEFORE model forward so the model sees masked input.
        Returns original data and mask flags for loss computation after forward.
        """
        device = next(self.model.parameters()).device
        seq_domains = batch['_seq_domains']
        original_seq_data = {}
        mask_flags_per_domain = {}

        for domain in seq_domains:
            data = batch[domain]       # (B, S, L)
            lens = batch[f'{domain}_len']  # (B,)
            B, S, L = data.shape

            original_seq_data[domain] = data.clone()

            # mask_prob 支持 float 或 dict（per-domain，trainer 传入）
            if isinstance(self.mask_prob, dict):
                p = float(self.mask_prob.get(domain, 0.05))
            else:
                p = float(self.mask_prob)

            # Create mask: random positions (non-padded)
            positions = torch.arange(L, device=device).unsqueeze(0)
            pad_mask = positions >= lens.unsqueeze(1)  # (B, L)
            rand_mask = torch.rand(B, L, device=device) < p
            mlm_mask = rand_mask & ~pad_mask  # (B, L) — True = masked

            mask_flags_per_domain[domain] = mlm_mask

            # Zero out masked positions across all fids (in-place on batch)
            mlm_mask_expanded = mlm_mask.unsqueeze(1).expand_as(data)
            batch[domain] = data.clone()
            batch[domain][mlm_mask_expanded] = 0

        return original_seq_data, mask_flags_per_domain

    def compute_loss(self, batch: dict, curr_seqs: list, curr_masks: list,
                     output: 'torch.Tensor',
                     original_seq_data: dict, mask_flags_per_domain: dict,
                     unk_masks_per_domain: Optional[dict] = None,
                     raw_parts: Optional[tuple] = None,
                     ns_unk_masks: Optional[dict] = None) -> torch.Tensor:
        """Compute MLM auxiliary loss from pre-computed model intermediate states.

        No extra forward pass — uses curr_seqs/raw_parts from the main model forward.
        Auxiliary tasks use independent aux_proj, not CVR's output_proj.
        """
        from model import DoubleHashEmbedding

        device = output.device
        total_loss = torch.zeros((), device=device, dtype=torch.float32)
        loss_count = 0

        # Build MLM's own aux outputs from raw_parts (各 head 独立 aux_proj)
        if raw_parts is not None:
            q_flat, ns_flat, seq_pool_flat = raw_parts
            raw_cat = torch.cat([q_flat, ns_flat, seq_pool_flat], dim=-1)
            aux_user_int_out = self.aux_proj_user_int(raw_cat)
            aux_item_int_out = self.aux_proj_item_int(raw_cat)
            aux_user_dense_out = self.aux_proj_user_dense(raw_cat)
        else:
            aux_user_int_out = output
            aux_item_int_out = output
            aux_user_dense_out = output  # fallback

        # Collect per-domain mean representations for cross-domain prediction
        domain_mean_reprs = []
        for di, domain in enumerate(self.model.seq_domains):
            seq_out = curr_seqs[di]
            mask = curr_masks[di]
            valid = (~mask).unsqueeze(-1).float()
            mean_repr = (seq_out * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)
            domain_mean_reprs.append(mean_repr)

        # --- MLM loss: predict masked seq tokens + ID-masked tokens ---
        for di, domain in enumerate(self.model.seq_domains):
            if domain not in mask_flags_per_domain:
                continue
            mlm_mask = mask_flags_per_domain[domain]  # (B, L) from MLM

            seq_output = curr_seqs[di]  # (B, L', D)
            # Safety: skip if seq was compressed
            if seq_output.shape[1] != mlm_mask.shape[1]:
                continue

            orig_data = original_seq_data[domain]
            sideinfo = self._domain_sideinfo[domain]
            heads = self.mlm_heads[domain]
            modes = self._mlm_fid_mode[domain]
            vocabs = self._mlm_fid_vocab[domain]

            # Get per-fid unk masks for this domain
            domain_unk_masks = (unk_masks_per_domain or {}).get(domain, {})

            for fi, (fid, vs) in enumerate(sideinfo):
                # Combine MLM mask + ID-mask for this fid
                # MLM mask: predict all fids at masked positions
                # ID mask: predict this specific fid at ID-masked positions
                combined_mask = mlm_mask.clone()
                if fi in domain_unk_masks:
                    combined_mask = combined_mask | domain_unk_masks[fi]

                if not combined_mask.any():
                    continue

                masked_output = seq_output[combined_mask]
                target = orig_data[:, fi, :][combined_mask]
                valid = target > 0
                if not valid.any():
                    continue

                if modes[fi] == "ce":
                    ce_valid = valid & (target <= vocabs[fi])
                    if ce_valid.any():
                        pred = heads[fi](masked_output[ce_valid])
                        loss = F.cross_entropy(pred, target[ce_valid])
                        total_loss = total_loss + loss
                        loss_count += 1

                elif modes[fi] == "semantic_id":
                    # 拿到 SemanticIDEmbedding 反查 target_id → (c1, c2, c3) → 3 个 CE
                    from model import SemanticIDEmbedding
                    emb_index = self.model._seq_emb_index.get(domain, [])
                    if fi >= len(emb_index) or emb_index[fi] == -1:
                        continue
                    emb_table = self.model._seq_embs[domain][emb_index[fi]]
                    if not isinstance(emb_table, SemanticIDEmbedding):
                        continue
                    target_ids = target[valid].long().contiguous()
                    # 复制 SemanticIDEmbedding.forward 的查表逻辑
                    pos = torch.searchsorted(emb_table.leaves, target_ids)
                    pos_clamped = pos.clamp(max=emb_table.N - 1) if emb_table.N > 0 \
                                  else torch.zeros_like(pos)
                    is_known = (pos < emb_table.N) & (emb_table.leaves[pos_clamped] == target_ids) \
                               if emb_table.N > 0 \
                               else torch.zeros_like(target_ids, dtype=torch.bool)
                    if not is_known.any():
                        continue
                    compact_idx = (pos + 1)[is_known]
                    target_codes = emb_table.codes[compact_idx]   # (M, num_levels)
                    masked_output_known = masked_output[valid][is_known]
                    level_heads = heads[fi]
                    level_losses = []
                    for level in range(emb_table.num_levels):
                        pred = level_heads[level](masked_output_known)   # (M, num_clusters)
                        loss_l = F.cross_entropy(pred, target_codes[:, level])
                        level_losses.append(loss_l)
                    loss = sum(level_losses) / len(level_losses)
                    total_loss = total_loss + loss
                    loss_count += 1

                elif modes[fi] == "hash_ce":
                    emb_index = self.model._seq_emb_index.get(domain, [])
                    if fi < len(emb_index) and emb_index[fi] != -1:
                        emb_table = self.model._seq_embs[domain][emb_index[fi]]
                        if isinstance(emb_table, DoubleHashEmbedding):
                            query = heads[fi](masked_output[valid])
                            query = F.normalize(query, dim=-1)
                            target_ids = target[valid]
                            pos_emb = emb_table(target_ids)
                            pos_emb = F.normalize(pos_emb, dim=-1)
                            n_neg = min(1024, emb_table.hash_prime1)
                            neg_idx = torch.randint(1, emb_table.hash_prime1,
                                                    (n_neg,), device=query.device)
                            neg_emb = emb_table.emb1(neg_idx)
                            neg_emb = F.normalize(neg_emb, dim=-1)
                            pos_score = (query * pos_emb).sum(dim=-1, keepdim=True)
                            neg_scores = torch.mm(query, neg_emb.t())
                            logits = torch.cat([pos_score, neg_scores], dim=-1) / self._contrastive_temp
                            labels = torch.zeros(logits.shape[0], dtype=torch.long, device=query.device)
                            loss = F.cross_entropy(logits, labels)
                            total_loss = total_loss + loss
                            loss_count += 1

                elif modes[fi] == "hash_codes":
                    # 10K-10M: 3 个固定 prime hash → 3 个 256 桶 code → 3 × CE
                    # 不依赖 embedding 表，reset 完全不影响 target。
                    target_ids = target[valid].long()
                    if target_ids.numel() == 0:
                        continue
                    masked_output_valid = masked_output[valid]
                    level_heads = heads[fi]
                    n_buckets = self._hash_codes_nbuckets
                    primes = self._hash_codes_primes
                    level_losses = []
                    for k in range(self._hash_codes_nlevels):
                        # hash: (id * prime_k) mod n_buckets; +k 偏移确保不同层 code 解耦
                        target_codes_k = (target_ids * primes[k] + 17 * (k + 1)) % n_buckets
                        pred = level_heads[k](masked_output_valid)
                        loss_l = F.cross_entropy(pred, target_codes_k)
                        level_losses.append(loss_l)
                    loss = sum(level_losses) / len(level_losses)
                    total_loss = total_loss + loss
                    loss_count += 1

        # --- Auxiliary: predict user int features ---
        # UNK-masked samples get 10x weight, normal samples get 1x
        _ns_unk = ns_unk_masks or {}
        user_int = batch.get('user_int_feats')
        if user_int is not None and self.user_int_heads:
            offset = 0
            for (head_idx, dim, vs, max_w), (fid, _, _) in zip(self._user_int_plan, self.model._schema_user_int):
                if offset >= user_int.shape[1]:
                    break
                if head_idx >= 0:
                    head = self.user_int_heads[head_idx]
                    t = user_int[:, offset].long()
                    valid = (t > 0) & (t < vs)
                    if valid.any():
                        pred = head(aux_user_int_out[valid])
                        col_name = f'user_int_feats_{fid}'
                        if col_name in _ns_unk and max_w > 1:
                            # Per-sample weighting: UNK samples 10x, normal 1x
                            sample_w = torch.ones(valid.sum(), device=pred.device)
                            unk_in_valid = _ns_unk[col_name][valid]
                            sample_w[unk_in_valid] = max_w
                            loss = F.cross_entropy(pred, t[valid], reduction='none')
                            loss = (loss * sample_w).mean()
                        else:
                            loss = F.cross_entropy(pred, t[valid])
                        total_loss = total_loss + 0.1 * loss
                        loss_count += 1
                offset += dim

        # --- Auxiliary: predict item int features ---
        item_int = batch.get('item_int_feats')
        if item_int is not None and self.item_int_heads:
            offset = 0
            for (head_idx, dim, vs, max_w), (fid, _, _) in zip(self._item_int_plan, self.model._schema_item_int):
                if offset >= item_int.shape[1]:
                    break
                if head_idx >= 0:
                    head = self.item_int_heads[head_idx]
                    t = item_int[:, offset].long()
                    valid = (t > 0) & (t < vs)
                    if valid.any():
                        pred = head(aux_item_int_out[valid])
                        col_name = f'item_int_feats_{fid}'
                        if col_name in _ns_unk and max_w > 1:
                            sample_w = torch.ones(valid.sum(), device=pred.device)
                            unk_in_valid = _ns_unk[col_name][valid]
                            sample_w[unk_in_valid] = max_w
                            loss = F.cross_entropy(pred, t[valid], reduction='none')
                            loss = (loss * sample_w).mean()
                        else:
                            loss = F.cross_entropy(pred, t[valid])
                        total_loss = total_loss + 0.1 * loss
                        loss_count += 1
                offset += dim

        # --- Auxiliary: predict user dense features ---
        if self.user_dense_head is not None:
            targets = batch.get('user_dense_feats')
            if targets is not None:
                pred = self.user_dense_head(aux_user_dense_out)
                loss = 1.0 - F.cosine_similarity(pred, targets, dim=-1).mean()
                total_loss = total_loss + 0.1 * loss
                loss_count += 1

        # --- Cross-domain prediction ---
        # reset 后 embedding 是随机的，encoder 输出 mean_repr 跟着乱，target 没意义。
        # 跳过 reset 后前 cross_domain_warmup_steps 步的 cross_domain loss。
        cross_domain_active = (
            self.cross_domain_heads is not None
            and len(domain_mean_reprs) > 1
            and self._steps_since_reset >= self.cross_domain_warmup_steps
        )
        if cross_domain_active:
            for i in range(len(domain_mean_reprs)):
                others = [domain_mean_reprs[j].detach()
                          for j in range(len(domain_mean_reprs)) if j != i]
                target_repr = torch.stack(others, dim=0).mean(dim=0)
                pred_repr = self.cross_domain_heads[i](domain_mean_reprs[i])
                loss = 1.0 - F.cosine_similarity(pred_repr, target_repr, dim=-1).mean()
                total_loss = total_loss + 0.1 * loss
                loss_count += 1

        # 每次 compute_loss 都增加 step counter（一次 batch = 一步）
        self._steps_since_reset += 1

        if loss_count > 0:
            total_loss = total_loss / loss_count

        return total_loss

    def reset_step_counter(self):
        """trainer 在 epoch 末 reinit sparse params 时调用，让 cross_domain warmup 重新开始。"""
        self._steps_since_reset = 0

    def forward(self, batch: dict) -> torch.Tensor:
        """Full forward for standalone MLM pre-training (not used in joint training)."""
        from model import ModelInput, DoubleHashEmbedding

        device = next(self.model.parameters()).device

        # Build model input (same as normal training)
        seq_domains = batch['_seq_domains']
        seq_data = {}
        seq_lens = {}
        seq_time_buckets = {}

        # Track original seq data for MLM targets
        original_seq_data = {}
        mask_flags_per_domain = {}

        for domain in seq_domains:
            data = batch[domain]       # (B, S, L)
            lens = batch[f'{domain}_len']  # (B,)
            B, S, L = data.shape

            original_seq_data[domain] = data.clone()

            # mask_prob 支持 float 或 dict（per-domain，trainer 传入）
            if isinstance(self.mask_prob, dict):
                p = float(self.mask_prob.get(domain, 0.05))
            else:
                p = float(self.mask_prob)

            # Create mask: random positions (non-padded)
            positions = torch.arange(L, device=device).unsqueeze(0)
            pad_mask = positions >= lens.unsqueeze(1)  # (B, L)
            rand_mask = torch.rand(B, L, device=device) < p
            mlm_mask = rand_mask & ~pad_mask  # (B, L) — True = masked

            mask_flags_per_domain[domain] = mlm_mask

            # Zero out masked positions across all fids
            masked_data = data.clone()
            mlm_mask_expanded = mlm_mask.unsqueeze(1).expand_as(masked_data)
            masked_data[mlm_mask_expanded] = 0

            seq_data[domain] = masked_data
            seq_lens[domain] = lens

            tb_key = f'{domain}_time_bucket'
            if tb_key in batch:
                seq_time_buckets[domain] = batch[tb_key]
            else:
                seq_time_buckets[domain] = torch.zeros(B, L, dtype=torch.long, device=device)

        model_input = ModelInput(
            user_int_feats=batch['user_int_feats'],
            item_int_feats=batch['item_int_feats'],
            user_dense_feats=batch['user_dense_feats'],
            item_dense_feats=batch['item_dense_feats'],
            seq_data=seq_data,
            seq_lens=seq_lens,
            seq_time_buckets=seq_time_buckets,
        )

        # Forward pass: get output (B, d_model) and per-block Q tokens
        # We need sequence-level outputs for MLM, so we hook into the blocks
        # Run the model's internal steps manually

        # 1. NS tokens
        ns_tokens, item_ns_tokens = self.model._build_ns_tokens(model_input)

        # 2. Embed sequences (with masked data)
        seq_tokens_list = []
        seq_masks_list = []
        for domain in self.model.seq_domains:
            tokens = self.model._embed_seq_domain(
                model_input.seq_data[domain],
                self.model._seq_embs[domain], self.model._seq_proj[domain],
                self.model._seq_is_id[domain], self.model._seq_emb_index[domain],
                model_input.seq_time_buckets[domain])
            seq_tokens_list.append(tokens)
            mask = self.model._make_padding_mask(
                model_input.seq_lens[domain],
                model_input.seq_data[domain].shape[2])
            seq_masks_list.append(mask)

        # 3. Generate Q tokens
        q_tokens_list = self.model.query_generator(
            ns_tokens, seq_tokens_list, seq_masks_list,
            item_ns_tokens=item_ns_tokens)

        # 4. Run blocks (single pass, keep curr_seqs for MLM prediction)
        curr_qs = [self.model.emb_dropout(q) for q in q_tokens_list]
        curr_ns = self.model.emb_dropout(ns_tokens)
        curr_seqs = [self.model.emb_dropout(s) for s in seq_tokens_list]
        curr_masks = seq_masks_list
        for block in self.model.blocks:
            rope_cos_list = None
            rope_sin_list = None
            if self.model.rotary_emb is not None:
                rope_cos_list = []
                rope_sin_list = []
                for seq_i in curr_seqs:
                    cos, sin = self.model.rotary_emb(seq_i.shape[1], seq_i.device)
                    rope_cos_list.append(cos)
                    rope_sin_list.append(sin)
            curr_qs, curr_ns, curr_seqs, curr_masks = block(
                q_tokens_list=curr_qs, ns_tokens=curr_ns,
                seq_tokens_list=curr_seqs, seq_padding_masks=curr_masks,
                rope_cos_list=rope_cos_list, rope_sin_list=rope_sin_list,
            )

        # Output projection: Q + NS + seq pooling (no item-seq attn in MLM)
        B = curr_qs[0].shape[0]
        q_flat = torch.cat(curr_qs, dim=1).view(B, -1)
        ns_flat = curr_ns.view(B, -1)
        seq_pools = []
        for seq, mask in zip(curr_seqs, curr_masks):
            valid_m = (~mask).unsqueeze(-1).float()
            seq_mean = (seq * valid_m).sum(dim=1) / valid_m.sum(dim=1).clamp(min=1)
            seq_for_max = seq + mask.unsqueeze(-1).float() * (-1e9)
            seq_max = seq_for_max.max(dim=1)[0]
            seq_pools.extend([seq_mean, seq_max])
        seq_pool_flat = torch.cat(seq_pools, dim=-1)
        # Pad item_seq_dim with zeros if model expects it
        parts = [q_flat, ns_flat, seq_pool_flat]
        if self.model.use_target_attention:
            parts.append(torch.zeros(B, self.model.d_model, device=device))
        output = self.model.output_proj(torch.cat(parts, dim=-1))

        # ═══════ Compute losses ═══════
        total_loss = torch.zeros((), device=device, dtype=torch.float32)
        loss_count = 0

        # Collect per-domain mean representations for cross-domain prediction
        domain_mean_reprs = []
        for di, domain in enumerate(self.model.seq_domains):
            seq_out = curr_seqs[di]  # (B, L, D)
            mask = curr_masks[di]    # (B, L)
            valid = (~mask).unsqueeze(-1).float()
            mean_repr = (seq_out * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)
            domain_mean_reprs.append(mean_repr)

        # --- MLM loss: predict masked seq tokens from sequence encoder output ---
        # Use model.seq_domains ordering (same as curr_seqs indexing)
        for di, domain in enumerate(self.model.seq_domains):
            if domain not in mask_flags_per_domain:
                continue

            mlm_mask = mask_flags_per_domain[domain]  # (B, L)
            if not mlm_mask.any():
                continue

            # Use the post-block sequence representations
            seq_output = curr_seqs[di]  # (B, L, d_model)
            masked_output = seq_output[mlm_mask]  # (num_masked, d_model)

            orig_data = original_seq_data[domain]  # (B, S, L)
            sideinfo = self._domain_sideinfo[domain]
            heads = self.mlm_heads[domain]

            modes = self._mlm_fid_mode[domain]
            vocabs = self._mlm_fid_vocab[domain]
            for fi, (fid, vs) in enumerate(sideinfo):
                target = orig_data[:, fi, :][mlm_mask]  # (num_masked,)
                valid = target > 0
                if not valid.any():
                    continue

                if modes[fi] == "ce":
                    ce_valid = valid & (target <= vocabs[fi])
                    if ce_valid.any():
                        pred = heads[fi](masked_output[ce_valid])
                        loss = F.cross_entropy(pred, target[ce_valid])
                        total_loss = total_loss + loss
                        loss_count += 1

                elif modes[fi] == "semantic_id":
                    # 拿到 SemanticIDEmbedding 反查 target_id → (c1, c2, c3) → 3 个 CE
                    from model import SemanticIDEmbedding
                    emb_index = self.model._seq_emb_index.get(domain, [])
                    if fi >= len(emb_index) or emb_index[fi] == -1:
                        continue
                    emb_table = self.model._seq_embs[domain][emb_index[fi]]
                    if not isinstance(emb_table, SemanticIDEmbedding):
                        continue
                    target_ids = target[valid].long().contiguous()
                    # 复制 SemanticIDEmbedding.forward 的查表逻辑
                    pos = torch.searchsorted(emb_table.leaves, target_ids)
                    pos_clamped = pos.clamp(max=emb_table.N - 1) if emb_table.N > 0 \
                                  else torch.zeros_like(pos)
                    is_known = (pos < emb_table.N) & (emb_table.leaves[pos_clamped] == target_ids) \
                               if emb_table.N > 0 \
                               else torch.zeros_like(target_ids, dtype=torch.bool)
                    if not is_known.any():
                        continue
                    compact_idx = (pos + 1)[is_known]
                    target_codes = emb_table.codes[compact_idx]   # (M, num_levels)
                    masked_output_known = masked_output[valid][is_known]
                    level_heads = heads[fi]
                    level_losses = []
                    for level in range(emb_table.num_levels):
                        pred = level_heads[level](masked_output_known)   # (M, num_clusters)
                        loss_l = F.cross_entropy(pred, target_codes[:, level])
                        level_losses.append(loss_l)
                    loss = sum(level_losses) / len(level_losses)
                    total_loss = total_loss + loss
                    loss_count += 1

                elif modes[fi] == "hash_ce":
                    # DoubleHash: sampled softmax on hash bucket
                    emb_index = self.model._seq_emb_index.get(domain, [])
                    if fi < len(emb_index) and emb_index[fi] != -1:
                        emb_table = self.model._seq_embs[domain][emb_index[fi]]
                        if isinstance(emb_table, DoubleHashEmbedding):
                            query = heads[fi](masked_output[valid])  # (N, emb_dim)
                            query = F.normalize(query, dim=-1)
                            # Target: hash bucket embeddings
                            target_ids = target[valid]
                            pos_emb = emb_table(target_ids)
                            pos_emb = F.normalize(pos_emb, dim=-1)
                            # Sample negative hash buckets
                            n_neg = min(1024, emb_table.hash_prime1)
                            neg_idx = torch.randint(1, emb_table.hash_prime1,
                                                    (n_neg,), device=query.device)
                            neg_emb = emb_table.emb1(neg_idx)
                            neg_emb = F.normalize(neg_emb, dim=-1)
                            # Sampled softmax: query vs [pos, neg]
                            pos_score = (query * pos_emb).sum(dim=-1, keepdim=True)
                            neg_scores = torch.mm(query, neg_emb.t())
                            logits = torch.cat([pos_score, neg_scores], dim=-1) / self._contrastive_temp
                            labels = torch.zeros(logits.shape[0], dtype=torch.long, device=query.device)
                            loss = F.cross_entropy(logits, labels)
                            total_loss = total_loss + loss
                            loss_count += 1

                elif modes[fi] == "hash_codes":
                    # 10K-10M: 3 个固定 prime hash → 3 个 256 桶 code → 3 × CE
                    # 不依赖 embedding 表，reset 完全不影响 target。
                    target_ids = target[valid].long()
                    if target_ids.numel() == 0:
                        continue
                    masked_output_valid = masked_output[valid]
                    level_heads = heads[fi]
                    n_buckets = self._hash_codes_nbuckets
                    primes = self._hash_codes_primes
                    level_losses = []
                    for k in range(self._hash_codes_nlevels):
                        # hash: (id * prime_k) mod n_buckets; +k 偏移确保不同层 code 解耦
                        target_codes_k = (target_ids * primes[k] + 17 * (k + 1)) % n_buckets
                        pred = level_heads[k](masked_output_valid)
                        loss_l = F.cross_entropy(pred, target_codes_k)
                        level_losses.append(loss_l)
                    loss = sum(level_losses) / len(level_losses)
                    total_loss = total_loss + loss
                    loss_count += 1

        # --- Auxiliary: predict user int features from output ---
        if 'user_int_feats' in batch and self.user_int_heads:
            user_int = batch['user_int_feats']
            offset = 0
            for head_idx, dim, vs in self._user_int_plan:
                if offset >= user_int.shape[1]:
                    break
                if head_idx >= 0:
                    head = self.user_int_heads[head_idx]
                    t = user_int[:, offset].long()
                    valid = (t > 0) & (t < vs)
                    if valid.any():
                        pred = head(output[valid])
                        loss = F.cross_entropy(pred, t[valid])
                        total_loss = total_loss + 0.1 * loss
                        loss_count += 1
                offset += dim

        # --- Auxiliary: predict item int features from output ---
        if 'item_int_feats' in batch and self.item_int_heads:
            item_int = batch['item_int_feats']
            offset = 0
            for head_idx, dim, vs in self._item_int_plan:
                if offset >= item_int.shape[1]:
                    break
                if head_idx >= 0:
                    head = self.item_int_heads[head_idx]
                    t = item_int[:, offset].long()
                    valid = (t > 0) & (t < vs)
                    if valid.any():
                        pred = head(output[valid])
                        loss = F.cross_entropy(pred, t[valid])
                    total_loss = total_loss + 0.1 * loss
                    loss_count += 1
                offset += dim

        # --- Auxiliary: predict user dense features from output ---
        # Use cosine similarity instead of MSE (dense features have huge value ranges)
        if self.user_dense_head is not None and 'user_dense_feats' in batch:
            targets = batch['user_dense_feats']
            pred = self.user_dense_head(output)
            # Cosine similarity loss: scale-invariant
            loss = 1.0 - F.cosine_similarity(pred, targets, dim=-1).mean()
            total_loss = total_loss + 0.1 * loss
            loss_count += 1

        # --- A3: Cross-domain prediction ---
        # Each domain's mean seq repr predicts the mean of other domains
        if self.cross_domain_heads is not None and len(domain_mean_reprs) > 1:
            for i in range(len(domain_mean_reprs)):
                others = [domain_mean_reprs[j].detach()
                          for j in range(len(domain_mean_reprs)) if j != i]
                target_repr = torch.stack(others, dim=0).mean(dim=0)
                pred_repr = self.cross_domain_heads[i](domain_mean_reprs[i])
                loss = 1.0 - F.cosine_similarity(pred_repr, target_repr, dim=-1).mean()
                total_loss = total_loss + 0.05 * loss
                loss_count += 1

        if loss_count > 0:
            total_loss = total_loss / loss_count

        return total_loss


# ═══════════════════════════════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════════════════════════════

def pretrain_mlm_if_needed(data_dir: str, schema_path: str,
                           model_args: Optional[dict] = None) -> None:
    """Run MLM pre-training if not already cached."""
    if _mlm_cached():
        logger.info("MLM weights found in cache, skipping pre-training.")
        return

    if model_args is None:
        logger.warning("No model_args provided for MLM, skipping.")
        return

    logger.info("=== Starting MLM pre-training ===")
    t0 = time.time()
    _run_mlm_training(data_dir, schema_path, model_args)
    elapsed = time.time() - t0
    logger.info(f"=== MLM pre-training complete in {elapsed:.1f}s ===")


def _run_mlm_training(data_dir: str, schema_path: str,
                      model_args: dict) -> None:
    """Build PCVRHyFormer, wrap with MLM heads, train, save."""
    from model import PCVRHyFormer
    from dataset import PCVRParquetDataset, NUM_TIME_BUCKETS

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"MLM device: {device}")

    with open(schema_path) as f:
        schema = json.load(f)

    # Parse seq_max_lens for MLM (use shorter seqs for speed)
    seq_max_lens = {}
    for domain in sorted(schema['seq'].keys()):
        seq_max_lens[domain] = MLM_MAX_SEQ_LEN

    # Build dataset
    dataset = PCVRParquetDataset(
        parquet_path=data_dir,
        schema_path=schema_path,
        batch_size=MLM_BATCH_SIZE,
        seq_max_lens=seq_max_lens,
        shuffle=True,
        buffer_batches=10,
        is_training=True,
    )

    loader = DataLoader(
        dataset,
        batch_size=None,
        num_workers=MLM_NUM_WORKERS,
        pin_memory=True,
    )

    # Build model (same architecture as main training)
    model = PCVRHyFormer(**model_args).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"PCVRHyFormer for MLM: {total_params:,} parameters")

    # Load W2V embeddings if available (W2V → MLM → finetune pipeline)
    from pretrain_w2v import load_w2v_into_model
    w2v_loaded = load_w2v_into_model(model, schema_path)
    if w2v_loaded > 0:
        logger.info(f"Loaded W2V into MLM model: {w2v_loaded} layers")

    # Wrap with MLM heads
    mlm_model = MLMWrapper(model, schema, mask_prob=MLM_MASK_PROB).to(device)
    mlm_params = sum(p.numel() for p in mlm_model.parameters())
    logger.info(f"MLM wrapper total params: {mlm_params:,}")

    # Optimizer
    optimizer = torch.optim.AdamW(mlm_model.parameters(), lr=MLM_LR, weight_decay=0.01)
    amp_dtype = torch.bfloat16 if device == 'cuda' and torch.cuda.is_bf16_supported() else torch.float32

    # Train
    for epoch in range(MLM_EPOCHS):
        mlm_model.train()
        epoch_loss = 0.0
        num_steps = 0
        t0 = time.time()

        for step, batch in enumerate(loader):
            device_batch = {}
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    device_batch[k] = v.to(device, non_blocking=True)
                else:
                    device_batch[k] = v

            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=(device == 'cuda')):
                loss = mlm_model(device_batch)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mlm_model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            num_steps += 1

            if (step + 1) % 200 == 0:
                avg = epoch_loss / num_steps
                elapsed = time.time() - t0
                logger.info(f"  MLM epoch {epoch+1} step {step+1}: loss={avg:.4f}, {elapsed:.1f}s")

        avg = epoch_loss / max(num_steps, 1)
        elapsed = time.time() - t0
        logger.info(f"MLM epoch {epoch+1}/{MLM_EPOCHS}: loss={avg:.4f}, "
                     f"{num_steps} steps, {elapsed:.1f}s")

    # Save the PCVRHyFormer state_dict (not the MLM heads)
    cache_path = _mlm_cache_path()
    torch.save(model.state_dict(), cache_path)
    logger.info(f"MLM pre-trained PCVRHyFormer saved to {cache_path}")

    del mlm_model, model, optimizer
    gc.collect()
    if device == 'cuda':
        torch.cuda.empty_cache()


def load_mlm_into_model(model) -> bool:
    """Load MLM pre-trained weights into PCVRHyFormer.

    Direct state_dict load since MLM uses the same PCVRHyFormer architecture.
    """
    cache_path = _mlm_cache_path()
    if not os.path.exists(cache_path):
        logger.info("No MLM weights found, skipping.")
        return False

    logger.info(f"Loading MLM pre-trained weights from {cache_path}")
    state_dict = torch.load(cache_path, map_location='cpu')

    # Load with strict=False: MLM might have been trained with slightly different config
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        logger.info(f"  Missing keys (expected): {len(missing)}")
    if unexpected:
        logger.info(f"  Unexpected keys (ignored): {len(unexpected)}")

    logger.info("MLM pre-trained weights loaded into model.")
    return True
