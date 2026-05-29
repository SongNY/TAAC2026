"""PCVRHyFormer training entry point (self-contained baseline).

Usage:
    python train.py [--num_epochs 10] [--batch_size 256] ...

Environment variables (take precedence over CLI flags):
    TRAIN_DATA_PATH  Training data directory (*.parquet + schema.json)
    TRAIN_CKPT_PATH  Checkpoint output directory
    TRAIN_LOG_PATH   Log directory
"""

import os
import json
import argparse
import logging
from pathlib import Path
from typing import List, Tuple

import torch

from utils import set_seed, EarlyStopping, create_logger
from dataset import FeatureSchema, get_pcvr_data, NUM_TIME_BUCKETS
from model import PCVRHyFormer
from trainer import PCVRHyFormerRankingTrainer


def build_feature_specs(
    schema: FeatureSchema,
    per_position_vocab_sizes: List[int],
) -> List[Tuple[int, int, int]]:
    """Build feature_specs of the form ``[(vocab_size, offset, length), ...]``
    ordered by the positions recorded in ``schema.entries``.
    """
    specs: List[Tuple[int, int, int]] = []
    for fid, offset, length in schema.entries:
        vs = max(per_position_vocab_sizes[offset:offset + length])
        specs.append((vs, offset, length))
    return specs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PCVRHyFormer Training")

    # Paths (environment variables take precedence).
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Training data directory (env: TRAIN_DATA_PATH)')
    parser.add_argument('--schema_path', type=str, default=None,
                        help='Schema JSON path (defaults to <data_dir>/schema.json)')
    parser.add_argument('--ckpt_dir', type=str, default=None,
                        help='Checkpoint output directory (env: TRAIN_CKPT_PATH)')
    parser.add_argument('--log_dir', type=str, default=None,
                        help='Log directory (env: TRAIN_LOG_PATH)')

    # Training hyperparameters.
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size for both training and validation')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate for dense parameters (AdamW)')
    parser.add_argument('--num_epochs', type=int, default=999,
                        help='Maximum number of training epochs '
                             '(typically terminated earlier by early stopping)')
    parser.add_argument('--patience', type=int, default=5,
                        help='Early-stopping patience '
                             '(number of validations without improvement)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Training device, e.g. cuda or cpu')

    # Data pipeline.
    parser.add_argument('--num_workers', type=int, default=16,
                        help='Number of DataLoader workers')
    parser.add_argument('--buffer_batches', type=int, default=20,
                        help='Shuffle buffer size, in units of batches. '
                             'Lower values reduce memory usage.')
    parser.add_argument('--train_ratio', type=float, default=1.0,
                        help='Fraction of training Row Groups to use (takes the first N%)')
    parser.add_argument('--valid_ratio', type=float, default=0.1,
                        help='Fraction of all Row Groups used for validation (takes the tail)')
    parser.add_argument('--eval_every_n_steps', type=int, default=0,
                        help='Run validation every N steps '
                             '(0 = only at the end of each epoch)')
    parser.add_argument('--seq_max_lens', type=str,
                        default='seq_a:256,seq_b:256,seq_c:512,seq_d:512',
                        help='Per-domain sequence truncation, format: seq_d:256,seq_c:128')

    # Model hyperparameters.
    parser.add_argument('--d_model', type=int, default=64,
                        help='Backbone hidden dimension (output size of each block)')
    parser.add_argument('--emb_dim', type=int, default=64,
                        help='Per-Embedding-table dimension (before projection)')
    parser.add_argument('--num_queries', type=int, default=1,
                        help='Number of Query tokens generated independently per sequence domain')
    parser.add_argument('--num_hyformer_blocks', type=int, default=2,
                        help='Number of stacked MultiSeqHyFormerBlock layers')
    parser.add_argument('--num_heads', type=int, default=4,
                        help='Number of attention heads (must satisfy d_model %% num_heads == 0)')
    parser.add_argument('--seq_encoder_type', type=str, default='transformer',
                        choices=['swiglu', 'transformer', 'longer'],
                        help='Sequence encoder variant: '
                             'swiglu = SwiGLU without attention, '
                             'transformer = standard self-attention, '
                             'longer = Top-K compressed encoder '
                             '(only this variant consumes --seq_top_k / --seq_causal)')
    parser.add_argument('--hidden_mult', type=int, default=4,
                        help='FFN inner-dim multiplier relative to d_model')
    parser.add_argument('--dropout_rate', type=float, default=0.01,
                        help='Dropout rate for the backbone '
                             '(seq id-embedding dropout is twice this value)')
    parser.add_argument('--seq_top_k', type=int, default=50,
                        help='Number of most-recent tokens kept by LongerEncoder '
                             '(only effective when --seq_encoder_type=longer)')
    parser.add_argument('--seq_causal', action='store_true', default=False,
                        help='Whether the LongerEncoder self-attention uses a causal mask '
                             '(only effective when --seq_encoder_type=longer)')
    parser.add_argument('--action_num', type=int, default=1,
                        help='Classifier output dimension '
                             '(1 = single binary-classification logit; >1 = multi-label)')
    parser.add_argument('--use_time_buckets', action='store_true', default=True,
                        help='Enable the time-bucket embedding (default on). '
                             'The actual bucket count is uniquely determined by '
                             'dataset.BUCKET_BOUNDARIES; this flag is a pure on/off switch.')
    parser.add_argument('--no_time_buckets', dest='use_time_buckets', action='store_false',
                        help='Disable the time-bucket embedding')
    parser.add_argument('--rank_mixer_mode', type=str, default='full',
                        choices=['full', 'ffn_only', 'none'],
                        help='RankMixerBlock mode: '
                             'full = token mixing + per-token FFN (requires d_model divisible by T), '
                             'ffn_only = per-token FFN only, '
                             'none = identity passthrough')
    parser.add_argument('--use_rope', action='store_true', default=False,
                        help='Enable RoPE positional encoding in sequence attention')
    parser.add_argument('--rope_base', type=float, default=10000.0,
                        help='RoPE base frequency (default 10000)')

    # Loss function.
    parser.add_argument('--loss_type', type=str, default='bce', choices=['bce', 'focal'],
                        help='Loss type: bce = BCEWithLogits, focal = Focal Loss')
    parser.add_argument('--focal_alpha', type=float, default=0.1,
                        help='Focal Loss positive-class weight alpha '
                             '(effective only when --loss_type=focal)')
    parser.add_argument('--focal_gamma', type=float, default=2.0,
                        help='Focal Loss focusing parameter gamma '
                             '(effective only when --loss_type=focal)')

    # Sparse optimizer.
    parser.add_argument('--sparse_lr', type=float, default=0.05,
                        help='Learning rate for sparse parameters (Adagrad over Embeddings)')
    parser.add_argument('--sparse_weight_decay', type=float, default=0.0,
                        help='Weight decay for sparse parameters (Adagrad over Embeddings)')
    parser.add_argument('--reinit_sparse_after_epoch', type=int, default=1,
                        help='Starting from the N-th epoch, at the end of every epoch '
                             're-initialize Embeddings with vocab_size > '
                             '--reinit_cardinality_threshold and rebuild the Adagrad '
                             'optimizer state (cold-restart trick for high-cardinality '
                             'features to reduce overfitting)')
    parser.add_argument('--reinit_cardinality_threshold', type=int, default=0,
                        help='Cardinality threshold used by the re-init strategy: '
                             'Embeddings whose vocab_size exceeds this value are reset '
                             'at each epoch end (0 = never reset any Embedding)')

    # Embedding construction control.
    parser.add_argument('--emb_skip_threshold', type=int, default=0,
                        help='At model construction time, features whose vocab_size '
                             'exceeds this value get no Embedding and are represented '
                             'by a zero vector at forward time (0 = no skipping; '
                             'all features get an Embedding). Useful for saving GPU '
                             'memory on ultra-high-cardinality features.')
    parser.add_argument('--seq_id_threshold', type=int, default=10000,
                        help='Within the sequence tokenizer, features with vocab_size '
                             'exceeding this value are treated as id features and receive '
                             'extra dropout(rate*2) during training to reduce overfitting. '
                             'Features at or below this threshold are treated as side-info '
                             'and receive no extra dropout.')

    _default_ns_groups = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'ns_groups.json')
    parser.add_argument('--ns_groups_json', type=str, default=_default_ns_groups,
                        help='Path to the NS-groups JSON file. If it does not exist, '
                             'each feature is placed in its own singleton group.')

    # NS tokenizer variant.
    parser.add_argument('--ns_tokenizer_type', type=str, default='rankmixer',
                        choices=['group', 'rankmixer'],
                        help='NS tokenizer variant: '
                             'group = project each group to one token, '
                             'rankmixer = concatenate all embeddings then split into '
                             'equal-size chunks (token count is tunable)')
    parser.add_argument('--user_ns_tokens', type=int, default=0,
                        help='Number of user NS tokens in rankmixer mode '
                             '(0 = automatically use the number of user groups)')
    parser.add_argument('--item_ns_tokens', type=int, default=0,
                        help='Number of item NS tokens in rankmixer mode '
                             '(0 = automatically use the number of item groups)')
    parser.add_argument('--use_amp', action='store_true', default=True,
                        help='Use bf16 autocast for forward (no GradScaler needed). '
                             'Roughly 1.5-2x speedup on H20/A100, no accuracy loss.')
    parser.add_argument('--no_amp', dest='use_amp', action='store_false',
                        help='Disable AMP, use full fp32.')
    parser.add_argument('--enable_semantic_id', action='store_true', default=True,
                        help='对 LEAF_FID_PER_DOMAIN 中的 fid 启用 SemanticIDEmbedding '
                             '替代原本的 nn.Embedding/skip。codebook 在 USER_CACHE_PATH 缓存。')
    parser.add_argument('--no_semantic_id', dest='enable_semantic_id', action='store_false',
                        help='关闭 SemanticID，回到 0843 原始行为')
    parser.add_argument('--aux_mlm_weight', type=float, default=0.0,
                        help='MLM joint training 权重 (0=关闭，>0 启用 per-domain mask 调度)')
    parser.add_argument('--unk_id_mask_rate', type=float, default=0.0,
                        help='Per-token seq ID mask 比例（训练时随机替换成 UNK 模拟冷启）')
    parser.add_argument('--label_smoothing', type=float, default=0.0,
                        help='Label smoothing for BCE')
    parser.add_argument('--use_time_features', action='store_true', default=False,
                        help='启用 sample-level hour + per-position seq hour/dow/tod。'
                             '0513 实验显示：开了反而 -0.008 AUC（可能 overfit），默认关。')
    parser.add_argument('--save_epoch_start', type=int, default=0,
                        help='从该 epoch 开始无条件保存每个 epoch 的 ckpt（普通 global_step 命名），'
                             '同时禁用 early_stopping。0 = 关闭，沿用旧行为（仅 best_model 保存）。')
    parser.add_argument('--use_target_attention', action='store_true', default=False,
                        help='DIN 风格 target attention：item NS tokens 作 query attend 到每个 seq，'
                             '结果与 NS+seq mean/max pool 一起进 query_ffns。')
    parser.add_argument('--no_target_attention', dest='use_target_attention', action='store_false')
    parser.add_argument('--use_seq_gating', action='store_true', default=False,
                        help='NLIR-lite GLU gate per domain（防 SCP），参考腾讯 TokenFormer。'
                             '在 seq token 出 _embed_seq_domain 之前过一道 GLU 增强 representation。')

    args = parser.parse_args()

    # ---- Override: 对齐 0843 run.sh 的有效配置 + AMP + 长序列 + SemanticID ----
    # 0843 已验证 AUC=0.843，这里复用其完整组合，再叠 3 个改动
    args.ns_tokenizer_type = 'rankmixer'
    args.user_ns_tokens = 5
    args.item_ns_tokens = 2
    args.num_queries = 2
    args.ns_groups_json = ''                # rankmixer 模式不读 ns_groups.json
    args.emb_skip_threshold = 1000000       # vocab > 1M 跳过；0843 已验证
    args.num_workers = 16                   # 0843 是 8，这里提到 16 配合 AMP 喂得更快
    args.use_amp = True                     # bf16 autocast，预期 1.5-2x 加速
    args.seq_max_lens = 'seq_a:512,seq_b:512,seq_c:512,seq_d:1024'  # seq_d 高频长序列 → 1024
    args.enable_semantic_id = True          # fid69 (seq_b) / fid47 (seq_c) 改用 SemanticID
    args.batch_size = 512                   # 4 类 aux loss 配 bs=512（按 TokenFormer 0518_849 同款）
    # 下面 3 个 tune 旋钮，默认全关
    args.aux_mlm_weight = 0.1               # MLM joint training，前 3 epoch 权重高，后期 0.1
    args.label_smoothing = 0.02             # 防 label 噪声 + 减 logit 极端值，0509 同款
    # unk_id_mask_rate 用 per-domain dict（按 train/test 实测 unseen 比例）
    # 跟 trainer.py 的 MLM _PER_DOMAIN_FLOOR 一致
    # 设成 0.0 等价于关；要关掉就改回 args.unk_id_mask_rate = 0.0
    args.unk_id_mask_rate = {
        'seq_a': 0.006,   # 实测 0.60% unseen tokens
        'seq_b': 0.060,   # 实测 6.01%
        'seq_c': 0.085,   # 实测 8.57%
        'seq_d': 0.001,   # 实测 0.02%
    }
    # 时间特征开关：现在只加 seq per-position（hour/dow/tod），sample 级 hour 砍掉
    # 上次全开（sample + seq）-0.008 AUC，怀疑 sample-level 拖累；只留 seq 再试
    args.use_time_features = True   # 启用 per-token hour + dow（4 域各自独立 emb）
    # reinit 阈值：vs ≤ 1000 跳过 reset（低基数无过拟合）；> 1000 才 reset（防个体过拟合）
    # SemanticID 在 model 里独立处理，永远跳过 reset
    args.reinit_cardinality_threshold = 1000
    # 训练 5 epoch；epoch 3/4/5 额外保存 epoch dump（普通 global_step 命名）
    # early_stopping 仍正常工作（触发就 break），只是末段多保留几个 ckpt 备选
    args.num_epochs = 6
    args.save_epoch_start = 3
    # DIN target attention：实测 0.845234 比无 DIN 的 0.846555 还低 → 关掉
    args.use_target_attention = False
    # NLIR-lite seq gating（防 SCP），参考腾讯 TokenFormer
    args.use_seq_gating = True
    # MLM warm-up 跳过：True = 直接用 per-domain floor + aux_mlm_weight，不走衰减
    # 0.30→floor 的 mask rate 衰减 / 0.3→0.2→0.1 的 weight 衰减全部跳过
    args.skip_mlm_warmup = True

    # ───── TokenFormer 切换（unified token stream, BFTS + NLIR + NS discard） ─────
    # True = 用 TokenFormerModel（drop-in replace PCVRHyFormer）；False = 原架构
    args.use_tokenformer = True
    args.tokenformer_num_blocks = 4         # paper TokenFormer-T 是 depth=4
    args.tokenformer_num_full_attn = 2      # L_f：bottom 2 层 full attention
    args.tokenformer_swa_windows = [64, 32]  # interleave 后窗口对应 "最近 N 个 events"；[64,32] 跟 paper [32,16] 接近，保守
    # Per-field tokenization (paper-aligned): user_int 46 + item_int 14 各 1 token + ResSwiGLU
    args.tokenformer_per_field = True
    # TokenFormer 不兼容现有 MLM 联合训练（unified stream，head 接口不同）
    if args.use_tokenformer:
        args.aux_mlm_weight = 0.0
        # 减 seq 长度防 OOM：unified stream 总长 = F + sum(seq_lens) + V + SEP
        # 默认 a:512 b:512 c:512 d:1024 → T=2560，flash attention 应付得来但保守
        # 真要冲长度再放回去
        args.seq_max_lens = 'seq_a:256,seq_b:256,seq_c:512,seq_d:512'  # 当前配置，下版再换 time-budget

    # Environment variables take precedence.
    args.data_dir = os.environ.get('TRAIN_DATA_PATH', args.data_dir)
    args.ckpt_dir = os.environ.get('TRAIN_CKPT_PATH', args.ckpt_dir)
    args.log_dir = os.environ.get('TRAIN_LOG_PATH', args.log_dir)
    args.tf_events_dir = os.environ.get('TRAIN_TF_EVENTS_PATH')

    return args


def main() -> None:
    args = parse_args()

    # Create output directories.
    Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    Path(args.tf_events_dir).mkdir(parents=True, exist_ok=True)

    # Initialize logger and RNG.
    set_seed(args.seed)
    create_logger(os.path.join(args.log_dir, 'train.log'))
    logging.info(f"Args: {vars(args)}")

    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(args.tf_events_dir)

    # ---- Data loading ----
    if args.schema_path:
        schema_path = args.schema_path
    else:
        schema_path = os.path.join(args.data_dir, 'schema.json')

    if not os.path.exists(schema_path):
        raise FileNotFoundError(f"schema file not found at {schema_path}")

    # Parse per-domain sequence-length overrides.
    seq_max_lens = {}
    if args.seq_max_lens:
        for pair in args.seq_max_lens.split(','):
            k, v = pair.split(':')
            seq_max_lens[k.strip()] = int(v.strip())
        logging.info(f"Seq max_lens override: {seq_max_lens}")

    logging.info("Using Parquet data format (IterableDataset)")
    train_loader, valid_loader, pcvr_dataset = get_pcvr_data(
        data_dir=args.data_dir,
        schema_path=schema_path,
        batch_size=args.batch_size,
        valid_ratio=args.valid_ratio,
        train_ratio=args.train_ratio,
        num_workers=args.num_workers,
        buffer_batches=args.buffer_batches,
        seed=args.seed,
        seq_max_lens=seq_max_lens,
    )

    # ---- NS groups ----
    if args.ns_groups_json and os.path.exists(args.ns_groups_json):
        logging.info(f"Loading NS groups from {args.ns_groups_json}")
        with open(args.ns_groups_json, 'r') as f:
            ns_groups_cfg = json.load(f)
        user_fid_to_idx = {fid: i for i, (fid, _, _) in enumerate(pcvr_dataset.user_int_schema.entries)}
        item_fid_to_idx = {fid: i for i, (fid, _, _) in enumerate(pcvr_dataset.item_int_schema.entries)}
        user_ns_groups = [[user_fid_to_idx[f] for f in fids] for fids in ns_groups_cfg['user_ns_groups'].values()]
        item_ns_groups = [[item_fid_to_idx[f] for f in fids] for fids in ns_groups_cfg['item_ns_groups'].values()]
        logging.info(f"User NS groups ({len(user_ns_groups)}): {list(ns_groups_cfg['user_ns_groups'].keys())}")
        logging.info(f"Item NS groups ({len(item_ns_groups)}): {list(ns_groups_cfg['item_ns_groups'].keys())}")
    else:
        logging.info("No NS groups JSON found, using default: each feature as one group")
        user_ns_groups = [[i] for i in range(len(pcvr_dataset.user_int_schema.entries))]
        item_ns_groups = [[i] for i in range(len(pcvr_dataset.item_int_schema.entries))]

    # ---- Build model ----
    user_int_feature_specs = build_feature_specs(
        pcvr_dataset.user_int_schema, pcvr_dataset.user_int_vocab_sizes)
    item_int_feature_specs = build_feature_specs(
        pcvr_dataset.item_int_schema, pcvr_dataset.item_int_vocab_sizes)

    # 语义 ID：仅启用 fid69 (seq_b) / fid47 (seq_c)。
    # USER_CACHE_PATH 已经从 0509 那边训好了，pretrain_semantic_id_if_needed
    # 会检测到缓存命中直接 return；失败 → 静默回退原 nn.Embedding/skip
    from model import LEAF_FID_PER_DOMAIN as _SEM_DOMAINS
    semantic_id_codes = {}
    if args.enable_semantic_id:
        try:
            from train_semantic_id import pretrain_semantic_id_if_needed
            target_domains = [d for d in _SEM_DOMAINS.keys()
                              if d in pcvr_dataset.seq_domains]
            sem_dir = pretrain_semantic_id_if_needed(
                args.data_dir, schema_path=schema_path,
                domains=target_domains,
            )
            for domain in target_domains:
                f = os.path.join(str(sem_dir), f"{domain}_semantic_id.npz")
                if not os.path.exists(f):
                    logging.warning(f"[SemanticID] {domain} codebook missing at {f}")
                    continue
                try:
                    import numpy as _np
                    d = _np.load(f)
                    semantic_id_codes[domain] = {
                        'leaves': d['leaves'],
                        'codes': d['codes'],
                        'num_clusters': int(d['num_clusters']),
                        'num_levels': int(d['num_levels']),
                    }
                    logging.info(f"[SemanticID] Loaded {domain}: "
                                 f"{len(d['leaves'])} leaves, "
                                 f"{int(d['num_levels'])}×{int(d['num_clusters'])}")
                except Exception as exc:
                    logging.warning(f"[SemanticID] Failed to load {f}: {exc}")
        except Exception as exc:
            logging.warning(
                f"[SemanticID] init failed ({exc}), "
                f"fall back to nn.Embedding/skip"
            )
            semantic_id_codes = {}

    model_args = {
        "user_int_feature_specs": user_int_feature_specs,
        "item_int_feature_specs": item_int_feature_specs,
        "user_dense_dim": pcvr_dataset.user_dense_schema.total_dim,
        "user_dense_feature_dims": [(fid, dim) for fid, dim in pcvr_dataset._user_dense_cols],
        "use_target_attention": args.use_target_attention,
        "use_seq_gating": args.use_seq_gating,
        "item_dense_dim": pcvr_dataset.item_dense_schema.total_dim,
        "seq_vocab_sizes": pcvr_dataset.seq_domain_vocab_sizes,
        "user_ns_groups": user_ns_groups,
        "item_ns_groups": item_ns_groups,
        "d_model": args.d_model,
        "emb_dim": args.emb_dim,
        "num_queries": args.num_queries,
        "num_hyformer_blocks": args.num_hyformer_blocks,
        "num_heads": args.num_heads,
        "seq_encoder_type": args.seq_encoder_type,
        "hidden_mult": args.hidden_mult,
        "dropout_rate": args.dropout_rate,
        "seq_top_k": args.seq_top_k,
        "seq_causal": args.seq_causal,
        "action_num": args.action_num,
        "num_time_buckets": NUM_TIME_BUCKETS if args.use_time_buckets else 0,
        "rank_mixer_mode": args.rank_mixer_mode,
        "use_rope": args.use_rope,
        "rope_base": args.rope_base,
        "emb_skip_threshold": args.emb_skip_threshold,
        "seq_id_threshold": args.seq_id_threshold,
        "ns_tokenizer_type": args.ns_tokenizer_type,
        "user_ns_tokens": args.user_ns_tokens,
        "item_ns_tokens": args.item_ns_tokens,
        "seq_sideinfo_fids": pcvr_dataset.sideinfo_fids,
        "semantic_id_codes": semantic_id_codes if semantic_id_codes else None,
        # MLM / NS fid mask 路径需要的 fid 列表
        "unk_id_mask_rate": args.unk_id_mask_rate,
        "user_int_fids": [fid for fid, _, _ in pcvr_dataset.user_int_schema.entries],
        "item_int_fids": [fid for fid, _, _ in pcvr_dataset.item_int_schema.entries],
    }

    if args.use_tokenformer:
        import inspect
        from tokenformer import TokenFormerModel
        # 用 inspect.signature 精确过滤，只传 TokenFormerModel 真正接受的 kwargs
        # 避免 PCVRHyFormer 专属参数（num_hyformer_blocks/use_target_attention/...）漏过去
        _tf_sig = set(inspect.signature(TokenFormerModel.__init__).parameters.keys())
        tokenformer_args = {k: v for k, v in model_args.items() if k in _tf_sig}
        tokenformer_args.update({
            "num_blocks": args.tokenformer_num_blocks,
            "num_full_attn_layers": args.tokenformer_num_full_attn,
            "swa_windows": args.tokenformer_swa_windows,
            "per_field": args.tokenformer_per_field,
        })
        model = TokenFormerModel(**tokenformer_args).to(args.device)
        logging.info(f"TokenFormerModel created: blocks={args.tokenformer_num_blocks}, "
                     f"L_f={args.tokenformer_num_full_attn}, swa_windows={args.tokenformer_swa_windows}, "
                     f"d_model={args.d_model}, heads={args.num_heads}")
    else:
        model = PCVRHyFormer(**model_args).to(args.device)
        # Log model sizing info.
        num_sequences = len(pcvr_dataset.seq_domains)
        num_ns = model.num_ns
        T = args.num_queries * num_sequences + num_ns
        logging.info(f"PCVRHyFormer model created: num_ns={num_ns}, T={T}, d_model={args.d_model}, rank_mixer_mode={args.rank_mixer_mode}")
    logging.info(f"User NS groups: {user_ns_groups}")
    logging.info(f"Item NS groups: {item_ns_groups}")
    total_params = sum(p.numel() for p in model.parameters())
    logging.info(f"Total parameters: {total_params:,}")

    # ---- Training ----
    early_stopping = EarlyStopping(
        checkpoint_path=os.path.join(args.ckpt_dir, "placeholder", "model.pt"),
        patience=args.patience,
        label='model',
    )

    ckpt_params = {
        "layer": args.num_hyformer_blocks,
        "head": args.num_heads,
        "hidden": args.d_model,
    }

    # MLM 需要的 schema_raw（含 fid → vocab_size / dim 信息）—— 直接读 schema.json
    schema_raw = None
    if args.aux_mlm_weight > 0:
        with open(schema_path) as f:
            schema_raw = json.load(f)
        # MLMWrapper 期望 schema_raw['user_int'] 是 [(fid, vocab_size, length), ...]
        # 直接从 dataset 拼出来（feature_specs 是 (vs, offset, length)）
        schema_raw['user_int'] = [
            (fid, vs, length)
            for (vs, offset, length), (fid, _, _) in zip(
                user_int_feature_specs, pcvr_dataset.user_int_schema.entries)
        ]
        schema_raw['item_int'] = [
            (fid, vs, length)
            for (vs, offset, length), (fid, _, _) in zip(
                item_int_feature_specs, pcvr_dataset.item_int_schema.entries)
        ]

    trainer = PCVRHyFormerRankingTrainer(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        lr=args.lr,
        num_epochs=args.num_epochs,
        device=args.device,
        save_dir=args.ckpt_dir,
        early_stopping=early_stopping,
        loss_type=args.loss_type,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
        sparse_lr=args.sparse_lr,
        sparse_weight_decay=args.sparse_weight_decay,
        reinit_sparse_after_epoch=args.reinit_sparse_after_epoch,
        reinit_cardinality_threshold=args.reinit_cardinality_threshold,
        ckpt_params=ckpt_params,
        writer=writer,
        schema_path=schema_path,
        ns_groups_path=args.ns_groups_json if args.ns_groups_json and os.path.exists(args.ns_groups_json) else None,
        eval_every_n_steps=args.eval_every_n_steps,
        train_config=vars(args),
        use_amp=args.use_amp,
        aux_mlm_weight=args.aux_mlm_weight,
        schema_raw=schema_raw,
        label_smoothing=args.label_smoothing,
        use_time_features=args.use_time_features,
        save_epoch_start=args.save_epoch_start,
        skip_mlm_warmup=args.skip_mlm_warmup,
    )

    trainer.train()
    writer.close()

    logging.info("Training complete!")


if __name__ == "__main__":
    main()
