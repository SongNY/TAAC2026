"""PCVRHyFormer inference script for model evaluation.

This script is the inference entry point required by the AngelML platform.
It must contain a main() function that takes no arguments.

Environment variables:
    MODEL_OUTPUT_PATH   Path to the published model checkpoint directory
    EVAL_DATA_PATH      Path to test data directory (*.parquet + schema.json)
    EVAL_RESULT_PATH    Output path for predictions.json
    EVAL_INFER_PATH     Directory containing this script and supporting files
    USER_CACHE_PATH     Shared cache path (20GB quota)
"""

import os
# 减 CUDA fragmentation：TokenFormer unified stream 在共享 GPU 上易 OOM
# 必须在 import torch 之前设置才生效
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import sys
import json
import glob
import logging
from typing import List, Tuple

import numpy as np
import torch
from tqdm import tqdm


def build_feature_specs(
    schema: 'FeatureSchema',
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


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
    )


def find_best_checkpoint(model_dir: str) -> str:
    """Find the best model checkpoint in the model output directory."""
    # Look for best_model directories first
    best_dirs = glob.glob(os.path.join(model_dir, '*best_model'))
    if best_dirs:
        best_dir = sorted(best_dirs)[-1]
        model_path = os.path.join(best_dir, 'model.pt')
        if os.path.exists(model_path):
            return best_dir

    # Fall back to any global_step directory
    step_dirs = glob.glob(os.path.join(model_dir, 'global_step*'))
    if step_dirs:
        # Sort by step number
        step_dirs.sort(key=lambda x: int(x.split('global_step')[1].split('.')[0]))
        for d in reversed(step_dirs):
            model_path = os.path.join(d, 'model.pt')
            if os.path.exists(model_path):
                return d

    # Maybe model.pt is directly in model_dir
    if os.path.exists(os.path.join(model_dir, 'model.pt')):
        return model_dir

    raise FileNotFoundError(f"No model.pt found in {model_dir}")


def main():
    setup_logging()

    # 减少 CUDA 显存碎片（推理跑长 + 大 batch 时避免 OOM）
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

    model_dir = os.environ.get('MODEL_OUTPUT_PATH', './outputs/ckpt')
    eval_data_dir = os.environ.get('EVAL_DATA_PATH', './data')
    result_dir = os.environ.get('EVAL_RESULT_PATH', './outputs/results')
    infer_dir = os.environ.get('EVAL_INFER_PATH', os.path.dirname(os.path.abspath(__file__)))

    # Add infer_dir to path so we can import our modules
    if infer_dir not in sys.path:
        sys.path.insert(0, infer_dir)

    from dataset import FeatureSchema, PCVRParquetDataset, NUM_TIME_BUCKETS
    from model import PCVRHyFormer, ModelInput

    os.makedirs(result_dir, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logging.info(f"Using device: {device}")

    # Find best checkpoint
    ckpt_dir = find_best_checkpoint(model_dir)
    logging.info(f"Using checkpoint from: {ckpt_dir}")

    # Load train config
    config_path = os.path.join(ckpt_dir, 'train_config.json')
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"train_config.json not found in {ckpt_dir}")
    with open(config_path) as f:
        train_config = json.load(f)
    logging.info(f"Loaded train config: {json.dumps(train_config, indent=2)}")
    # 一行摘要方便快速验证关键超参
    logging.info(
        f"[summary] d_model={train_config.get('d_model')}, "
        f"layers={train_config.get('num_hyformer_blocks')}, "
        f"heads={train_config.get('num_heads')}, "
        f"seq_max_lens={train_config.get('seq_max_lens')}, "
        f"ns_tokenizer={train_config.get('ns_tokenizer_type')}, "
        f"semantic_id={train_config.get('enable_semantic_id')}, "
        f"emb_skip={train_config.get('emb_skip_threshold')}, "
        f"aux_mlm={train_config.get('aux_mlm_weight')}, "
        f"batch_size={train_config.get('batch_size')}"
    )

    # Load schema from checkpoint directory
    schema_path = os.path.join(ckpt_dir, 'schema.json')
    if not os.path.exists(schema_path):
        # Fall back to eval data dir
        schema_path = os.path.join(eval_data_dir, 'schema.json')
    if not os.path.exists(schema_path):
        raise FileNotFoundError(f"schema.json not found in {ckpt_dir} or {eval_data_dir}")
    logging.info(f"Using schema from: {schema_path}")

    # Parse seq max_lens
    seq_max_lens = {}
    if train_config.get('seq_max_lens'):
        for pair in train_config['seq_max_lens'].split(','):
            k, v = pair.split(':')
            seq_max_lens[k.strip()] = int(v.strip())

    # Build dataset for test data
    pcvr_dataset = PCVRParquetDataset(
        parquet_path=eval_data_dir,
        schema_path=schema_path,
        batch_size=128,    # TokenFormer unified stream activation 大，bs 256 实测 OOM → 降到 128
        seq_max_lens=seq_max_lens,
        shuffle=False,
        buffer_batches=0,
        is_training=False,
    )

    # Build data loader
    from torch.utils.data import DataLoader

    test_loader = DataLoader(
        pcvr_dataset,
        batch_size=None,
        num_workers=min(train_config.get('num_workers', 4), 4),
        pin_memory=True,
    )

    # Load NS groups if applicable
    ns_groups_json = train_config.get('ns_groups_json', '')
    if ns_groups_json and not os.path.isabs(ns_groups_json):
        ns_groups_json = os.path.join(ckpt_dir, ns_groups_json)

    if ns_groups_json and os.path.exists(ns_groups_json):
        with open(ns_groups_json) as f:
            ns_groups_cfg = json.load(f)
        user_fid_to_idx = {fid: i for i, (fid, _, _) in enumerate(pcvr_dataset.user_int_schema.entries)}
        item_fid_to_idx = {fid: i for i, (fid, _, _) in enumerate(pcvr_dataset.item_int_schema.entries)}
        user_ns_groups = [[user_fid_to_idx[f] for f in fids] for fids in ns_groups_cfg['user_ns_groups'].values()]
        item_ns_groups = [[item_fid_to_idx[f] for f in fids] for fids in ns_groups_cfg['item_ns_groups'].values()]
    else:
        user_ns_groups = [[i] for i in range(len(pcvr_dataset.user_int_schema.entries))]
        item_ns_groups = [[i] for i in range(len(pcvr_dataset.item_int_schema.entries))]

    # Build model
    user_int_feature_specs = build_feature_specs(
        pcvr_dataset.user_int_schema, pcvr_dataset.user_int_vocab_sizes)
    item_int_feature_specs = build_feature_specs(
        pcvr_dataset.item_int_schema, pcvr_dataset.item_int_vocab_sizes)

    # ---- 加载 SemanticID codebook（仅 fid69/fid47）----
    # 优先从 ckpt_dir 找（trainer 已 bundle），fallback 到 USER_CACHE_PATH
    from model import LEAF_FID_PER_DOMAIN as _SEM_DOMAINS
    semantic_id_codes = {}
    if train_config.get('enable_semantic_id', True):  # 跟 train.py override 一致默认 True
        try:
            import numpy as _np
            try:
                from train_semantic_id import get_cache_dir as _get_sem_id_cache_dir
                fallback_sem_dir = str(_get_sem_id_cache_dir())
            except Exception:
                fallback_sem_dir = ''
            target_domains = [d for d in _SEM_DOMAINS.keys()
                              if d in pcvr_dataset.seq_domains]
            for domain in target_domains:
                f_ckpt = os.path.join(ckpt_dir, f"{domain}_semantic_id.npz")
                f_cache = os.path.join(fallback_sem_dir, f"{domain}_semantic_id.npz") \
                    if fallback_sem_dir else ''
                if os.path.exists(f_ckpt):
                    f = f_ckpt; src = "ckpt"
                elif f_cache and os.path.exists(f_cache):
                    f = f_cache; src = "USER_CACHE_PATH"
                else:
                    logging.warning(
                        f"[SemanticID] {domain} codebook missing at both "
                        f"{f_ckpt} and {f_cache}. "
                        f"state_dict load WILL FAIL if model was trained with SemanticID."
                    )
                    continue
                try:
                    d = _np.load(f)
                    semantic_id_codes[domain] = {
                        'leaves': d['leaves'],
                        'codes': d['codes'],
                        'num_clusters': int(d['num_clusters']),
                        'num_levels': int(d['num_levels']),
                    }
                    logging.info(f"[SemanticID] Loaded {domain} from {src}: "
                                 f"{len(d['leaves'])} leaves, "
                                 f"{int(d['num_levels'])}×{int(d['num_clusters'])}")
                except Exception as exc:
                    logging.warning(f"[SemanticID] Failed to load {f}: {exc}")
        except Exception as exc:
            logging.warning(f"[SemanticID] init failed: {exc}")

    model_args = {
        "user_int_feature_specs": user_int_feature_specs,
        "item_int_feature_specs": item_int_feature_specs,
        "user_dense_dim": pcvr_dataset.user_dense_schema.total_dim,
        "item_dense_dim": pcvr_dataset.item_dense_schema.total_dim,
        "seq_vocab_sizes": pcvr_dataset.seq_domain_vocab_sizes,
        "user_ns_groups": user_ns_groups,
        "item_ns_groups": item_ns_groups,
        "d_model": train_config.get('d_model', 64),
        "emb_dim": train_config.get('emb_dim', 64),
        "num_queries": train_config.get('num_queries', 1),
        "num_hyformer_blocks": train_config.get('num_hyformer_blocks', 2),
        "num_heads": train_config.get('num_heads', 4),
        "seq_encoder_type": train_config.get('seq_encoder_type', 'transformer'),
        "hidden_mult": train_config.get('hidden_mult', 4),
        "dropout_rate": train_config.get('dropout_rate', 0.01),
        "seq_top_k": train_config.get('seq_top_k', 50),
        "seq_causal": train_config.get('seq_causal', False),
        "action_num": train_config.get('action_num', 1),
        "num_time_buckets": NUM_TIME_BUCKETS if train_config.get('use_time_buckets', True) else 0,
        "rank_mixer_mode": train_config.get('rank_mixer_mode', 'full'),
        "use_rope": train_config.get('use_rope', False),
        "rope_base": train_config.get('rope_base', 10000.0),
        "emb_skip_threshold": train_config.get('emb_skip_threshold', 0),
        "seq_id_threshold": train_config.get('seq_id_threshold', 10000),
        "ns_tokenizer_type": train_config.get('ns_tokenizer_type', 'rankmixer'),
        "user_ns_tokens": train_config.get('user_ns_tokens', 0),
        "item_ns_tokens": train_config.get('item_ns_tokens', 0),
    }

    # Only pass new-style kwargs if the model actually supports them
    import inspect
    model_init_params = set(inspect.signature(PCVRHyFormer.__init__).parameters.keys())

    optional_args = {
        "use_target_attention": train_config.get('use_target_attention', False),
        "use_seq_gating": train_config.get('use_seq_gating', False),
        "use_cross_domain": train_config.get('use_cross_domain', False),
        # SemanticID：必须传一致的 codes，否则 state_dict 形状不匹配
        "seq_sideinfo_fids": pcvr_dataset.sideinfo_fids,
        "semantic_id_codes": semantic_id_codes if semantic_id_codes else None,
        # 下面这些不影响 state_dict（推理时 self.training=False，mask 不触发），
        # 但传一份保持与 train 端构造对称，便于诊断
        "user_int_fids": [fid for fid, _, _ in pcvr_dataset.user_int_schema.entries],
        "item_int_fids": [fid for fid, _, _ in pcvr_dataset.item_int_schema.entries],
        "unk_id_mask_rate": 0.0,   # 推理永远不 mask
    }
    for k, v in optional_args.items():
        if k in model_init_params:
            model_args[k] = v

    # 总是传 user_dense_feature_dims：model 内部根据是否传判断启用 UE-split
    # 如果 ckpt 是老 model（没 ue_dense_proj 参数）会有 missing keys 警告但不影响推理
    if 'user_dense_feature_dims' in model_init_params:
        model_args["user_dense_feature_dims"] = [
            (fid, dim) for fid, dim in pcvr_dataset._user_dense_cols
        ]

    # TokenFormer 切换：从 train_config 读 use_tokenformer
    use_tokenformer = train_config.get('use_tokenformer', False)
    if use_tokenformer:
        from tokenformer import TokenFormerModel
        # 用 inspect.signature 精确过滤（跟 train.py 对齐，避免漏 key 或误 drop）
        tf_init_params = set(inspect.signature(TokenFormerModel.__init__).parameters.keys())
        tokenformer_args = {k: v for k, v in model_args.items() if k in tf_init_params}
        tokenformer_args.update({
            "num_blocks": train_config.get('tokenformer_num_blocks', 4),
            "num_full_attn_layers": train_config.get('tokenformer_num_full_attn', 2),
            "swa_windows": train_config.get('tokenformer_swa_windows', [32, 16]),
            "per_field": train_config.get('tokenformer_per_field', False),
        })
        model = TokenFormerModel(**tokenformer_args).to(device)
    else:
        model = PCVRHyFormer(**model_args).to(device)

    # Load weights
    model_path = os.path.join(ckpt_dir, 'model.pt')
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    logging.info(f"Loaded model weights from {model_path}")
    total_params = sum(p.numel() for p in model.parameters())
    logging.info(f"Total parameters: {total_params:,}")

    # bf16 autocast (与 train AMP 对齐) — H20 / A100 / H100 支持，否则回退 fp32
    use_amp = device == 'cuda' and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    logging.info(f"Inference AMP: {use_amp}, dtype: {amp_dtype}")

    # Run inference
    all_user_ids = []
    all_probs = []
    _logged_mem = False

    with torch.no_grad(), torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
        for batch_idx, batch in enumerate(tqdm(test_loader, desc="Inference")):
            # Move tensors to device
            device_batch = {}
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    device_batch[k] = v.to(device, non_blocking=True)
                else:
                    device_batch[k] = v

            # Extract user_ids before building model input
            user_ids = device_batch.get('user_id')
            if user_ids is not None:
                if isinstance(user_ids, torch.Tensor):
                    all_user_ids.extend(user_ids.cpu().numpy().tolist())
                else:
                    all_user_ids.extend(user_ids)

            # Build model input
            seq_domains = device_batch['_seq_domains']
            seq_data = {}
            seq_lens = {}
            seq_time_buckets = {}
            for domain in seq_domains:
                seq_data[domain] = device_batch[domain]
                seq_lens[domain] = device_batch[f'{domain}_len']
                B = device_batch[domain].shape[0]
                L = device_batch[domain].shape[2]
                seq_time_buckets[domain] = device_batch.get(
                    f'{domain}_time_bucket',
                    torch.zeros(B, L, dtype=torch.long, device=device))

            # 时间特征：跟训练保持一致 — 只加 seq per-position，sample-level hour 永远不传
            _use_time = train_config.get('use_time_features', False)
            if _use_time:
                seq_pos_hour = {d: device_batch[f'{d}_pos_hour']
                                for d in seq_domains if f'{d}_pos_hour' in device_batch} or None
                seq_pos_dow = {d: device_batch[f'{d}_pos_dow']
                               for d in seq_domains if f'{d}_pos_dow' in device_batch} or None
                seq_pos_tod = {d: device_batch[f'{d}_pos_tod']
                               for d in seq_domains if f'{d}_pos_tod' in device_batch} or None
            else:
                seq_pos_hour = seq_pos_dow = seq_pos_tod = None
            sample_hour = None  # 永远不传 sample-level hour
            model_input = ModelInput(
                user_int_feats=device_batch['user_int_feats'],
                item_int_feats=device_batch['item_int_feats'],
                user_dense_feats=device_batch['user_dense_feats'],
                item_dense_feats=device_batch['item_dense_feats'],
                seq_data=seq_data,
                seq_lens=seq_lens,
                seq_time_buckets=seq_time_buckets,
                hour_of_day=sample_hour,
                seq_pos_hour=seq_pos_hour,
                seq_pos_dow=seq_pos_dow,
                seq_pos_tod=seq_pos_tod,
            )

            logits, _ = model.predict(model_input)
            # bf16 → fp32 再算 sigmoid，避免概率精度丢失
            probs = torch.sigmoid(logits.squeeze(-1).float()).cpu().numpy()
            all_probs.extend(probs.tolist())

            # 第一个 batch 打一次 GPU/CPU 内存，方便诊断 OOM
            if not _logged_mem and device == 'cuda':
                logging.info(f"[batch 0] GPU allocated: "
                             f"{torch.cuda.memory_allocated() / 1024**3:.2f} GB, "
                             f"reserved: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
                try:
                    import psutil
                    logging.info(f"[batch 0] CPU RSS: "
                                 f"{psutil.Process().memory_info().rss / 1024**3:.2f} GB")
                except Exception:
                    pass
                _logged_mem = True

            # 每 50 个 batch 主动释放一次 cached 显存，缓解平台 oversubscribe
            if device == 'cuda' and (batch_idx + 1) % 50 == 0:
                torch.cuda.empty_cache()

    # Build predictions dict
    predictions = {}
    if all_user_ids:
        for uid, prob in zip(all_user_ids, all_probs):
            predictions[str(uid)] = float(prob)
    else:
        # If user_ids not in batch, use sequential indices
        for i, prob in enumerate(all_probs):
            predictions[str(i)] = float(prob)

    # Save predictions
    output = {"predictions": predictions}
    output_path = os.path.join(result_dir, 'predictions.json')
    with open(output_path, 'w') as f:
        json.dump(output, f)

    logging.info(f"Saved {len(predictions)} predictions to {output_path}")
    logging.info(f"Prediction stats: min={min(predictions.values()):.6f}, "
                 f"max={max(predictions.values()):.6f}, "
                 f"mean={np.mean(list(predictions.values())):.6f}")


if __name__ == '__main__':
    main()
