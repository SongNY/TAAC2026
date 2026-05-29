"""离线 RQ-Kmeans 语义 ID codebook 训练 + USER_CACHE_PATH 缓存（仿 0502 pretrain_w2v 模式）。

针对 domain_b (fid69, 143M vocab) 和 domain_c (fid47, 278M vocab) 这两个超高基数
叶子 ID 做 3 层残差 K-means 聚类，替代 DoubleHash 方案。

依据 memory/project_seq_fid_hierarchy.md 的实测分析：
  - domain_b: leaf=fid69，全部 11 个 sideinfo 100% 决定 leaf
  - domain_c: leaf=fid47，fid29 是严格父节点 (100% N:1)，含进 content；其余 100% 决定

超参数遵循 TIGER (NeurIPS 2023) / OneRec (Kuaishou 2025) 配置：
  num_levels=3, num_clusters=256 → 容量 256^3 = 16M unique ID

调用方式：
  1) train.py 内自动：pretrain_semantic_id_if_needed(data_dir) → 缓存命中跳过、缺啥跑啥
  2) 独立 CLI：python train_semantic_id.py --data_dir X --out_dir Y
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

# ============ 与 model.py 中的 LEAF_FID_PER_DOMAIN 保持同步 ============
# key 是 schema['seq'] 的 key（实际数据是 'seq_a' / 'seq_b' / ...）。
# column 名 = f"{prefix}_{fid}"，prefix 从 schema.json 的 cfg['prefix'] 读取
# （实际数据 prefix 形如 'domain_b_seq'）。
DOMAIN_CONFIG = {
    'seq_a': {
        'leaf_fid': 38,
        # ts=39 排除；其余 7 个 sideinfo 96-100% 被 leaf 决定（实测）
        'sideinfo_fids': [40, 41, 42, 43, 44, 45, 46],
    },
    'seq_b': {
        'leaf_fid': 69,
        # 11 个 sideinfo 全部 100% 被 leaf 决定（依据实测分析）
        'sideinfo_fids': [70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 88],
    },
    'seq_c': {
        'leaf_fid': 47,
        # fid29 是严格父节点必须放进 content；其余 8 个 sideinfo 100% 决定 leaf
        'sideinfo_fids': [29, 30, 31, 32, 33, 34, 35, 36, 37],
    },
    'seq_d': {
        'leaf_fid': 23,
        # ts=26 排除；sideinfo 依附较弱(56-94%)，codebook 质量可能略低于其他域
        'sideinfo_fids': [17, 18, 19, 20, 21, 22, 24, 25],
    },
}

# 按 TIGER 论文与 OneRec 默认配置
NUM_LEVELS = 3
NUM_CLUSTERS = 256


# ════════════════════════════════════════════════════════════════════
# 缓存路径管理（与 0502 pretrain_w2v 同款）
# ════════════════════════════════════════════════════════════════════

def get_cache_dir() -> Path:
    """USER_CACHE_PATH/semantic_id_codebooks，默认 /tmp/semantic_id_cache。"""
    cache = os.environ.get('USER_CACHE_PATH', '/tmp/semantic_id_cache')
    out = Path(cache) / 'semantic_id_codebooks'
    out.mkdir(parents=True, exist_ok=True)
    return out


def _codebook_path(out_dir: Path, domain: str) -> Path:
    return out_dir / f"{domain}_semantic_id.npz"


def _all_cached(out_dir: Path, domains) -> bool:
    return all(_codebook_path(out_dir, d).exists() for d in domains)


# ════════════════════════════════════════════════════════════════════
# 核心计算函数
# ════════════════════════════════════════════════════════════════════

def collect_leaf_to_content(parquet_files, domain, column_prefix):
    """扫训练 parquet，记录每个 leaf_id 首次出现时的 sideinfo。

    向量化版本：用 pyarrow ListArray.values.to_numpy() 把变长列表展平成单个 numpy
    array，避免 to_pylist() 创建大量 Python 对象。比朴素 for 循环快 10-50×。

    Args:
      parquet_files: 训练 parquet 文件列表
      domain: schema['seq'] 的 key（如 'seq_b'）
      column_prefix: 列名前缀（schema 的 cfg['prefix'], 形如 'domain_b_seq'）

    返回:
      leaves_arr: (N,) int64 — 全局唯一 leaf id
      contents_arr: (N, D) int32 — 对应 sideinfo 值（顺序与 leaves_arr 对齐）
    """
    cfg = DOMAIN_CONFIG[domain]
    leaf_fid = cfg['leaf_fid']
    sideinfo_fids = cfg['sideinfo_fids']
    leaf_col = f"{column_prefix}_{leaf_fid}"
    sideinfo_cols = [f"{column_prefix}_{f}" for f in sideinfo_fids]
    columns_needed = [leaf_col] + sideinfo_cols
    D = len(sideinfo_fids)

    seen_leaves: set = set()       # Python set，存 native int
    leaves_buf = []                # list of np.int64 arrays
    contents_buf = []              # list of (M, D) np.int32 arrays（省内存：所有 sideinfo 都在 int32 范围）

    for file_idx, path in enumerate(parquet_files):
        try:
            pf = pq.ParquetFile(path)
        except Exception as exc:
            logging.warning(f"Skip {path}: {exc}")
            continue
        for rg_idx in range(pf.num_row_groups):
            batch = pf.read_row_group(rg_idx, columns=columns_needed)

            # 把变长 ListArray 展平成扁平 numpy 数组（所有 row 的 timestep 拼接）
            try:
                leaf_flat = batch.column(leaf_col).combine_chunks().values.to_numpy(zero_copy_only=False)
                side_flats = [
                    batch.column(c).combine_chunks().values.to_numpy(zero_copy_only=False)
                    for c in sideinfo_cols
                ]
            except Exception as exc:
                logging.warning(f"Skip {path} rg{rg_idx}: {exc}")
                continue

            if leaf_flat.size == 0:
                continue
            # 假设所有 column 等长（同 row 的 sideinfo 跟 leaf 同 timestep 数）
            if any(s.shape != leaf_flat.shape for s in side_flats):
                logging.warning(
                    f"  [{domain}] file{file_idx} rg{rg_idx}: column lengths mismatch, skip"
                )
                continue

            # 过滤 padding (leaf=0)
            valid_mask = leaf_flat > 0
            if not valid_mask.any():
                continue
            leaves_v = leaf_flat[valid_mask]
            sides_v = np.stack(
                [s[valid_mask] for s in side_flats], axis=1
            )  # (M, D)

            # 找出本 batch 内每个 unique leaf 的首次出现位置
            unique_leaves, first_idx = np.unique(leaves_v, return_index=True)
            unique_contents = sides_v[first_idx]  # (U, D)

            # 过滤掉全局已见过的 leaf；用 .tolist() 一次性 numpy→Python 转换
            unique_leaves_pylist = unique_leaves.tolist()
            new_mask = np.fromiter(
                (l not in seen_leaves for l in unique_leaves_pylist),
                dtype=bool, count=len(unique_leaves_pylist),
            )
            if not new_mask.any():
                continue
            new_leaves = unique_leaves[new_mask]
            new_contents = unique_contents[new_mask]

            # 加进全局集合（tolist 批量转 Python int）
            seen_leaves.update(new_leaves.tolist())
            leaves_buf.append(new_leaves.astype(np.int64, copy=False))
            contents_buf.append(new_contents.astype(np.int32, copy=False))

        if (file_idx + 1) % 50 == 0:
            logging.info(
                f"  [{domain}] scanned {file_idx + 1}/{len(parquet_files)} files, "
                f"{len(seen_leaves)} unique leaves"
            )

    if not leaves_buf:
        logging.warning(f"  [{domain}] no valid leaves found")
        return np.array([], dtype=np.int64), np.zeros((0, D), dtype=np.int32)

    # 不构造 dict（80M+ entries × 11 维会占 8GB+ Python 对象内存）。
    # 直接 concat 成 numpy，下游 build_content_matrix 改成接受 (leaves, contents) 双 array。
    all_leaves = np.concatenate(leaves_buf)
    all_contents = np.concatenate(contents_buf, axis=0)
    del leaves_buf, contents_buf  # 主动释放 buffer 列表
    logging.info(
        f"  [{domain}] final: {len(all_leaves)} unique leaves "
        f"({all_leaves.nbytes / 1e6:.1f}MB leaves + "
        f"{all_contents.nbytes / 1e6:.1f}MB contents)"
    )
    return all_leaves, all_contents


def build_content_matrix(leaves, contents, sideinfo_fids):
    """(N,) leaves + (N, D) contents → 排序后的 (leaves, X_norm, col_mean, col_std)。

    log1p 压缩高基数 (fid29 max=8M vs fid32 max=6)，再列标准化让各 sideinfo 等权重。
    leaves 按 ID 升序排序（codes 同步重排），避免 SemanticIDEmbedding 里再 argsort 一次。
    """
    order = np.argsort(leaves)
    leaves = leaves[order]
    contents = contents[order]

    X = contents.astype(np.float32)
    X = np.sign(X) * np.log1p(np.abs(X))
    col_mean = X.mean(axis=0, keepdims=True).astype(np.float32)
    col_std = X.std(axis=0, keepdims=True).astype(np.float32) + 1e-6
    return leaves, (X - col_mean) / col_std, col_mean, col_std


def rq_kmeans(X, num_levels=NUM_LEVELS, num_clusters=NUM_CLUSTERS, seed=42):
    """残差 K-means：每层把当前残差聚成 K 簇。"""
    try:
        from sklearn.cluster import MiniBatchKMeans
    except ImportError:
        raise ImportError(
            "sklearn not installed. Run `pip install scikit-learn` before training."
        )
    codebooks = []
    codes = np.zeros((X.shape[0], num_levels), dtype=np.int32)
    residual = X.copy()
    init_err = np.linalg.norm(residual, axis=1).mean()
    logging.info(f"  initial avg ||X||: {init_err:.4f}")
    for level in range(num_levels):
        n_points = residual.shape[0]
        batch_size = max(num_clusters * 4, 10000)
        logging.info(
            f"  level {level + 1}/{num_levels}: K-means {n_points} pts → {num_clusters} clusters"
        )
        km = MiniBatchKMeans(
            n_clusters=num_clusters,
            batch_size=batch_size,
            random_state=seed + level,
            n_init=5,
            max_iter=200,
        )
        km.fit(residual)
        codes[:, level] = km.predict(residual)
        codebooks.append(km.cluster_centers_.astype(np.float32))
        residual = residual - km.cluster_centers_[codes[:, level]]
        err = np.linalg.norm(residual, axis=1).mean()
        n_used = len(np.unique(codes[:, level]))
        logging.info(
            f"    avg residual ||r||: {err:.4f}, codebook utilization: {n_used}/{num_clusters}"
        )
    return codebooks, codes


def run_one_domain(parquet_files, domain, column_prefix, out_path, num_clusters, num_levels, seed=42):
    """单个域端到端：扫数据 → 构造矩阵 → RQ-Kmeans → 写文件。"""
    cfg = DOMAIN_CONFIG[domain]
    logging.info(
        f"\n=== building semantic-id codebook for {domain} "
        f"(prefix={column_prefix}, leaf=fid{cfg['leaf_fid']}, "
        f"sideinfo={cfg['sideinfo_fids']}) ==="
    )
    leaves_raw, contents_raw = collect_leaf_to_content(parquet_files, domain, column_prefix)
    if leaves_raw.size == 0:
        logging.warning(f"  no leaves collected for {domain}, skip")
        return
    leaves, X, col_mean, col_std = build_content_matrix(
        leaves_raw, contents_raw, cfg['sideinfo_fids']
    )
    del leaves_raw, contents_raw  # 主动释放原始 buffer
    logging.info(f"  content matrix shape: {X.shape}, {X.nbytes / 1e6:.1f}MB")
    codebooks, codes = rq_kmeans(X, num_levels, num_clusters, seed=seed)
    del X  # K-means 已经吃完原 X，释放
    save_dict = {
        'leaves': leaves,
        'codes': codes,
        'col_mean': col_mean,
        'col_std': col_std,
        'sideinfo_fids': np.array(cfg['sideinfo_fids'], dtype=np.int32),
        'num_clusters': np.int32(num_clusters),
        'num_levels': np.int32(num_levels),
        'leaf_fid': np.int32(cfg['leaf_fid']),
    }
    for k, cb in enumerate(codebooks):
        save_dict[f'codebook_{k}'] = cb
    np.savez(out_path, **save_dict)
    logging.info(f"  saved: {out_path}")


# ════════════════════════════════════════════════════════════════════
# 主入口：从 train.py 调用
# ════════════════════════════════════════════════════════════════════

def pretrain_semantic_id_if_needed(
    data_dir: str,
    schema_path: str = None,
    domains=None,
    num_clusters: int = NUM_CLUSTERS,
    num_levels: int = NUM_LEVELS,
    out_dir=None,
) -> str:
    """检查 USER_CACHE_PATH 缓存，缺啥跑啥；返回 codebook 目录路径。

    train.py 在构建模型前调用一次即可。已缓存的域直接跳过；非平台测试场景设置
    USER_CACHE_PATH=/tmp/my_cache 控制路径。

    Args:
      data_dir: 训练数据目录（含 .parquet 和 schema.json）
      schema_path: 显式 schema 路径；不传则取 {data_dir}/schema.json
    """
    out_dir = Path(out_dir) if out_dir else get_cache_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    if domains is None:
        domains = list(DOMAIN_CONFIG.keys())

    missing = [d for d in domains if not _codebook_path(out_dir, d).exists()]
    if not missing:
        logging.info(
            f"All semantic ID codebooks already cached at {out_dir} "
            f"(domains={list(domains)})"
        )
        return str(out_dir)

    # 从 schema.json 读各 domain 的 column prefix
    if schema_path is None:
        schema_path = os.path.join(data_dir, 'schema.json')
    if not os.path.exists(schema_path):
        logging.warning(f"schema.json not found at {schema_path}, skip semantic ID training")
        return str(out_dir)
    with open(schema_path) as f:
        schema = json.load(f)
    seq_cfg = schema.get('seq', {})

    files = sorted(Path(data_dir).glob('*.parquet'))
    if not files:
        logging.warning(f"No parquet files found in {data_dir}, skip semantic ID training")
        return str(out_dir)

    logging.info(
        f"Building semantic ID codebooks for {missing} "
        f"(scanning {len(files)} files, cache→{out_dir})"
    )
    for domain in missing:
        if domain not in seq_cfg:
            logging.warning(f"  [{domain}] not found in schema['seq'] keys "
                            f"({list(seq_cfg.keys())}), skip")
            continue
        column_prefix = seq_cfg[domain].get('prefix')
        if not column_prefix:
            logging.warning(f"  [{domain}] no 'prefix' field in schema, skip")
            continue
        run_one_domain(
            files, domain, column_prefix, _codebook_path(out_dir, domain),
            num_clusters=num_clusters, num_levels=num_levels,
        )
    return str(out_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', required=True)
    parser.add_argument('--schema_path', default=None,
                        help='默认 {data_dir}/schema.json')
    parser.add_argument('--out_dir', default=None,
                        help='默认 USER_CACHE_PATH/semantic_id_codebooks')
    parser.add_argument('--domains', nargs='+', default=None)
    parser.add_argument('--num_clusters', type=int, default=NUM_CLUSTERS)
    parser.add_argument('--num_levels', type=int, default=NUM_LEVELS)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        stream=sys.stdout,
    )
    pretrain_semantic_id_if_needed(
        data_dir=args.data_dir,
        schema_path=args.schema_path,
        out_dir=args.out_dir,
        domains=args.domains,
        num_clusters=args.num_clusters,
        num_levels=args.num_levels,
    )


if __name__ == '__main__':
    main()
