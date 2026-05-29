"""PCVRHyFormer pointwise trainer (binary-classification, AUC-monitored).

Despite the historical "Ranking" suffix in the class name, the training loop
uses pointwise BCE / Focal loss and evaluates Binary AUC + binary logloss.
"""

import os
import glob
import shutil
import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

from utils import sigmoid_focal_loss, EarlyStopping
from model import ModelInput


class PCVRHyFormerRankingTrainer:
    """PCVRHyFormer trainer for pointwise binary classification.

    Uses PCVR data layout:
    - user_int_feats, user_dense_feats
    - item_int_feats, item_dense_feats
    - seq_a, seq_b, seq_c, seq_d (each with *_len companion)
    - label (binary)

    Loss: BCEWithLogitsLoss or Focal Loss.
    Metrics: BinaryAUROC + binary logloss.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        valid_loader: DataLoader,
        lr: float,
        num_epochs: int,
        device: str,
        save_dir: str,
        early_stopping: EarlyStopping,
        loss_type: str = 'bce',
        focal_alpha: float = 0.1,
        focal_gamma: float = 2.0,
        sparse_lr: float = 0.05,
        sparse_weight_decay: float = 0.0,
        reinit_sparse_after_epoch: int = 1,
        reinit_cardinality_threshold: int = 0,
        ckpt_params: Optional[Dict[str, Any]] = None,
        writer: Optional[Any] = None,
        schema_path: Optional[str] = None,
        ns_groups_path: Optional[str] = None,
        eval_every_n_steps: int = 0,
        train_config: Optional[Dict[str, Any]] = None,
        use_amp: bool = True,
        # MLM 联合训练（默认关）
        aux_mlm_weight: float = 0.0,
        schema_raw: Optional[Dict[str, Any]] = None,
        label_smoothing: float = 0.0,
        # 时间特征总开关（默认关，sample-level + per-position 一起控制）
        use_time_features: bool = False,
        # epoch >= save_epoch_start 时无条件保存（不管 best），且禁用 early_stopping
        # 0 = 关闭（沿用旧行为：仅 best_model 保存）
        save_epoch_start: int = 0,
        # MLM warm-up 跳过开关：True = 直接用 floor 的 mask rate + aux_mlm_weight，
        # 不走 0.30→floor 的 mask rate 衰减 / 0.3→0.2→0.1 的 weight 衰减
        skip_mlm_warmup: bool = False,
    ) -> None:
        self.model: nn.Module = model
        self.train_loader: DataLoader = train_loader
        self.valid_loader: DataLoader = valid_loader
        self.writer = writer
        # schema_path is copied alongside every checkpoint so that infer.py can
        # rebuild the exact same feature schema the model was trained with.
        self.schema_path: Optional[str] = schema_path
        # ns_groups_path is optional; copied next to schema.json when provided
        # and points at an existing file. Keeping the JSON inside the ckpt dir
        # makes the checkpoint self-contained for evaluation environments that
        # do not ship ns_groups.json separately.
        self.ns_groups_path: Optional[str] = ns_groups_path

        # Dual optimizer: Adagrad for sparse Embeddings, AdamW for dense params.
        self.sparse_optimizer: Optional[torch.optim.Optimizer]
        if hasattr(model, 'get_sparse_params'):
            sparse_params = model.get_sparse_params()
            dense_params = model.get_dense_params()
            sparse_param_count = sum(p.numel() for p in sparse_params)
            dense_param_count = sum(p.numel() for p in dense_params)
            logging.info(f"Sparse params: {len(sparse_params)} tensors, {sparse_param_count:,} parameters (Adagrad lr={sparse_lr})")
            logging.info(f"Dense params: {len(dense_params)} tensors, {dense_param_count:,} parameters (AdamW lr={lr})")
            self.sparse_optimizer = torch.optim.Adagrad(
                sparse_params, lr=sparse_lr, weight_decay=sparse_weight_decay
            )
            self.dense_optimizer: torch.optim.Optimizer = torch.optim.AdamW(
                dense_params, lr=lr, betas=(0.9, 0.98)
            )
        else:
            self.sparse_optimizer = None
            self.dense_optimizer = torch.optim.AdamW(
                model.parameters(), lr=lr, betas=(0.9, 0.98)
            )

        self.num_epochs: int = num_epochs
        self.device: str = device
        self.save_dir: str = save_dir
        self.early_stopping: EarlyStopping = early_stopping
        self.loss_type: str = loss_type
        self.focal_alpha: float = focal_alpha
        self.focal_gamma: float = focal_gamma
        self.reinit_sparse_after_epoch: int = reinit_sparse_after_epoch
        self.reinit_cardinality_threshold: int = reinit_cardinality_threshold
        self.sparse_lr: float = sparse_lr
        self.sparse_weight_decay: float = sparse_weight_decay
        self.ckpt_params: Dict[str, Any] = ckpt_params or {}
        self.eval_every_n_steps: int = eval_every_n_steps
        self.train_config: Optional[Dict[str, Any]] = train_config

        # AMP (bf16 autocast, no GradScaler — bf16 has same exponent range as fp32)
        self.use_amp: bool = use_amp and device != 'cpu' and torch.cuda.is_available()
        self.amp_dtype = torch.bfloat16 if self.use_amp else torch.float32

        # Label smoothing
        self.label_smoothing: float = label_smoothing
        self.use_time_features: bool = use_time_features
        self.save_epoch_start: int = save_epoch_start
        self.skip_mlm_warmup: bool = skip_mlm_warmup

        # MLM joint auxiliary task
        self.aux_mlm_weight: float = aux_mlm_weight
        self._current_epoch: int = 1
        self._accum_count: int = 0
        # LR warmup state（线性 warmup over first 1 epoch；步数在 train() 里设）
        self._base_lr: float = lr
        self._warmup_steps: int = 0   # set in train() once len(train_loader) known
        # Aux loss weight linear decay 到 0：3 个 aux 都在 2 epoch 内 decay 到 0
        # decay_steps 在 train() 里设 = 2 * len(train_loader)
        self._aux_decay_steps: int = 0
        self._aux_decay_specs = {
            'f_mlm': (0.005, 0.0),   # (init, final)
            'v_mlm': (0.005, 0.0),
            't_nsp': (0.01, 0.0),
        }
        self.mlm_wrapper = None
        if aux_mlm_weight > 0 and schema_raw is not None:
            from pretrain_mlm import MLMWrapper
            # 初始 mask_prob 给 0.30，_train_step 第一步会立刻覆盖成 per-domain dict
            self.mlm_wrapper = MLMWrapper(model, schema_raw, mask_prob=0.30).to(device)
            mlm_head_params = [p for p in self.mlm_wrapper.parameters()
                               if p.data_ptr() not in {pp.data_ptr() for pp in model.parameters()}]
            if mlm_head_params:
                self.dense_optimizer.add_param_group({'params': mlm_head_params, 'lr': lr})
                logging.info(f"Auxiliary MLM enabled: weight={aux_mlm_weight}, "
                             f"head params: {sum(p.numel() for p in mlm_head_params):,}")
        elif aux_mlm_weight > 0:
            logging.warning("aux_mlm_weight > 0 but no schema_raw provided, MLM disabled")

        logging.info(f"PCVRHyFormerRankingTrainer loss_type={loss_type}, "
                     f"focal_alpha={focal_alpha}, focal_gamma={focal_gamma}, "
                     f"reinit_sparse_after_epoch={reinit_sparse_after_epoch}, "
                     f"use_amp={self.use_amp}, label_smoothing={label_smoothing}, "
                     f"aux_mlm_weight={aux_mlm_weight}")

    def _build_step_dir_name(self, global_step: int, is_best: bool = False) -> str:
        """Build a checkpoint sub-directory name such as
        ``global_step2500.layer=2.head=4.hidden=64[.best_model]``.
        """
        parts = [f"global_step{global_step}"]
        for key in ("layer", "head", "hidden"):
            if key in self.ckpt_params:
                parts.append(f"{key}={self.ckpt_params[key]}")
        name = ".".join(parts)
        if is_best:
            name += ".best_model"
        return name

    def _write_sidecar_files(self, ckpt_dir: str) -> None:
        """Write sidecar files next to a ``model.pt``.

        Currently persists up to three files, all overwritten on every call:

        - ``schema.json`` (copied from ``self.schema_path``): feature layout
          metadata needed to rebuild the Parquet dataset.
        - ``ns_groups.json`` (copied from ``self.ns_groups_path`` when set
          and the file exists): NS-token grouping used to construct the
          tokenizer. Making a per-ckpt copy lets evaluation environments
          consume the checkpoint without having to ship the original
          project-level ``ns_groups.json``.
        - ``train_config.json`` (serialized from ``self.train_config``):
          full set of training-time hyperparameters. When ``ns_groups.json``
          is copied into ``ckpt_dir``, the ``ns_groups_json`` field is
          rewritten to the bare filename so that ``infer.py`` resolves it
          against ``ckpt_dir`` rather than the original absolute path on
          the training machine.
        """
        os.makedirs(ckpt_dir, exist_ok=True)
        if self.schema_path and os.path.exists(self.schema_path):
            shutil.copy2(self.schema_path, ckpt_dir)

        ns_groups_copied = False
        if self.ns_groups_path and os.path.exists(self.ns_groups_path):
            shutil.copy2(self.ns_groups_path, ckpt_dir)
            ns_groups_copied = True

        # Bundle SemanticID codebooks into ckpt so inference (different
        # container, no shared USER_CACHE_PATH) can rebuild SemanticIDEmbedding
        # with the same codes — otherwise model falls back and state_dict load fails.
        try:
            from train_semantic_id import get_cache_dir as _sem_cache
            sem_dir = _sem_cache()
            if sem_dir.exists():
                for f in glob.glob(str(sem_dir / "*_semantic_id.npz")):
                    shutil.copy2(f, ckpt_dir)
                    logging.info(f"[ckpt] bundled SemanticID codebook: {os.path.basename(f)}")
        except Exception as exc:
            logging.warning(f"[ckpt] failed to bundle SemanticID codebooks: {exc}")

        if self.train_config:
            import json
            cfg_to_dump = self.train_config
            if ns_groups_copied:
                # Override the stored path to a filename relative to ckpt_dir;
                # infer.py already falls back to `<ckpt_dir>/<basename>` when
                # the recorded path is not absolute, which keeps the ckpt
                # portable across hosts.
                cfg_to_dump = dict(self.train_config)
                cfg_to_dump['ns_groups_json'] = os.path.basename(
                    self.ns_groups_path)
            with open(os.path.join(ckpt_dir, 'train_config.json'), 'w') as f:
                json.dump(cfg_to_dump, f, indent=2)

    def _save_step_checkpoint(
        self,
        global_step: int,
        is_best: bool = False,
        skip_model_file: bool = False,
    ) -> str:
        """Save ``model.pt`` plus sidecar files under a ``global_step`` sub-dir.

        Args:
            global_step: current global step used to name the directory.
            is_best: whether this is a new-best checkpoint.
            skip_model_file: if True, skip writing ``model.pt`` (because the
                caller, e.g. EarlyStopping, has already persisted it to the
                same path). Sidecar files are still (re)written.

        Returns:
            The absolute path of the checkpoint directory.
        """
        dir_name = self._build_step_dir_name(global_step, is_best=is_best)
        ckpt_dir = os.path.join(self.save_dir, dir_name)
        os.makedirs(ckpt_dir, exist_ok=True)
        if not skip_model_file:
            torch.save(self.model.state_dict(), os.path.join(ckpt_dir, "model.pt"))
        self._write_sidecar_files(ckpt_dir)
        logging.info(f"Saved checkpoint to {ckpt_dir}/model.pt")
        return ckpt_dir

    def _remove_old_best_dirs(self) -> None:
        """Delete stale ``*.best_model`` directories so that only the latest
        best checkpoint is kept on disk.
        """
        pattern = os.path.join(self.save_dir, "global_step*.best_model")
        for old_dir in glob.glob(pattern):
            shutil.rmtree(old_dir)
            logging.info(f"Removed old best_model dir: {old_dir}")

    def _batch_to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Move all tensors in ``batch`` to ``self.device`` (``non_blocking=True``,
        to cooperate with ``pin_memory``). Non-tensor values pass through.
        """
        device_batch: Dict[str, Any] = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                device_batch[k] = v.to(self.device, non_blocking=True)
            else:
                device_batch[k] = v
        return device_batch

    def _handle_validation_result(
        self,
        total_step: int,
        val_auc: float,
        val_logloss: float,
    ) -> None:
        """Persist a new-best checkpoint atomically.

        Flow (ordered to avoid leaving empty sidecar-only directories on disk):

        1. Decide whether ``val_auc`` is *likely* to beat the current best
           using the same threshold as ``EarlyStopping._is_not_improved``,
           so our pre-cleanup and EarlyStopping's internal save decision
           stay in sync.
        2. If unlikely, short-circuit: do nothing on disk. We must NOT
           touch ``self.early_stopping.checkpoint_path`` or call
           ``_write_sidecar_files`` because the target directory may not
           exist yet (sidecar-only dirs would otherwise be created here,
           producing checkpoints with missing ``model.pt``).
        3. If likely, point ``EarlyStopping`` at the canonical
           ``global_stepN.best_model/model.pt`` path, remove any stale
           ``*.best_model`` dirs, then run ``EarlyStopping`` (which writes
           ``model.pt`` when it actually confirms a new best).
        4. Only after ``EarlyStopping`` has confirmed a new best
           (``best_score != old_best``) do we write the sidecar files into
           the freshly-created directory; this is guarded so that a
           razor-close score that tripped ``is_likely_new_best`` but not
           ``EarlyStopping``'s own gate does not create a stray dir.
        """
        old_best = self.early_stopping.best_score
        is_likely_new_best = (
            old_best is None
            or val_auc > old_best + self.early_stopping.delta
        )
        if not is_likely_new_best:
            # No new best anticipated: leave disk untouched. The previous
            # best_model dir (with its model.pt + sidecars) remains valid.
            self.early_stopping(val_auc, self.model, {
                "best_val_AUC": val_auc,
                "best_val_logloss": val_logloss,
            })
            return

        # Point EarlyStopping at the canonical best-model location for this
        # step. Only done on the likely-new-best branch so that a skipped
        # save never leaks the unused path into EarlyStopping state.
        best_dir = os.path.join(
            self.save_dir,
            self._build_step_dir_name(total_step, is_best=True),
        )
        self.early_stopping.checkpoint_path = os.path.join(best_dir, "model.pt")

        # Remove stale best dirs first so EarlyStopping's write is the only
        # I/O needed when a new best is confirmed.
        self._remove_old_best_dirs()

        self.early_stopping(val_auc, self.model, {
            "best_val_AUC": val_auc,
            "best_val_logloss": val_logloss,
        })

        # Write sidecar files only when EarlyStopping actually confirmed a
        # new best and wrote model.pt. If the score tripped our heuristic
        # but EarlyStopping internally declined to save, skip to avoid
        # creating an empty (sidecar-only) checkpoint directory.
        if self.early_stopping.best_score != old_best and os.path.exists(
            self.early_stopping.checkpoint_path
        ):
            self._save_step_checkpoint(
                total_step, is_best=True, skip_model_file=True)

    def train(self) -> None:
        """Main training loop: iterates over epochs, performs step-level and
        epoch-level validation, triggers EarlyStopping and the periodic sparse
        re-initialization strategy.
        """
        print("Start training (PCVRHyFormer)")
        self.model.train()
        total_step = 0
        # LR warmup = 5% 的总训练 steps (= 0.05 × num_epochs × len(loader))
        total_steps = self.num_epochs * len(self.train_loader)
        self._warmup_steps = max(1, int(0.05 * total_steps))
        # Aux loss decay steps = 2 epoch
        self._aux_decay_steps = 2 * len(self.train_loader)
        decay_summary = ", ".join(
            f"{k}: {init}→{final}" for k, (init, final) in self._aux_decay_specs.items()
        )
        logging.info(
            f"LR linear warmup: 0 → {self._base_lr} over {self._warmup_steps} steps (5% of total); "
            f"Aux linear decay over {self._aux_decay_steps} steps (2 epoch): {decay_summary}"
        )

        for epoch in range(1, self.num_epochs + 1):
            self._current_epoch = epoch  # MLM weight schedule 用
            train_pbar = tqdm(enumerate(self.train_loader), total=len(self.train_loader),
                              dynamic_ncols=True)
            loss_sum = 0.0

            for step, batch in train_pbar:
                losses = self._train_step(batch)
                # losses 是 dict: {'total', 'bce', 'f_mlm', 'v_mlm', 't_nsp', 'lr'} (任意 aux 可缺)
                total_step += 1
                loss_sum += losses['total']

                if self.writer:
                    for k, v in losses.items():
                        self.writer.add_scalar(f'Loss/{k}', v, total_step)

                # pbar 显示总 loss 和各 aux 分量
                pbar_dict = {'loss': f"{losses['total']:.4f}", 'bce': f"{losses['bce']:.4f}"}
                for k in ('f_mlm', 'v_mlm', 't_nsp'):
                    if k in losses:
                        pbar_dict[k] = f"{losses[k]:.3f}"
                if 'lr' in losses:
                    pbar_dict['lr'] = f"{losses['lr']:.2e}"
                train_pbar.set_postfix(pbar_dict)

                # Step-level validation (only when eval_every_n_steps > 0).
                if self.eval_every_n_steps > 0 and total_step % self.eval_every_n_steps == 0:
                    logging.info(f"Evaluating at step {total_step}")
                    val_auc, val_logloss = self.evaluate(epoch=epoch)
                    self.model.train()
                    torch.cuda.empty_cache()

                    logging.info(f"Step {total_step} Validation | AUC: {val_auc}, LogLoss: {val_logloss}")

                    if self.writer:
                        self.writer.add_scalar('AUC/valid', val_auc, total_step)
                        self.writer.add_scalar('LogLoss/valid', val_logloss, total_step)

                    self._handle_validation_result(total_step, val_auc, val_logloss)

                    if self.early_stopping.early_stop:
                        logging.info(f"Early stopping at step {total_step}")
                        return

            logging.info(f"Epoch {epoch}, Average Loss: {loss_sum / len(self.train_loader)}")

            val_auc, val_logloss = self.evaluate(epoch=epoch)
            self.model.train()
            torch.cuda.empty_cache()

            logging.info(f"Epoch {epoch} Validation | AUC: {val_auc}, LogLoss: {val_logloss}")

            if self.writer:
                self.writer.add_scalar('AUC/valid', val_auc, total_step)
                self.writer.add_scalar('LogLoss/valid', val_logloss, total_step)

            self._handle_validation_result(total_step, val_auc, val_logloss)

            # save_epoch_start：达到该 epoch 后无条件保存（普通 global_step 命名，
            # 不带 .best_model 后缀，跟 best_model 保存路径并存）
            # 注意：early_stopping 仍然正常工作，触发就 break（即使后续 epoch_dump 没机会跑）
            if self.save_epoch_start > 0 and epoch >= self.save_epoch_start:
                ep_ckpt_dir = self._save_step_checkpoint(
                    total_step, is_best=False, skip_model_file=False)
                logging.info(f"[epoch_dump] epoch {epoch} saved to {ep_ckpt_dir}")

            if self.early_stopping.early_stop:
                logging.info(f"Early stopping at epoch {epoch}")
                break

            # After the configured epoch, reinitialize high-cardinality sparse
            # params (Embeddings) as a form of cold restart to reduce overfit.
            # Reference: KuaiShou Tech., "MultiEpoch: Reusing Training Data
            # for Click-Through Rate Prediction",
            # https://arxiv.org/pdf/2305.19531
            if epoch >= self.reinit_sparse_after_epoch and self.sparse_optimizer is not None:
                # Snapshot Adagrad state per parameter via data_ptr, so state
                # of low-cardinality embeddings can be preserved across rebuild.
                old_state: Dict[int, Any] = {}
                for group in self.sparse_optimizer.param_groups:
                    for p in group['params']:
                        if p.data_ptr() in self.sparse_optimizer.state:
                            old_state[p.data_ptr()] = self.sparse_optimizer.state[p]

                reinit_ptrs = self.model.reinit_high_cardinality_params(self.reinit_cardinality_threshold)
                sparse_params = self.model.get_sparse_params()
                self.sparse_optimizer = torch.optim.Adagrad(
                    sparse_params, lr=self.sparse_lr, weight_decay=self.sparse_weight_decay
                )
                # Restore optimizer state for low-cardinality embeddings only.
                restored = 0
                for p in sparse_params:
                    if p.data_ptr() not in reinit_ptrs and p.data_ptr() in old_state:
                        self.sparse_optimizer.state[p] = old_state[p.data_ptr()]
                        restored += 1
                logging.info(f"Rebuilt Adagrad optimizer after epoch {epoch}, "
                             f"restored optimizer state for {restored} low-cardinality params")

    def _make_model_input(self, device_batch: Dict[str, Any]) -> ModelInput:
        """Construct a ``ModelInput`` NamedTuple from a device_batch dict."""
        seq_domains = device_batch['_seq_domains']
        seq_data: Dict[str, torch.Tensor] = {}
        seq_lens: Dict[str, torch.Tensor] = {}
        seq_time_buckets: Dict[str, torch.Tensor] = {}
        for domain in seq_domains:
            seq_data[domain] = device_batch[domain]
            seq_lens[domain] = device_batch[f'{domain}_len']
            B = device_batch[domain].shape[0]
            L = device_batch[domain].shape[2]
            seq_time_buckets[domain] = device_batch.get(
                f'{domain}_time_bucket',
                torch.zeros(B, L, dtype=torch.long, device=self.device))
        # 时间特征：只加 seq per-position（每域一个 dict），sample-level hour 砍掉
        # （sample-level 训练 hour 1-24 全分布，test 只有 1-6 → 欠训练 → 拖累）
        if self.use_time_features:
            seq_pos_hour = {d: device_batch[f'{d}_pos_hour']
                            for d in seq_domains if f'{d}_pos_hour' in device_batch} or None
            seq_pos_dow = {d: device_batch[f'{d}_pos_dow']
                           for d in seq_domains if f'{d}_pos_dow' in device_batch} or None
            seq_pos_tod = {d: device_batch[f'{d}_pos_tod']
                           for d in seq_domains if f'{d}_pos_tod' in device_batch} or None
        else:
            seq_pos_hour = seq_pos_dow = seq_pos_tod = None
        sample_hour = None  # 永远不传 sample-level hour
        return ModelInput(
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

    def _train_step(self, batch: Dict[str, Any]) -> float:
        """Run a single training step and return the scalar loss value."""
        device_batch = self._batch_to_device(batch)
        label = device_batch['label'].float()
        if self.label_smoothing > 0:
            label = label * (1.0 - self.label_smoothing) + self.label_smoothing * 0.5

        self.dense_optimizer.zero_grad()
        if self.sparse_optimizer is not None:
            self.sparse_optimizer.zero_grad()

        # MLM masking: 在 model forward 之前对 seq 数据做 mask
        # 每域独立从 0.30 衰减到该域实测 unseen_token 比例（3 epoch 内完成）
        original_seq_data = None
        mask_flags = None
        if self.mlm_wrapper is not None and self.aux_mlm_weight > 0:
            _PER_DOMAIN_FLOOR = {
                'seq_a': 0.006,   # 实测 0.60% unseen
                'seq_b': 0.060,   # 实测 6.01%
                'seq_c': 0.085,   # 实测 8.57%
                'seq_d': 0.001,   # 实测 0.02%
            }
            if self.skip_mlm_warmup:
                # 直接用 floor，不走 0.30→floor 的衰减
                self.mlm_wrapper.mask_prob = dict(_PER_DOMAIN_FLOOR)
            else:
                steps_3ep = len(self.train_loader) * 3
                progress = min(1.0, self._accum_count / max(1, steps_3ep))
                start = 0.30
                self.mlm_wrapper.mask_prob = {
                    d: max(floor, start - (start - floor) * progress)
                    for d, floor in _PER_DOMAIN_FLOOR.items()
                }
            original_seq_data, mask_flags = self.mlm_wrapper.mask_seq_data(device_batch)

        model_input = self._make_model_input(device_batch)
        # Forward in bf16 autocast — backward gradients accumulate in fp32 master weights.
        with torch.amp.autocast('cuda', dtype=self.amp_dtype, enabled=self.use_amp):
            model_out = self.model(model_input)
            # 训练模式下 model 返回 (logits, extras)，否则只返回 logits
            if isinstance(model_out, tuple):
                logits, extras = model_out
                logits = logits.squeeze(-1)
            else:
                logits = model_out.squeeze(-1)
                extras = {}

            if self.loss_type == 'focal':
                bce_loss = sigmoid_focal_loss(logits, label, alpha=self.focal_alpha, gamma=self.focal_gamma)
            else:
                bce_loss = F.binary_cross_entropy_with_logits(logits, label)
            loss = bce_loss

            # TokenFormer 自带 aux losses（F-MLM / V-MLM / T-NSP）
            # 3 个都 linear decay 到 0 over 2 epoch（之后纯 BCE）
            tf_aux = extras.get('_aux_losses') if isinstance(extras, dict) else None
            aux_raw_for_log: Dict[str, float] = {}
            if tf_aux:
                # progress = min(1, accum/decay_steps)
                progress = (min(1.0, self._accum_count / self._aux_decay_steps)
                            if self._aux_decay_steps > 0 else 1.0)
                # 每个 aux 各自的 init → final 插值
                aux_weights: Dict[str, float] = {}
                for name, (w_init, w_final) in self._aux_decay_specs.items():
                    aux_weights[name] = w_init - (w_init - w_final) * progress
                for name, aux_loss in tf_aux.items():
                    w = aux_weights.get(name, 0.0)
                    loss = loss + w * aux_loss
                    aux_raw_for_log[name] = float(aux_loss.item())

            # MLM 联合训练 loss（用 model forward 留下的中间产物，不再额外前向）
            if (self.mlm_wrapper is not None and self.aux_mlm_weight > 0
                    and original_seq_data is not None):
                curr_seqs = extras.get('_curr_seqs')
                curr_masks = extras.get('_curr_masks')
                mlm_output = extras.get('_output')
                raw_parts = extras.get('_raw_parts')
                unk_masks_per_domain = extras.get('_unk_masks_per_domain', {})
                ns_unk_masks = extras.get('_ns_unk_masks', {})
                if curr_seqs is not None and mlm_output is not None:
                    mlm_loss = self.mlm_wrapper.compute_loss(
                        device_batch, curr_seqs, curr_masks, mlm_output,
                        original_seq_data, mask_flags,
                        unk_masks_per_domain=unk_masks_per_domain,
                        raw_parts=raw_parts,
                        ns_unk_masks=ns_unk_masks)
                    if self.skip_mlm_warmup:
                        # 直接用 aux_mlm_weight，不走 0.3→0.2→0.1 warm-up
                        mlm_w = self.aux_mlm_weight
                    else:
                        # 前 3 epoch MLM 权重高（让 emb 先学会通用表征），后期降到 aux_mlm_weight
                        _mlm_w_schedule = {1: 0.3, 2: 0.2, 3: 0.1}
                        mlm_w = _mlm_w_schedule.get(self._current_epoch, self.aux_mlm_weight)
                    loss = loss + mlm_w * mlm_loss
        loss.backward()
        # foreach=False: avoids a PyTorch _foreach_norm CUDA kernel bug observed
        # with certain tensor shapes in this project.
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0, foreach=False)

        # LR linear warmup（仅 dense_optimizer，sparse Adagrad 自适应）
        # warmup_step ratio = min(1.0, accum_count / warmup_steps)
        current_lr = self._base_lr
        if self._warmup_steps > 0:
            ratio = min(1.0, (self._accum_count + 1) / self._warmup_steps)
            current_lr = self._base_lr * ratio
            for pg in self.dense_optimizer.param_groups:
                pg['lr'] = current_lr

        self.dense_optimizer.step()
        if self.sparse_optimizer is not None:
            self.sparse_optimizer.step()

        self._accum_count += 1
        # 返回 dict: total + bce + 各 aux + lr
        out = {'total': float(loss.item()), 'bce': float(bce_loss.item()), 'lr': float(current_lr)}
        out.update(aux_raw_for_log)
        return out

    def evaluate(self, epoch: Optional[int] = None) -> Tuple[float, float]:
        """Run validation over ``self.valid_loader`` and return ``(AUC, logloss)``.

        NaN predictions (which can arise from exploding gradients) are filtered
        out before computing both metrics.
        """
        print("Start Evaluation (PCVRHyFormer) - validation")
        self.model.eval()
        if not epoch:
            epoch = -1

        pbar = tqdm(enumerate(self.valid_loader), total=len(self.valid_loader))

        all_logits_list = []
        all_labels_list = []

        with torch.no_grad(), torch.amp.autocast('cuda', dtype=self.amp_dtype, enabled=self.use_amp):
            for step, batch in pbar:
                logits, labels = self._evaluate_step(batch)
                all_logits_list.append(logits.detach().float().cpu())
                all_labels_list.append(labels.detach().cpu())

        all_logits = torch.cat(all_logits_list, dim=0)
        all_labels = torch.cat(all_labels_list, dim=0).long()

        # Binary AUC via sklearn.
        probs = torch.sigmoid(all_logits).numpy()
        labels_np = all_labels.numpy()

        # Filter NaN predictions (may appear if gradients explode).
        nan_mask = np.isnan(probs)
        if nan_mask.any():
            n_nan = int(nan_mask.sum())
            logging.warning(f"[Evaluate] {n_nan}/{len(probs)} predictions are NaN, filtering them out")
            valid_mask = ~nan_mask
            probs = probs[valid_mask]
            labels_np = labels_np[valid_mask]

        if len(probs) == 0 or len(np.unique(labels_np)) < 2:
            auc = 0.0
        else:
            auc = float(roc_auc_score(labels_np, probs))

        # Binary logloss (same NaN filtering).
        valid_logits = all_logits[~torch.isnan(all_logits)]
        valid_labels = all_labels[~torch.isnan(all_logits)]
        if len(valid_logits) > 0:
            logloss = F.binary_cross_entropy_with_logits(valid_logits, valid_labels.float()).item()
        else:
            logloss = float('inf')

        return auc, logloss

    def _evaluate_step(
        self, batch: Dict[str, Any]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run a single validation step and return ``(logits, labels)``."""
        device_batch = self._batch_to_device(batch)
        label = device_batch['label']

        model_input = self._make_model_input(device_batch)
        logits, _ = self.model.predict(model_input)  # (B, 1), (B, D)
        logits = logits.squeeze(-1)  # (B,)

        return logits, label
