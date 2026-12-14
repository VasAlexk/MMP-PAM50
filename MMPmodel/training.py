"""
Trainer for the TCGA-BRCA multimodal PAM50 classifier.

Leakage contract
* Splits are loaded from pre-saved pkl files; splitting never happens here.
* Class weights are computed from train_samples ONLY.
* The test split pkl is never loaded, opened, or referenced in this file.
* All dataset-derived statistics (class weights, feature dims) come from
  train_samples.
* Validation is used only for early stopping and checkpoint selection.

Prerequisites
Run prepare_splits.py before this script:

    python prepare_splits.py \\
        --pkl  data/processed/multimodal/multimodal_samples.pkl \\
        --out  data/splits

Usage
    python training.py \\
        --splits  data/splits \\
        --out     runs/exp01 \\
        --epochs  50 \\
        --batch   32 \\
        --lr      1e-4

Outputs written to --out/:
    checkpoints/checkpoint_best.pt
    checkpoints/checkpoint_latest.pt
    logs/train.log
    logs/history.json
    run_config.json          ← hyperparameters + split provenance
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import ReduceLROnPlateau, _LRScheduler
from torch.utils.data import DataLoader

from dataset import (
    MultimodalDataset,
    collate_fn,
    load_all_splits,
    make_weighted_sampler,
)

from model import ModelConfig, MultimodalClassifier, MultimodalLoss
from pipeline_config import (
    NUM_CLASSES,
    PAM50_CLASSES,
    SPLIT_META,
    TRAIN_SEED,
    require_split_files,
    require_scaler_files,
)



# Reproducibility
def plot_confusion_matrix(
    cm: np.ndarray,
    title: str,
    out_path: str,
    accuracy: float,
    macro_f1: float,
    weighted_f1: float,
) -> None:
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    n = len(PAM50_CLASSES)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(PAM50_CLASSES, fontsize=11)
    ax.set_yticklabels(PAM50_CLASSES, fontsize=11)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    for i, j in np.ndindex(n, n):
        color = "white" if cm_norm[i, j] > 0.5 else "black"
        ax.text(j, i, f"{cm[i, j]}\n({cm_norm[i, j]:.0%})",
                ha="center", va="center", fontsize=9, color=color)
    ax.set_title(
        f"{title}\nAcc={accuracy:.3f}  Macro-F1={macro_f1:.3f}  wF1={weighted_f1:.3f}",
        fontsize=13, pad=12,
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Confusion matrix saved → {out_path}")


def _save_all_training_plots(history: List[Dict], best_epoch: int, plots_dir: str) -> None:
    epochs      = [e["epoch"] for e in history]
    train_loss  = [e["train"]["loss"]        for e in history]
    val_loss    = [e["val"]["loss"]          for e in history]
    train_acc   = [e["train"]["accuracy"]    for e in history]
    val_acc     = [e["val"]["accuracy"]      for e in history]
    train_mf1   = [e["train"]["macro_f1"]    for e in history]
    val_mf1     = [e["val"]["macro_f1"]      for e in history]
    train_wf1   = [e["train"]["weighted_f1"] for e in history]
    val_wf1     = [e["val"]["weighted_f1"]   for e in history]

    def _vline(ax):
        ax.axvline(best_epoch, color="red", linestyle="--", linewidth=1,
                   label=f"Best epoch {best_epoch}")

    #Loss curve
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_loss, label="Train loss")
    ax.plot(epochs, val_loss,   label="Val loss")
    _vline(ax)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.set_title("Loss Curve"); ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "loss_curve.png"), dpi=150)
    plt.close(fig)

    #Accuracy curve
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_acc, label="Train acc")
    ax.plot(epochs, val_acc,   label="Val acc")
    _vline(ax)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy Curve"); ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "accuracy_curve.png"), dpi=150)
    plt.close(fig)

    # Macro-F1 curve 
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_mf1, label="Train macro-F1")
    ax.plot(epochs, val_mf1,   label="Val macro-F1")
    _vline(ax)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Macro F1")
    ax.set_title("Macro-F1 Curve"); ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "macro_f1_curve.png"), dpi=150)
    plt.close(fig)

    #  Weighted-F1 curve
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_wf1, label="Train weighted-F1")
    ax.plot(epochs, val_wf1,   label="Val weighted-F1")
    _vline(ax)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Weighted F1")
    ax.set_title("Weighted-F1 Curve"); ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "weighted_f1_curve.png"), dpi=150)
    plt.close(fig)

    #  Confusion matrices (best epoch) 
    best_entry = next(e for e in reversed(history) if e["epoch"] == best_epoch)
    for split_key, title in [("train", "Training Set"), ("val", "Validation Set")]:
        m = best_entry[split_key]
        if "confusion_matrix" not in m:
            continue
        plot_confusion_matrix(
            cm          = m["confusion_matrix"],
            title       = title,
            out_path    = os.path.join(plots_dir, f"confusion_matrix_{split_key}.png"),
            accuracy    = m["accuracy"],
            macro_f1    = m["macro_f1"],
            weighted_f1 = m["weighted_f1"],
        )

    print(f"All plots saved → {plots_dir}/")


def set_seed(seed: int = TRAIN_SEED) -> None:
   
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Deterministic CuDNN ops (slight speed cost, max reproducibility)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False



# Class weights  (train-only)
def compute_class_weights(
    train_samples: List[Dict],
    num_classes: int = NUM_CLASSES,
    max_weight_ratio: Optional[float] = None,
) -> List[float]:
    
    counts = np.zeros(num_classes, dtype=np.float64)
    for s in train_samples:
        counts[int(s["label"])] += 1
    counts  = np.maximum(counts, 1)
    weights = counts.sum() / (num_classes * counts)
    if max_weight_ratio is not None:
        weights = np.minimum(weights, weights.min() * max_weight_ratio)
    return (weights / weights.sum() * num_classes).tolist()



# Metrics
def compute_metrics(labels: List[int], preds: List[int]) -> Dict:
    cm = confusion_matrix(labels, preds, labels=list(range(len(PAM50_CLASSES))))
    return {
        "accuracy":         float(accuracy_score(labels, preds)),
        "macro_f1":         float(f1_score(labels, preds, average="macro",    zero_division=0)),
        "weighted_f1":      float(f1_score(labels, preds, average="weighted", zero_division=0)),
        "confusion_matrix": cm,
    }

# Optimizer
def get_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    """AdamW with weight-decay disabled for 1-D params (bias, LayerNorm)."""
    wd_params, nwd_params = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (nwd_params if p.dim() == 1 else wd_params).append(p)
    return torch.optim.AdamW(
        [
            {"params": wd_params,  "weight_decay": weight_decay},
            {"params": nwd_params, "weight_decay": 0.0},
        ],
        lr=lr, betas=(0.9, 0.999), eps=1e-8,
    )



# LR scheduler
class WarmupPolyLR(_LRScheduler):
    """Linear warmup followed by polynomial decay."""

    def __init__(
        self,
        optimizer,
        power:        float,
        max_iter:     int,
        warmup_iter:  int   = 500,
        warmup_ratio: float = 1e-3,
        last_epoch:   int   = -1,
    ):
        self.power        = power
        self.max_iter     = max(int(max_iter), 1)
        self.warmup_iter  = max(int(warmup_iter), 0)
        self.warmup_ratio = warmup_ratio
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        if self.warmup_iter > 0 and self.last_epoch < self.warmup_iter:
            alpha = self.last_epoch / max(self.warmup_iter, 1)
            ratio = self.warmup_ratio + (1.0 - self.warmup_ratio) * alpha
        else:
            real_iter     = max(self.last_epoch - self.warmup_iter, 0)
            real_max_iter = max(self.max_iter   - self.warmup_iter, 1)
            alpha = min(real_iter / real_max_iter, 1.0)
            ratio = (1.0 - alpha) ** self.power
        return [ratio * base for base in self.base_lrs]



# Trainer
class Trainer:
   
    def __init__(
        self,
        cfg:           ModelConfig,
        train_dataset: MultimodalDataset,
        val_dataset:   MultimodalDataset,
        device:        str = "cuda",
        out_dir:       str = "runs/exp01",
    ) -> None:
        # Guards 
        if train_dataset.split != "train":
            raise ValueError(
                f"Trainer received dataset with split='{train_dataset.split}'. "
                "Only the 'train' split may be passed as train_dataset."
            )
        if val_dataset.split != "val":
            raise ValueError(
                f"Trainer received dataset with split='{val_dataset.split}'. "
                "Only the 'val' split may be passed as val_dataset."
            )

        self.cfg    = cfg
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.amp_enabled        = bool(cfg.amp and self.device.type == "cuda")
        self.accumulation_steps = max(cfg.accumulation_steps, 1)

        self.checkpoint_dir = os.path.join(out_dir, "checkpoints")
        self.log_dir        = os.path.join(out_dir, "logs")
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.log_dir,        exist_ok=True)

        self._setup_logger()

        # Optional wandb
        self.wandb = None
        if cfg.use_wandb:
            try:
                import wandb                                        # type: ignore
                wandb.init(project="pam50-multimodal", config=asdict(cfg))
                self.wandb = wandb
            except ImportError:
                self.logger.warning("wandb not installed — skipping")

        #DataLoaders
        self.train_loader = DataLoader(
            train_dataset,
            batch_size  = cfg.batch_size,
            shuffle     = True,
            num_workers = cfg.num_workers,
            pin_memory  = (self.device.type == "cuda"),
            collate_fn  = collate_fn,
            drop_last   = False,
        )
        self.val_loader = DataLoader(
            val_dataset,
            batch_size  = cfg.batch_size,
            shuffle     = False,
            num_workers = cfg.num_workers,
            pin_memory  = (self.device.type == "cuda"),
            collate_fn  = collate_fn,
            drop_last   = False,
        )

        # Model + loss
        self.model   = MultimodalClassifier(cfg).to(self.device)
        self.loss_fn = MultimodalLoss(cfg).to(self.device)

        #  Optimizer + schedulers 
        self.optimizer = get_optimizer(self.model, cfg.lr, cfg.weight_decay)

        iters_per_epoch  = max(len(self.train_loader), 1)
        self.max_iters   = cfg.num_epochs * iters_per_epoch
        warmup_iters     = max(int(cfg.warmup_epochs * iters_per_epoch), 1)

        self.warmup_scheduler = WarmupPolyLR(
            self.optimizer,
            power        = cfg.scheduler_power,
            max_iter     = self.max_iters,
            warmup_iter  = warmup_iters,
            warmup_ratio = cfg.warmup_ratio,
        )
        self.plateau_scheduler = ReduceLROnPlateau(
            self.optimizer, mode="max", factor=0.5,
            patience=5, min_lr=1e-7,
        )
        self.scaler = GradScaler(enabled=self.amp_enabled)

        # State 
        self.best_val_macro_f1 = -1.0
        self.best_epoch        = -1
        self.patience_counter  = 0
        self.global_step       = 0
        self.history: List[Dict] = []

    # Logger 

    def _setup_logger(self) -> None:
        self.logger = logging.getLogger("trainer")
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            fh = logging.FileHandler(os.path.join(self.log_dir, "train.log"))
            fh.setFormatter(logging.Formatter(
                "%(asctime)s  %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
            ))
            self.logger.addHandler(fh)
            self.logger.addHandler(logging.StreamHandler())

    def _log(self, msg: str, metrics: Optional[Dict] = None) -> None:
        self.logger.info(msg)
        if metrics and self.wandb:
            self.wandb.log({**metrics, "global_step": self.global_step})

    # Batch helpers 

    def _to_device(self, batch: Dict) -> Dict:
        return {
            k: (v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in batch.items()
        }

    def _forward(self, batch: Dict):
        outputs = self.model(
            genomics        = batch["genomics"],
            image           = batch["image"],
            clinical        = batch["clinical"],
            modality_mask   = batch["modality_mask"],
            image_tile_mask = batch["image_tile_mask"],
        )
        losses = self.loss_fn(outputs, batch["label"])
        return outputs, losses

    def _current_lr(self) -> float:
        return float(np.mean([pg["lr"] for pg in self.optimizer.param_groups]))

    #  Train epoch

    def train_epoch(self, epoch: int) -> Dict:
        self.model.train()
        total_loss = total_cls = total_align = total_aux = 0.0
        all_preds: List[int] = []
        all_labels: List[int] = []
        start = time.time()

        self.optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(self.train_loader):
            batch     = self._to_device(batch)
            is_last   = (step + 1 == len(self.train_loader))
            do_update = ((step + 1) % self.accumulation_steps == 0) or is_last

            with autocast(enabled=self.amp_enabled):
                outputs, losses = self._forward(batch)
                scaled_loss = losses["total"] / self.accumulation_steps

            self.scaler.scale(scaled_loss).backward()

            if do_update:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.warmup_scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1

            total_loss  += float(losses["total"].item())
            total_cls   += float(losses["cls"].item())
            total_align += float(losses["align"].item())
            total_aux   += float(losses["aux"].item())
            preds = outputs["logits"].argmax(dim=-1).detach().cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(batch["label"].detach().cpu().numpy().tolist())

        n = max(len(self.train_loader), 1)
        metrics = compute_metrics(all_labels, all_preds)
        metrics.update({
            "loss":       total_loss  / n,
            "cls_loss":   total_cls   / n,
            "align_loss": total_align / n,
            "aux_loss":   total_aux   / n,
            "lr":         self._current_lr(),
            "time_sec":   time.time() - start,
        })
        return metrics

    # Val epoch  (no gradient, no weight update)

    @torch.no_grad()
    def val_epoch(self) -> Dict:
        self.model.eval()
        total_loss = total_cls = total_align = total_aux = 0.0
        all_preds: List[int] = []
        all_labels: List[int] = []

        for batch in self.val_loader:
            batch = self._to_device(batch)
            with autocast(enabled=self.amp_enabled):
                outputs, losses = self._forward(batch)

            total_loss  += float(losses["total"].item())
            total_cls   += float(losses["cls"].item())
            total_align += float(losses["align"].item())
            total_aux   += float(losses["aux"].item())
            preds = outputs["logits"].argmax(dim=-1).detach().cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(batch["label"].detach().cpu().numpy().tolist())

        n = max(len(self.val_loader), 1)
        metrics = compute_metrics(all_labels, all_preds)
        metrics.update({
            "loss":       total_loss  / n,
            "cls_loss":   total_cls   / n,
            "align_loss": total_align / n,
            "aux_loss":   total_aux   / n,
            "lr":         self._current_lr(),
        })
        return metrics

    # Checkpoint 

    def save_checkpoint(self, epoch: int, val_metrics: Dict, tag: str) -> None:
        path = os.path.join(self.checkpoint_dir, f"checkpoint_{tag}.pt")
        torch.save({
            "epoch":                   epoch,
            "global_step":             self.global_step,
            "model_state":             self.model.state_dict(),
            "optimizer_state":         self.optimizer.state_dict(),
            "warmup_scheduler_state":  self.warmup_scheduler.state_dict(),
            "plateau_scheduler_state": self.plateau_scheduler.state_dict(),
            "val_metrics":             val_metrics,
            "cfg":                     asdict(self.cfg),
            # Provenance — links this checkpoint to its split
            "split_seed":              self.cfg.__dict__.get("split_seed", None),
        }, path)

    def load_checkpoint(self, path: str) -> Dict:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.warmup_scheduler.load_state_dict(ckpt["warmup_scheduler_state"])
        self.plateau_scheduler.load_state_dict(ckpt["plateau_scheduler_state"])
        self.global_step = ckpt.get("global_step", 0)
        return ckpt

    # Main loop

    def train(self) -> List[Dict]:
        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self._log(
            f"Training on {self.device} | AMP={self.amp_enabled} | "
            f"accum={self.accumulation_steps} | params={n_params:,}"
        )
        self._log(
            "NOTE: validation macro-F1 is used for model selection only. "
            "Report test-set results from testing.py as final performance."
        )

        for epoch in range(1, self.cfg.num_epochs + 1):
            train_m = self.train_epoch(epoch)
            val_m   = self.val_epoch()

            self.plateau_scheduler.step(val_m["macro_f1"])

            self._log(
                f"Epoch {epoch:03d}/{self.cfg.num_epochs} | "
                f"lr={train_m['lr']:.2e} | "
                f"train loss={train_m['loss']:.4f} "
                f"cls={train_m['cls_loss']:.4f} "
                f"align={train_m['align_loss']:.4f} "
                f"aux={train_m['aux_loss']:.4f} "
                f"acc={train_m['accuracy']:.4f} "
                f"mF1={train_m['macro_f1']:.4f} | "
                f"val loss={val_m['loss']:.4f} "
                f"cls={val_m['cls_loss']:.4f} "
                f"align={val_m['align_loss']:.4f} "
                f"aux={val_m['aux_loss']:.4f} "
                f"acc={val_m['accuracy']:.4f} "
                f"mF1={val_m['macro_f1']:.4f} "
                f"wF1={val_m['weighted_f1']:.4f}",
                metrics={
                    **{f"train/{k}": v for k, v in train_m.items()},
                    **{f"val/{k}":   v for k, v in val_m.items()},
                    "epoch": epoch,
                },
            )

            self.history.append({"epoch": epoch, "train": train_m, "val": val_m})

            if val_m["macro_f1"] > self.best_val_macro_f1:
                self.best_val_macro_f1 = val_m["macro_f1"]
                self.best_epoch        = epoch
                self.patience_counter  = 0
                self.save_checkpoint(epoch, val_m, tag="best")
                self._log(f"  ↑ New best val macro-F1={self.best_val_macro_f1:.4f}")
            else:
                self.patience_counter += 1

            self.save_checkpoint(epoch, val_m, tag="latest")

            with open(os.path.join(self.log_dir, "history.json"), "w") as f:
                json.dump(self.history, f, indent=2, default=str)

            if self.patience_counter >= self.cfg.early_stopping_patience:
                self._log(
                    f"Early stopping at epoch {epoch} | "
                    f"best val macro-F1={self.best_val_macro_f1:.4f} "
                    f"at epoch {self.best_epoch}"
                )
                break

        self._log(
            f"Training complete | best epoch={self.best_epoch} | "
            f"best val macro-F1={self.best_val_macro_f1:.4f}"
        )

        # All plots 
        plots_dir = os.path.join(self.checkpoint_dir.replace("checkpoints", "plots"))
        os.makedirs(plots_dir, exist_ok=True)
        _save_all_training_plots(self.history, self.best_epoch, plots_dir)

        if self.wandb:
            self.wandb.finish()
        return self.history



# CLI
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train multimodal PAM50 classifier")
    p.add_argument("--splits",   type=Path, required=True,
                   help="Directory produced by prepare_splits.py")
    p.add_argument("--out",      type=str,  default="runs/exp01",
                   help="Output directory for checkpoints and logs")
    p.add_argument("--epochs",   type=int,  default=50)
    p.add_argument("--batch",    type=int,  default=32)
    p.add_argument("--lr",       type=float, default=1e-4)
    p.add_argument("--dropout",  type=float, default=0.30)
    p.add_argument("--workers",  type=int,  default=4)
    p.add_argument("--seed",     type=int,  default=TRAIN_SEED,
                   help="Training seed (weight init / augmentation). "
                        "Does NOT affect the split.")
    p.add_argument("--patience", type=int,  default=10,
                   help="Early stopping patience (epochs without val F1 improvement)")
    p.add_argument("--focal_gamma",      type=float, default=0.0,
                   help="Focal loss gamma (0 = standard CE, 2.0 recommended)")
    p.add_argument("--label_smoothing",  type=float, default=0.0,
                   help="Label smoothing epsilon (0.1 recommended)")
    p.add_argument("--modality_dropout_prob", type=float, default=0.30,
                   help="Probability of randomly masking a modality during training "
                        "(0.0 = no masking = pretrained baseline)")
    p.add_argument("--class_weight_max_ratio", type=float, default=None,
                   help="Cap the largest class weight to at most this multiple of "
                        "the smallest (softens rare-class dominance in the loss, "
                        "e.g. Her2 at 4-class). None = uncapped (default).")
    p.add_argument("--image_aggregation", choices=["attention", "mean"], default="attention",
                   help="How the image encoder pools tile tokens into a patient vector")
    p.add_argument("--tile_self_attn_layers", type=int, default=0,
                   help="Self-attention layers among tiles inside TileToFixedTokens, "
                        "applied before the perceiver cross-attention (TransMIL-style "
                        "instance correlation). 0 = disabled (original behaviour).")
    p.add_argument("--aux_loss_weight", type=float, default=0.0,
                   help="Weight of the per-modality auxiliary classification loss "
                        "(0 = disabled; each encoder gets no direct gradient to the "
                        "label outside the shared fusion loss)")
    p.add_argument("--genomics_dropout_prob", type=float, default=None,
                   help="Override --modality_dropout_prob for genomics specifically "
                        "(None = use --modality_dropout_prob for all modalities)")
    p.add_argument("--image_dropout_prob", type=float, default=None,
                   help="Override --modality_dropout_prob for image specifically")
    p.add_argument("--clinical_dropout_prob", type=float, default=None,
                   help="Override --modality_dropout_prob for clinical specifically")
    p.add_argument("--token_mlp_hidden_dim",  type=int,   default=512,
                   help="Hidden dim of the cross-attention Projector's project_mlp "
                        "(the main model uses projection_type='cross_attention' by "
                        "default). Lower it to shrink the Projector's parameter count.")
    p.add_argument("--no_amp",   action="store_true")
    p.add_argument("--wandb",    action="store_true")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    # Enforce split files exist 
    require_split_files(args.splits)
    require_scaler_files(args.splits)

    # Set training seed (NOT the split seed) 
    set_seed(args.seed)

    # Load train and val splits ONLY 
    # test split is intentionally NOT loaded here.
    train_s = load_all_splits(args.splits)[0]   # index 0 = train
    val_s   = load_all_splits(args.splits)[1]   # index 1 = val
    # test is index 2 — never unpacked in this file.

    print(f"Train: {len(train_s)} patients | Val: {len(val_s)} patients")
    print("(Test split is NOT loaded in training.py — use testing.py for final eval)")

    # Class weights from train only 
    class_weights = compute_class_weights(
        train_s, num_classes=NUM_CLASSES, max_weight_ratio=args.class_weight_max_ratio
    )
    print(f"Class weights (train-derived): {[f'{w:.3f}' for w in class_weights]}")

    # Datasets 
    train_ds = MultimodalDataset(train_s, augment=True,  split="train")
    val_ds   = MultimodalDataset(val_s,   augment=False, split="val")

    dims = train_ds.get_dims()
    print(f"Feature dims (from train): {dims}")

    # ModelConfig 
    cfg = ModelConfig(
        genomics_dim  = dims["genomics_dim"],
        clinical_dim  = dims["clinical_dim"],
        image_dim     = dims["image_dim"],
        num_classes   = dims["num_classes"],
        num_epochs    = args.epochs,
        batch_size    = args.batch,
        lr            = args.lr,
        dropout       = args.dropout,
        num_workers   = args.workers,
        amp                      = not args.no_amp,
        early_stopping_patience  = args.patience,
        focal_gamma              = args.focal_gamma,
        label_smoothing          = args.label_smoothing,
        modality_dropout_prob    = args.modality_dropout_prob,
        genomics_dropout_prob    = args.genomics_dropout_prob,
        image_dropout_prob       = args.image_dropout_prob,
        clinical_dropout_prob    = args.clinical_dropout_prob,
        image_aggregation        = args.image_aggregation,
        tile_self_attn_layers    = args.tile_self_attn_layers,
        aux_loss_weight          = args.aux_loss_weight,
        token_mlp_hidden_dim     = args.token_mlp_hidden_dim,
        class_weights            = class_weights,
        use_wandb     = args.wandb,
        log_dir       = os.path.join(args.out, "logs"),
    )

    # Save run config for provenance 
    os.makedirs(args.out, exist_ok=True)
    run_cfg = {
        "cfg":        asdict(cfg),
        "train_seed": args.seed,
        "splits_dir": str(args.splits),
        "split_meta": str(args.splits / SPLIT_META),
    }
    with open(os.path.join(args.out, "run_config.json"), "w") as f:
        json.dump(run_cfg, f, indent=2)

    # Train 
    trainer = Trainer(
        cfg           = cfg,
        train_dataset = train_ds,
        val_dataset   = val_ds,
        device        = "cuda",
        out_dir       = args.out,
    )
    trainer.train()


if __name__ == "__main__":
    main()
