"""
validation.py

Evaluation utilities for the TCGA-BRCA multimodal PAM50 classifier.

Used by training.py (val_epoch) and testing.py (final test evaluation).
Can also be run standalone to re-evaluate any saved checkpoint on the
val or test split — using only the pre-saved pkl files, never re-splitting.

Leakage contract
Loads splits from pre-saved pkl files.  Re-splitting is impossible.
No fitting of any transformer occurs here.
The evaluate() function is split-agnostic; callers control which
loader is passed, so it can be reused for both val and test.

"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader

from dataset import MultimodalDataset, collate_fn, load_split
from model import ModelConfig, MultimodalClassifier, MultimodalLoss
from pipeline_config import (
    PAM50_CLASSES,
    require_split_files,
    require_scaler_files,
)
# Core evaluate function
@torch.no_grad()
def evaluate(
    model:      MultimodalClassifier,
    loader:     DataLoader,
    device:     torch.device,
    split_name: str = "val",
    loss_fn:    Optional[MultimodalLoss] = None,
    verbose:    bool = True,
    amp:        bool = True,
) -> Dict:
  
    model.eval()
    amp_enabled = bool(amp and device.type == "cuda")
    ctx = torch.cuda.amp.autocast(enabled=amp_enabled) if amp_enabled else nullcontext()

    all_preds:  List[int]   = []
    all_labels: List[int]   = []
    all_probs:  List[list]  = []
    total_loss = total_cls = total_align = total_aux = 0.0
    n_batches  = 0

    for batch in loader:
        batch = {
            k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in batch.items()
        }
        with ctx:
            outputs = model(
                genomics        = batch["genomics"],
                image           = batch["image"],
                clinical        = batch["clinical"],
                modality_mask   = batch["modality_mask"],
                image_tile_mask = batch["image_tile_mask"],
            )
            if loss_fn is not None:
                losses = loss_fn(outputs, batch["label"])
                total_loss  += float(losses["total"].item())
                total_cls   += float(losses["cls"].item())
                total_align += float(losses["align"].item())
                total_aux   += float(losses["aux"].item())

        probs = torch.softmax(outputs["logits"], dim=-1)
        preds = outputs["logits"].argmax(dim=-1)

        all_preds.extend(preds.detach().cpu().numpy().tolist())
        all_labels.extend(batch["label"].detach().cpu().numpy().tolist())
        all_probs.extend(probs.detach().cpu().numpy().tolist())
        n_batches += 1

    all_preds  = np.asarray(all_preds)
    all_labels = np.asarray(all_labels)
    all_probs  = np.asarray(all_probs)

    labels_range = list(range(len(PAM50_CLASSES)))
    acc          = accuracy_score(all_labels, all_preds)
    macro_f1     = f1_score(all_labels, all_preds, average="macro",
                            labels=labels_range, zero_division=0)
    weighted_f1  = f1_score(all_labels, all_preds, average="weighted",
                            labels=labels_range, zero_division=0)
    per_class_f1 = f1_score(all_labels, all_preds, average=None,
                            labels=labels_range, zero_division=0)
    cm           = confusion_matrix(all_labels, all_preds, labels=labels_range)

    results: Dict = {
        "accuracy":         acc,
        "macro_f1":         macro_f1,
        "weighted_f1":      weighted_f1,
        "per_class_f1":     dict(zip(PAM50_CLASSES, per_class_f1.tolist())),
        "confusion_matrix": cm,
        "predictions":      all_preds,
        "labels":           all_labels,
        "probabilities":    all_probs,
    }

    if loss_fn is not None and n_batches > 0:
        results.update({
            "loss":       total_loss  / n_batches,
            "cls_loss":   total_cls   / n_batches,
            "align_loss": total_align / n_batches,
            "aux_loss":   total_aux   / n_batches,
        })

    if verbose:
        _print_results(split_name, results, per_class_f1)

    return results

# Pretty-printer
def _print_results(
    split_name:  str,
    results:     Dict,
    per_class_f1: np.ndarray,
) -> None:
    print(f"\n{'=' * 64}")
    print(f"  {split_name.upper()} RESULTS")
    print(f"{'=' * 64}")
    if "loss" in results:
        print(f"  Loss         : {results['loss']:.4f}")
        print(f"  CLS Loss     : {results['cls_loss']:.4f}")
        print(f"  Align Loss   : {results['align_loss']:.4f}")
        print(f"  Aux Loss     : {results['aux_loss']:.4f}")
    print(f"  Accuracy     : {results['accuracy']:.4f}")
    print(f"  Macro F1     : {results['macro_f1']:.4f}")
    if split_name == "val":
        print("  (Val macro-F1 is for model selection only — "
              "not reported as final performance)")
    print(f"  Weighted F1  : {results['weighted_f1']:.4f}")
    print("\n  Per-class F1:")
    for name, f1 in zip(PAM50_CLASSES, per_class_f1):
        print(f"    {name:<10}: {f1:.4f}")
    print("\n  Classification Report:")
    print(classification_report(
        results["labels"], results["predictions"],
        labels=list(range(len(PAM50_CLASSES))),
        target_names=PAM50_CLASSES,
        zero_division=0,
    ))
    print("  Confusion Matrix (rows=true, cols=pred):")
    print(results["confusion_matrix"])
    print(f"{'=' * 64}\n")


def _plot_confusion_matrix(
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
    import os
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Confusion matrix saved → {out_path}")



# Standalone CLI
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate a checkpoint on the val or test split "
                    "(loads pre-saved pkl — never re-splits)."
    )
    p.add_argument("--splits", type=Path, required=True,
                   help="Splits directory produced by prepare_splits.py")
    p.add_argument("--ckpt",   type=str, required=True,
                   help="Path to a checkpoint .pt file")
    p.add_argument("--split",  choices=["val", "test"], default="val",
                   help="Which split to evaluate on")
    p.add_argument("--batch",  type=int, default=32)
    p.add_argument("--no_amp", action="store_true")
    return p.parse_args()


def main() -> None:
    args   = _parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Enforce split files exist 
    require_split_files(args.splits)
    require_scaler_files(args.splits)

    # Load the requested split from its pkl file 
    samples = load_split(args.splits, args.split)
    print(f"Loaded {len(samples)} samples from '{args.split}' split "
          f"(pre-saved pkl — no re-splitting).")

    # Load config from checkpoint 
    ckpt = torch.load(args.ckpt, map_location=device)
    cfg  = ModelConfig(**ckpt["cfg"])

    # Build model 
    model   = MultimodalClassifier(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    loss_fn = MultimodalLoss(cfg).to(device)

    val_f1 = ckpt["val_metrics"]["macro_f1"]
    print(f"Checkpoint: epoch {ckpt['epoch']} | val macro-F1={val_f1:.4f}")

    # DataLoade
    ds     = MultimodalDataset(samples, augment=False, split=args.split)
    loader = DataLoader(
        ds,
        batch_size  = args.batch,
        shuffle     = False,
        num_workers = 0,
        collate_fn  = collate_fn,
    )

    #Evaluate 
    results = evaluate(
        model      = model,
        loader     = loader,
        device     = device,
        split_name = args.split,
        loss_fn    = loss_fn,
        verbose    = True,
        amp        = not args.no_amp,
    )

    # Confusion matrix plot
    titles = {"val": "Validation Set", "test": "Test Set"}
    _plot_confusion_matrix(
        cm          = results["confusion_matrix"],
        title       = titles[args.split],
        out_path    = f"confusion_matrix_{args.split}.png",
        accuracy    = results["accuracy"],
        macro_f1    = results["macro_f1"],
        weighted_f1 = results["weighted_f1"],
    )


if __name__ == "__main__":
    main()
