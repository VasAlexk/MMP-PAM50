"""
testing.py
Final held-out test-set evaluation for the PAM50 multimodal classifier.

Leakage contract
Loads ONLY test_samples.pkl from the pre-saved splits directory.
No fitting, no scaling, no re-splitting occurs here.
The test set is accessed exactly once: when this script is run.
Training and validation data are never loaded.

Two modes
mode eval         (default)
    Runs evaluation on the held-out test split.
    Reports accuracy, macro-F1, weighted-F1, per-class F1, confusion
    matrix, and (optionally) robustness analysis across modality subsets.
    Exports per-sample predictions to test_predictions.csv.

mode full_cohort
    Runs inference over ALL patients in multimodal_samples.pkl
    (i.e., train + val + test).  DOES NOT compute or log performance
    metrics — because most samples were seen during training.
    Exports cohort_predictions.csv with patient_id and predicted class.
"""

from __future__ import annotations

import argparse
import csv
import os
import pickle
from contextlib import nullcontext
from itertools import product
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from dataset import MultimodalDataset, collate_fn, load_split, load_samples
from model import ModelConfig, MultimodalClassifier, MultimodalLoss
from pipeline_config import (
    PAM50_CLASSES,
    require_split_files,
    require_scaler_files,
)
from validation import evaluate



# Single-batch prediction helper  (deployment / API usage)
@torch.no_grad()
def predict_batch(
    model:           MultimodalClassifier,
    genomics:        torch.Tensor,
    image:           torch.Tensor,
    clinical:        torch.Tensor,
    modality_mask:   torch.Tensor,
    image_tile_mask: Optional[torch.Tensor],
    device:          torch.device,
    amp:             bool = True,
) -> Dict:
   
    model.eval()
    amp_enabled = bool(amp and device.type == "cuda")
    ctx = torch.cuda.amp.autocast(enabled=amp_enabled) if amp_enabled else nullcontext()

    genomics      = genomics.to(device)
    image         = image.to(device)
    clinical      = clinical.to(device)
    modality_mask = modality_mask.to(device)
    if image_tile_mask is not None:
        image_tile_mask = image_tile_mask.to(device)

    with ctx:
        outputs = model(
            genomics        = genomics,
            image           = image,
            clinical        = clinical,
            modality_mask   = modality_mask,
            image_tile_mask = image_tile_mask,
        )

    probs      = torch.softmax(outputs["logits"], dim=-1)
    pred_idx   = probs.argmax(dim=-1).cpu().numpy()
    confidence = probs.max(dim=-1).values.cpu().numpy()

    return {
        "pred_idx":      pred_idx,
        "pred_names":    [PAM50_CLASSES[int(i)] for i in pred_idx],
        "confidence":    confidence,
        "probabilities": probs.cpu().numpy(),
    }



# CSV export helpers
def export_evaluation_csv(
    predictions:   np.ndarray,
    labels:        np.ndarray,
    probabilities: np.ndarray,
    patient_ids:   Optional[List[str]],
    path:          str,
) -> None:
    
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        header = (
            ["sample_idx", "patient_id",
             "true_label", "true_name",
             "pred_label", "pred_name"]
            + [f"prob_{c}" for c in PAM50_CLASSES]
        )
        writer.writerow(header)
        for idx, (pred, label, prob) in enumerate(
                zip(predictions, labels, probabilities)):
            pid = patient_ids[idx] if patient_ids else ""
            writer.writerow([
                idx, pid,
                int(label), PAM50_CLASSES[int(label)],
                int(pred),  PAM50_CLASSES[int(pred)],
                *[f"{float(p):.6f}" for p in prob],
            ])
    print(f"Evaluation predictions exported → {path}")


def export_cohort_csv(
    predictions:   np.ndarray,
    probabilities: np.ndarray,
    patient_ids:   List[str],
    path:          str,
) -> None:
   
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["patient_id", "pred_label", "pred_name"]
            + [f"prob_{c}" for c in PAM50_CLASSES]
        )
        for pid, pred, prob in zip(patient_ids, predictions, probabilities):
            writer.writerow([
                pid,
                int(pred), PAM50_CLASSES[int(pred)],
                *[f"{float(p):.6f}" for p in prob],
            ])
    print(f"Full-cohort inference exported → {path}")


# Robustness analysis
@torch.no_grad()
def robustness_analysis(
    model:  MultimodalClassifier,
    loader: DataLoader,
    device: torch.device,
    amp:    bool = True,
) -> Dict[str, float]:
   
    model.eval()
    amp_enabled    = bool(amp and device.type == "cuda")
    modality_names = ["genomics", "image", "clinical"]
    masks          = [m for m in product([0, 1], repeat=3) if sum(m) > 0]

    # Cache all batches on CPU to avoid repeated device transfers
    cached = [dict(b) for b in loader]

    results: Dict[str, float] = {}

    for mask_tuple in masks:
        forced = torch.tensor(mask_tuple, dtype=torch.float32, device=device)
        all_preds:  List[int] = []
        all_labels: List[int] = []

        for batch in cached:
            batch = {
                k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                for k, v in batch.items()
            }
            B         = batch["label"].shape[0]
            eval_mask = forced.unsqueeze(0).expand(B, -1) * batch["modality_mask"]
            valid     = eval_mask.sum(dim=1) > 0
            if valid.sum() == 0:
                continue

            ctx = (torch.cuda.amp.autocast(enabled=amp_enabled)
                   if amp_enabled else nullcontext())
            with ctx:
                outputs = model(
                    genomics        = batch["genomics"][valid],
                    image           = batch["image"][valid],
                    clinical        = batch["clinical"][valid],
                    modality_mask   = eval_mask[valid],
                    image_tile_mask = (
                        batch["image_tile_mask"][valid]
                        if batch["image_tile_mask"] is not None else None
                    ),
                )

            preds  = outputs["logits"].argmax(dim=-1).cpu().numpy()
            labels = batch["label"][valid].cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())

        if len(all_labels) == 0:
            macro_f1 = float("nan")
        else:
            macro_f1 = float(f1_score(
                all_labels, all_preds, average="macro", zero_division=0
            ))

        label = "+".join(
            name for name, bit in zip(modality_names, mask_tuple) if bit
        )
        results[label] = macro_f1

    print("\nRobustness Analysis — Macro-F1 by available modalities")
    print(f"  {'Modalities':<30} {'Macro F1':>10}")
    print("  " + "-" * 44)
    for label, score in sorted(
        results.items(),
        key=lambda x: np.nan_to_num(x[1], nan=-1.0),
        reverse=True,
    ):
        shown = "nan" if np.isnan(score) else f"{score:.4f}"
        print(f"  {label:<30} {shown:>10}")
    print()

    return results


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
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Confusion matrix saved → {out_path}")


# Mode A — test-set evaluation
def run_eval_mode(
    cfg:            ModelConfig,
    splits_dir:     Path,
    ckpt_path:      str,
    out_dir:        str,
    device:         torch.device,
    export_csv:     bool = True,
    run_robustness: bool = True,
    amp:            bool = True,
) -> Dict:
    
    print("\n" + "=" * 64)
    print("MODE: EVALUATION (test split)")
    print("=" * 64)

    #Load test split 
    test_samples = load_split(splits_dir, "test")
    print(f"Test split loaded: {len(test_samples)} patients")
    print("(train / val splits are NOT loaded in testing.py)")

    #Load checkpoint 
    ckpt  = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = MultimodalClassifier(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    loss_fn = MultimodalLoss(cfg).to(device)

    val_f1 = ckpt["val_metrics"]["macro_f1"]
    print(f"Checkpoint: epoch {ckpt['epoch']} | val macro-F1={val_f1:.4f}")

    #DataLoader
    test_ds = MultimodalDataset(test_samples, augment=False, split="test")
    test_loader = DataLoader(
        test_ds,
        batch_size  = cfg.batch_size,
        shuffle     = False,
        num_workers = cfg.num_workers,
        pin_memory  = (device.type == "cuda"),
        collate_fn  = collate_fn,
    )

    #Evaluate
    results = evaluate(
        model      = model,
        loader     = test_loader,
        device     = device,
        split_name = "test",
        loss_fn    = loss_fn,
        verbose    = True,
        amp        = amp,
    )

    #Export predictions
    if export_csv:
        csv_path = os.path.join(out_dir, "test_predictions.csv")
        export_evaluation_csv(
            predictions   = results["predictions"],
            labels        = results["labels"],
            probabilities = results["probabilities"],
            patient_ids   = test_ds.patient_ids(),
            path          = csv_path,
        )

    #Confusion matrix plot 
    _plot_confusion_matrix(
        cm          = results["confusion_matrix"],
        title       = "Test Set",
        out_path    = os.path.join(out_dir, "confusion_matrix_test.png"),
        accuracy    = results["accuracy"],
        macro_f1    = results["macro_f1"],
        weighted_f1 = results["weighted_f1"],
    )

    #Robustness
    if run_robustness:
        results["robustness"] = robustness_analysis(model, test_loader, device, amp)

    return results


# Mode B — full-cohort inference  (NO performance metrics)
@torch.no_grad()
def run_full_cohort_inference(
    cfg:       ModelConfig,
    pkl_path:  Path,
    ckpt_path: str,
    out_dir:   str,
    device:    torch.device,
    amp:       bool = True,
) -> None:
    """
    Run inference over ALL patients in multimodal_samples.pkl.
    """
    print("\n" + "=" * 64)
    print("MODE: FULL-COHORT INFERENCE (no performance metrics)")
    print("=" * 64)
    print(
        "WARNING: This mode predicts on ALL patients including those used "
        "for training.  Output predictions MUST NOT be used to compute or "
        "report model performance."
    )

    # Load ALL patients 
    all_samples = load_samples(pkl_path)
    print(f"Loaded {len(all_samples)} patients from {pkl_path}")

    # Load checkpoint
    ckpt  = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = MultimodalClassifier(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    #DataLoader 
    ds = MultimodalDataset(all_samples, augment=False, split="unknown")
    loader = DataLoader(
        ds,
        batch_size  = cfg.batch_size,
        shuffle     = False,
        num_workers = cfg.num_workers,
        pin_memory  = (device.type == "cuda"),
        collate_fn  = collate_fn,
    )

    # Inference (no labels collected, no metrics computed) 
    amp_enabled = bool(amp and device.type == "cuda")
    ctx = torch.cuda.amp.autocast(enabled=amp_enabled) if amp_enabled else nullcontext()

    all_pids:  List[str]  = []
    all_preds: List[int]  = []
    all_probs: List[list] = []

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

        probs = torch.softmax(outputs["logits"], dim=-1)
        preds = outputs["logits"].argmax(dim=-1).cpu().numpy()

        all_pids.extend(batch["patient_id"])
        all_preds.extend(preds.tolist())
        all_probs.extend(probs.detach().cpu().numpy().tolist())

    #Export — no accuracy/F1 columns 
    csv_path = os.path.join(out_dir, "cohort_predictions.csv")
    export_cohort_csv(
        predictions   = np.asarray(all_preds),
        probabilities = np.asarray(all_probs),
        patient_ids   = all_pids,
        path          = csv_path,
    )
    print(f"Full-cohort inference complete — {len(all_pids)} patients.")
    print("No performance metrics were computed or logged.")


# CLI
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Final test-set evaluation or full-cohort inference."
    )
    p.add_argument("--splits",     type=Path, required=True,
                   help="Splits directory produced by prepare_splits.py")
    p.add_argument("--ckpt",       type=str,  required=True,
                   help="Path to checkpoint_best.pt")
    p.add_argument("--out",        type=str,  default="runs/exp01",
                   help="Output directory for CSV and robustness results")
    p.add_argument("--mode",       choices=["eval", "full_cohort"], default="eval",
                   help=(
                       "eval          → test-split evaluation with metrics\n"
                       "full_cohort   → inference on all patients, NO metrics"
                   ))
    p.add_argument("--pkl",        type=Path, default=None,
                   help="Path to multimodal_samples.pkl "
                        "(required for --mode full_cohort)")
    p.add_argument("--batch",      type=int, default=32)
    p.add_argument("--no_amp",     action="store_true")
    p.add_argument("--no_robust",  action="store_true",
                   help="Skip robustness analysis (eval mode only)")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    #Enforce split / scaler files exist
    require_split_files(args.splits)
    require_scaler_files(args.splits)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load config from checkpoint
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg  = ModelConfig(**ckpt["cfg"])

    os.makedirs(args.out, exist_ok=True)

    if args.mode == "eval":
        run_eval_mode(
            cfg            = cfg,
            splits_dir     = args.splits,
            ckpt_path      = args.ckpt,
            out_dir        = args.out,
            device         = device,
            export_csv     = True,
            run_robustness = not args.no_robust,
            amp            = not args.no_amp,
        )

    else:  # full_cohort
        if args.pkl is None:
            raise ValueError(
                "--pkl is required for --mode full_cohort. "
                "Provide the path to multimodal_samples.pkl."
            )
        run_full_cohort_inference(
            cfg       = cfg,
            pkl_path  = args.pkl,
            ckpt_path = args.ckpt,
            out_dir   = args.out,
            device    = device,
            amp       = not args.no_amp,
        )


if __name__ == "__main__":
    main()
