"""
diagnostic_robustness.py
Standalone, read-only diagnostic. Does NOT modify testing.py / training.py
and does not write any checkpoints or prediction files.

Runs two checks on the held-out test split, on top of testing.py's existing
robustness_analysis() (imported unmodified):

  1. image-only macro-F1 vs. a majority-class baseline (chance floor that
     accounts for class imbalance). If image-only is at/below baseline, the
     image branch carries no signal and no fusion trick will fix it — look
     at extract_image_features.py (encoder choice, tile count, pooling)
     instead of the fusion architecture.

  2. Acceptance check: on the subset of test patients who have genomics
     present, the full model (each patient's real modality_mask) must score
     >= a forced genomics-only mask. If it doesn't, multimodal fusion is
     actively hurting the genomics signal — this is the number to chase,
     not overall accuracy.

Usage:
    python diagnostic_robustness.py \
        --splits data/processed/splits_v3 \
        --ckpt   runs/exp01/checkpoints/checkpoint_best.pt
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from dataset import MultimodalDataset, collate_fn, load_split
from model import ModelConfig, MultimodalClassifier
from pipeline_config import PAM50_CLASSES, require_split_files, require_scaler_files
from testing import robustness_analysis


def majority_baseline_macro_f1(labels: List[int], n_classes: int) -> float:
    """Macro-F1 of always predicting the single most frequent class in `labels`."""
    if not labels:
        return float("nan")
    counts   = np.bincount(labels, minlength=n_classes)
    majority = int(np.argmax(counts))
    preds    = [majority] * len(labels)
    return float(f1_score(labels, preds, average="macro", zero_division=0))


@torch.no_grad()
def genomics_subset_full_vs_genomics_only(
    model:  MultimodalClassifier,
    loader: DataLoader,
    device: torch.device,
    amp:    bool = True,
) -> Dict[str, float]:
    """
    Acceptance check: on patients with genomics present, compare the full
    model (real modality_mask) against a forced genomics-only mask.
    """
    model.eval()
    amp_enabled        = bool(amp and device.type == "cuda")
    genomics_only_mask = torch.tensor([1.0, 0.0, 0.0], device=device)

    full_preds: List[int] = []
    geno_preds: List[int] = []
    labels_out: List[int] = []

    for batch in loader:
        batch = {
            k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in batch.items()
        }
        has_genomics = batch["modality_mask"][:, 0] > 0
        if has_genomics.sum() == 0:
            continue

        ctx = (torch.cuda.amp.autocast(enabled=amp_enabled)
               if amp_enabled else nullcontext())

        with ctx:
            out_full = model(
                genomics        = batch["genomics"],
                image           = batch["image"],
                clinical        = batch["clinical"],
                modality_mask   = batch["modality_mask"],
                image_tile_mask = batch["image_tile_mask"],
            )
            B      = batch["label"].shape[0]
            forced = genomics_only_mask.unsqueeze(0).expand(B, -1)
            out_geno = model(
                genomics        = batch["genomics"],
                image           = batch["image"],
                clinical        = batch["clinical"],
                modality_mask   = forced,
                image_tile_mask = batch["image_tile_mask"],
            )

        sel = has_genomics
        full_preds.extend(out_full["logits"][sel].argmax(dim=-1).cpu().tolist())
        geno_preds.extend(out_geno["logits"][sel].argmax(dim=-1).cpu().tolist())
        labels_out.extend(batch["label"][sel].cpu().tolist())

    full_f1 = float(f1_score(labels_out, full_preds, average="macro", zero_division=0))
    geno_f1 = float(f1_score(labels_out, geno_preds, average="macro", zero_division=0))
    verdict = "PASS" if full_f1 >= geno_f1 else "FAIL"

    print(f"\nAcceptance check — genomics-present subset (N={len(labels_out)})")
    print(f"  full model (real mask) macro-F1  : {full_f1:.4f}")
    print(f"  genomics-only (forced) macro-F1  : {geno_f1:.4f}")
    print(f"  criterion (full >= genomics-only) : {verdict}")
    if verdict == "FAIL":
        print("  fusion is HURTING the genomics signal on this subset.")

    return {"full_f1": full_f1, "genomics_only_f1": geno_f1, "n": len(labels_out)}


def main() -> None:
    p = argparse.ArgumentParser(
        description="Read-only robustness diagnostic (no files written)."
    )
    p.add_argument("--splits", type=Path, required=True,
                   help="Directory produced by prepare_splits.py")
    p.add_argument("--ckpt",   type=str,  required=True,
                   help="Path to checkpoint_best.pt")
    p.add_argument("--batch",  type=int,  default=None,
                   help="Defaults to the checkpoint's own batch size")
    p.add_argument("--no_amp", action="store_true")
    args = p.parse_args()

    require_split_files(args.splits)
    require_scaler_files(args.splits)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp    = not args.no_amp

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg  = ModelConfig(**ckpt["cfg"])

    test_samples = load_split(args.splits, "test")
    print(f"Test split loaded: {len(test_samples)} patients")

    model = MultimodalClassifier(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])

    test_ds = MultimodalDataset(test_samples, augment=False, split="test")
    test_loader = DataLoader(
        test_ds,
        batch_size  = args.batch or cfg.batch_size,
        shuffle     = False,
        num_workers = cfg.num_workers,
        pin_memory  = (device.type == "cuda"),
        collate_fn  = collate_fn,
    )

    # 7-combo robustness (reuses testing.py's implementation, unmodified)
    robustness = robustness_analysis(model, test_loader, device, amp)

    # Chance floor: majority-class baseline over the full test set
    all_labels: List[int] = []
    for batch in test_loader:
        all_labels.extend(batch["label"].tolist())
    baseline_f1   = majority_baseline_macro_f1(all_labels, len(PAM50_CLASSES))
    image_only_f1 = robustness.get("image", float("nan"))

    print(f"\nMajority-class baseline macro-F1 (chance floor): {baseline_f1:.4f}")
    print(f"Image-only macro-F1                            : {image_only_f1:.4f}")
    if not np.isnan(image_only_f1):
        if image_only_f1 > baseline_f1:
            print("  → ABOVE baseline: image branch carries some signal")
        else:
            print("  → AT/BELOW baseline: image branch likely carries NO signal — "
                  "check extract_image_features.py (encoder, tile count, pooling) "
                  "before tuning fusion")

    # Acceptance check on genomics-present subset
    genomics_subset_full_vs_genomics_only(model, test_loader, device, amp)


if __name__ == "__main__":
    main()
