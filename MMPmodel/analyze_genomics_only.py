"""
analyze_genomics_only.py
=========================
Diagnostic: per-class F1 / confusion matrix for the trained checkpoint when
forced to genomics-only at inference time on the TEST split.

testing.py's robustness_analysis() reports only the aggregate macro-F1 per
modality combination — this script reuses validation.py's evaluate() to get
the full per-class breakdown for the "genomics" combo specifically, so we
can see WHICH PAM50 classes are dragging genomics-only macro-F1 down
(e.g. rare classes like Her2 / Normal).

Only patients who actually have genomics (modality_mask[0] == 1) are kept —
forcing the mask to genomics-only for a patient with no genomics would just
evaluate on zero-filled noise.

Usage
-----
    python analyze_genomics_only.py \
        --splits data/splits_v5 \
        --ckpt   runs/exp01/checkpoints/checkpoint_best.pt \
        --out    runs/exp01/test_results
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from dataset import MultimodalDataset, collate_fn, load_split
from model import ModelConfig, MultimodalClassifier, MultimodalLoss
from pipeline_config import PAM50_CLASSES, require_scaler_files, require_split_files
from validation import _plot_confusion_matrix, evaluate


class GenomicsOnlyDataset(Dataset):
    """Wraps a MultimodalDataset and zeroes the image/clinical modality bits."""

    def __init__(self, base: MultimodalDataset) -> None:
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict:
        item = dict(self.base[idx])
        forced = torch.tensor([1.0, 0.0, 0.0])
        item["modality_mask"] = forced * item["modality_mask"]
        return item


def main() -> None:
    p = argparse.ArgumentParser(
        description="Per-class F1 / confusion matrix for genomics-only test inference."
    )
    p.add_argument("--splits", type=Path, required=True)
    p.add_argument("--ckpt",   type=str,  required=True)
    p.add_argument("--out",    type=str,  default="runs/exp01/test_results")
    p.add_argument("--batch",  type=int,  default=32)
    p.add_argument("--no_amp", action="store_true")
    args = p.parse_args()

    require_split_files(args.splits)
    require_scaler_files(args.splits)
    os.makedirs(args.out, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_samples = load_split(args.splits, "test")
    genomics_present = [s for s in test_samples if bool(s["modality_mask"][0])]
    print(f"Test patients: {len(test_samples)} total, "
          f"{len(genomics_present)} genomics-present (used here)")

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg  = ModelConfig(**ckpt["cfg"])
    model = MultimodalClassifier(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    loss_fn = MultimodalLoss(cfg).to(device)

    base_ds = MultimodalDataset(genomics_present, augment=False, split="test")
    ds      = GenomicsOnlyDataset(base_ds)
    loader  = DataLoader(
        ds, batch_size=args.batch, shuffle=False, num_workers=0, collate_fn=collate_fn,
    )

    results = evaluate(
        model      = model,
        loader     = loader,
        device     = device,
        split_name = "test (genomics-only, forced mask)",
        loss_fn    = loss_fn,
        verbose    = True,
        amp        = not args.no_amp,
    )

    _plot_confusion_matrix(
        cm          = results["confusion_matrix"],
        title       = "Test Set — Genomics Only",
        out_path    = os.path.join(args.out, "confusion_matrix_test_genomics_only.png"),
        accuracy    = results["accuracy"],
        macro_f1    = results["macro_f1"],
        weighted_f1 = results["weighted_f1"],
    )

    summary = {
        "n_patients":       len(genomics_present),
        "accuracy":         results["accuracy"],
        "macro_f1":         results["macro_f1"],
        "weighted_f1":      results["weighted_f1"],
        "per_class_f1":     results["per_class_f1"],
        "confusion_matrix": results["confusion_matrix"].tolist(),
    }
    out_json = os.path.join(args.out, "genomics_only_per_class_metrics.json")
    with open(out_json, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Saved → {out_json}")


if __name__ == "__main__":
    main()
