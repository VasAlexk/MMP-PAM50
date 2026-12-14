"""
analyze_image_aux.py
Standalone, read-only diagnostic — does NOT modify the pipeline.

Distinguishes two different numbers that both get reported as "image-only":

  1. testing.py's robustness_analysis() "image" combo — forces
     modality_mask=[0,1,0], but with projection_type="cross_attention" the
     fusion module still tries to RECONSTRUCT the missing genomics/clinical
     tokens from the image tokens before classifying. That reconstruction
     can inject noise unrelated to the actual image signal.

  2. aux_logits[:, 1] (the "image" auxiliary head added for aux_loss_weight
     training) — a single Linear layer on top of the image encoder's own
     projected vector, with NO fusion and NO cross-modality imputation.

Comparing the two isolates whether the fusion/imputation machinery itself
is hurting image-only inference, independent of how good the image encoder
has become.

Only meaningful on checkpoints trained with --aux_loss_weight > 0 — on an
aux_loss_weight=0 checkpoint the aux head was never supervised and this
will report near-chance numbers.

Usage:
    python analyze_image_aux.py \
        --splits data/splits_v5 \
        --ckpt   runs/exp_clinical_fix3_meanpool_aux/checkpoints/checkpoint_best.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

from dataset import MultimodalDataset, collate_fn, load_split
from model import ModelConfig, MultimodalClassifier
from pipeline_config import PAM50_CLASSES, require_scaler_files, require_split_files


class ImageOnlyDataset(Dataset):
    """Wraps a MultimodalDataset and forces modality_mask to image-only."""

    def __init__(self, base: MultimodalDataset) -> None:
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict:
        item = dict(self.base[idx])
        forced = torch.tensor([0.0, 1.0, 0.0])
        item["modality_mask"] = forced * item["modality_mask"]
        return item


def report(name: str, labels: list[int], preds: list[int]) -> None:
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    print(f"\n--- {name} ---")
    print(f"  macro-F1: {macro_f1:.4f}")
    print(classification_report(
        labels, preds, labels=list(range(len(PAM50_CLASSES))),
        target_names=PAM50_CLASSES, zero_division=0,
    ))
    print("  confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(labels, preds, labels=list(range(len(PAM50_CLASSES)))))


def main() -> None:
    p = argparse.ArgumentParser(
        description="Compare fusion-pipeline image-only vs raw image-aux-head accuracy."
    )
    p.add_argument("--splits", type=Path, required=True)
    p.add_argument("--ckpt",   type=str,  required=True)
    p.add_argument("--batch",  type=int,  default=32)
    args = p.parse_args()

    require_split_files(args.splits)
    require_scaler_files(args.splits)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_samples  = load_split(args.splits, "test")
    image_present = [s for s in test_samples if bool(s["modality_mask"][1])]
    print(f"Test patients: {len(test_samples)} total, "
          f"{len(image_present)} image-present (used here)")

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg  = ModelConfig(**ckpt["cfg"])
    if cfg.aux_loss_weight <= 0.0:
        print("WARNING: checkpoint was trained with aux_loss_weight=0 — the aux "
              "head was never supervised; this diagnostic will be near-chance.")

    model = MultimodalClassifier(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    ds     = ImageOnlyDataset(MultimodalDataset(image_present, augment=False, split="test"))
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False,
                         num_workers=0, collate_fn=collate_fn)

    fused_preds: list[int] = []
    aux_preds:   list[int] = []
    labels:      list[int] = []

    with torch.no_grad():
        for batch in loader:
            batch = {
                k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                for k, v in batch.items()
            }
            out = model(
                genomics        = batch["genomics"],
                image           = batch["image"],
                clinical        = batch["clinical"],
                modality_mask   = batch["modality_mask"],
                image_tile_mask = batch["image_tile_mask"],
            )
            fused_preds.extend(out["logits"].argmax(dim=-1).cpu().tolist())
            aux_preds.extend(out["aux_logits"][:, 1].argmax(dim=-1).cpu().tolist())
            labels.extend(batch["label"].cpu().tolist())

    report("Fused model, forced image-only mask (= robustness_analysis 'image' combo)",
           labels, fused_preds)
    report("Image AUX head only (no fusion, no cross-modality imputation)",
           labels, aux_preds)


if __name__ == "__main__":
    main()
