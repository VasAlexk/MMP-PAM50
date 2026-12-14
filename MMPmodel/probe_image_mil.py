"""
probe_image_mil.py
Standalone diagnostic — trains a DEDICATED, image-only classifier directly
on the raw UNI tile embeddings, bypassing the full multimodal model
entirely (no genomics/clinical, no fusion, no modality dropout, no
competition for gradient with other modalities).

Question: 
diagnose_image_embeddings.py found a ~0.47 macro-F1 ceiling using a plain
linear probe on MEAN-POOLED tile embeddings (tumor + stroma + necrosis +
artifact tiles all averaged together). Does a proper attention-based MIL
pooling — trained to convergence with full dedicated capacity — raise that
ceiling by learning to weight diagnostically relevant tiles higher than
background/artifact tiles?

This script trains the SAME AttentionPooling architecture used inside
model.py's ImageEncoder, but as a standalone single-modality classifier
(no fusion, no other modalities), so any gain here isolates the value of
attention-MIL pooling itself, independent of the multimodal-training
interference we already ruled in/out elsewhere.

Usage
-----
    python probe_image_mil.py --splits data/splits_v5 --pooling attention
    python probe_image_mil.py --splits data/splits_v5 --pooling mean
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from dataset import MultimodalDataset, collate_fn, load_split
from pipeline_config import PAM50_CLASSES, require_split_files
from training import compute_class_weights, set_seed


def _image_present(samples: list[dict]) -> list[dict]:
    """modality_mask layout is (genomics, image, clinical) — index 1 = image."""
    return [s for s in samples if bool(s["modality_mask"][1])]


def stratified_subsample(samples: list[dict], frac: float, seed: int) -> list[dict]:
    if frac >= 1.0:
        return samples
    rng = np.random.default_rng(seed)
    by_label: dict[int, list[dict]] = {}
    for s in samples:
        by_label.setdefault(int(s["label"]), []).append(s)

    kept: list[dict] = []
    for label, group in by_label.items():
        order   = rng.permutation(len(group))
        n_keep  = max(1, int(round(frac * len(group))))
        kept.extend(group[i] for i in order[:n_keep])
    return kept


class AttentionPooling(nn.Module):
    """Identical architecture to model.py's AttentionPooling."""

    def __init__(self, dim: int):
        super().__init__()
        hidden = max(dim // 2, 1)
        self.attn = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        logits = self.attn(x).squeeze(-1)
        if mask is not None:
            logits = logits.masked_fill(~mask.bool(), -1e4)
        weights = torch.softmax(logits, dim=1)
        if mask is not None:
            weights = weights * mask.float()
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return (weights.unsqueeze(-1) * x).sum(dim=1)


def masked_mean(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return x.mean(dim=1)
    w = mask.float().unsqueeze(-1)
    return (x * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)


class ImageOnlyClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int,
                 pooling: str, dropout: float = 0.3) -> None:
        super().__init__()
        assert pooling in {"mean", "attention"}
        self.pooling = pooling
        self.pool = AttentionPooling(input_dim) if pooling == "attention" else None
        self.encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if x.dim() == 3:
            pooled = self.pool(x, mask) if self.pooling == "attention" else masked_mean(x, mask)
        else:
            pooled = x
        return self.classifier(self.encoder(pooled))


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    preds: List[int] = []
    labels: List[int] = []
    for batch in loader:
        image = batch["image"].to(device)
        mask  = batch["image_tile_mask"]
        mask  = mask.to(device) if mask is not None else None
        logits = model(image, mask)
        preds.extend(logits.argmax(dim=-1).cpu().tolist())
        labels.extend(batch["label"].cpu().tolist())
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    return {"macro_f1": macro_f1, "preds": preds, "labels": labels}


def main() -> None:
    p = argparse.ArgumentParser(
        description="Dedicated image-only MIL classifier — isolates whether "
                     "attention pooling raises the raw-embedding ceiling above "
                     "the mean-pool linear probe's ~0.47 macro-F1."
    )
    p.add_argument("--splits",     type=Path, required=True)
    p.add_argument("--pooling",    choices=["mean", "attention"], default="attention")
    p.add_argument("--hidden_dim", type=int,   default=256)
    p.add_argument("--epochs",     type=int,   default=150)
    p.add_argument("--lr",         type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--dropout",    type=float, default=0.30)
    p.add_argument("--batch",      type=int,   default=32)
    p.add_argument("--patience",   type=int,   default=20)
    p.add_argument("--seed",       type=int,   default=0)

    p.add_argument("--patch_selection", action="store_true",
                    help="Keep only the dominant tissue-morphology cluster(s) "
                         "per patient (k-means on UNI tile embeddings) before "
                         "pooling — see dataset.select_dominant_clusters().")
    p.add_argument("--patch_k",         type=int,   default=10,
                    help="k-means clusters per patient (patch selection)")
    p.add_argument("--patch_keep_frac", type=float, default=0.5,
                    help="Keep the largest clusters until this fraction of "
                         "the patient's tiles is covered")
    p.add_argument("--patch_min_tiles", type=int,   default=20,
                    help="Patients at or below this tile count are kept unfiltered")
    p.add_argument("--patch_seed",      type=int,   default=42)
    args = p.parse_args()

    require_split_files(args.splits)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train = _image_present(load_split(args.splits, "train"))
    val   = _image_present(load_split(args.splits, "val"))
    test  = _image_present(load_split(args.splits, "test"))
    print(f"Image-present patients — train={len(train)}, val={len(val)}, test={len(test)}")

    patch_kwargs = dict(
        patch_selection=args.patch_selection,
        patch_k=args.patch_k,
        patch_keep_frac=args.patch_keep_frac,
        patch_min_tiles=args.patch_min_tiles,
        patch_seed=args.patch_seed,
    )
    if args.patch_selection:
        print(f"Patch selection: k={args.patch_k}, keep_frac={args.patch_keep_frac}, "
              f"min_tiles={args.patch_min_tiles}")

    train_ds = MultimodalDataset(train, augment=False, split="train", **patch_kwargs)
    val_ds   = MultimodalDataset(val,   augment=False, split="val",   **patch_kwargs)
    test_ds  = MultimodalDataset(test,  augment=False, split="test",  **patch_kwargs)

    if args.patch_selection:
        for name, ds in (("train", train_ds), ("val", val_ds), ("test", test_ds)):
            before = [s["image_features"].shape[0] for s in ds.samples if s["image_features"].ndim == 2]
            after  = [len(idx) for idx in ds._patch_idx.values()]
            if before:
                print(f"  {name}: avg tiles {sum(before)/len(before):.0f} -> "
                      f"{sum(after)/len(after):.0f} "
                      f"({100*sum(after)/sum(before):.1f}% kept)")

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                               num_workers=0, collate_fn=collate_fn)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch, shuffle=False,
                               num_workers=0, collate_fn=collate_fn)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch, shuffle=False,
                               num_workers=0, collate_fn=collate_fn)

    class_weights = torch.tensor(compute_class_weights(train, num_classes=len(PAM50_CLASSES)),
                                  dtype=torch.float32, device=device)
    print(f"Class weights: {class_weights.tolist()}")

    model = ImageOnlyClassifier(
        input_dim=train_ds.image_dim,
        hidden_dim=args.hidden_dim,
        num_classes=len(PAM50_CLASSES),
        pooling=args.pooling,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: pooling={args.pooling} | params={n_params:,}")

    loss_fn   = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_f1 = -1.0
    best_state  = None
    patience_ct = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            image = batch["image"].to(device)
            mask  = batch["image_tile_mask"]
            mask  = mask.to(device) if mask is not None else None
            label = batch["label"].to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(image, mask)
            loss   = loss_fn(logits, label)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())

        val_res = evaluate(model, val_loader, device)
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d}/{args.epochs} | train_loss={total_loss/len(train_loader):.4f} "
                  f"| val macro-F1={val_res['macro_f1']:.4f}")

        if val_res["macro_f1"] > best_val_f1:
            best_val_f1 = val_res["macro_f1"]
            best_state  = {k: v.clone() for k, v in model.state_dict().items()}
            patience_ct = 0
        else:
            patience_ct += 1
            if patience_ct >= args.patience:
                print(f"Early stopping at epoch {epoch} | best val macro-F1={best_val_f1:.4f}")
                break

    model.load_state_dict(best_state)
    test_res = evaluate(model, test_loader, device)

    print(f"\n=== Dedicated image-only classifier (pooling={args.pooling}) ===")
    print(f"  Best val macro-F1  : {best_val_f1:.4f}")
    print(f"  TEST macro-F1      : {test_res['macro_f1']:.4f}")
    print(classification_report(
        test_res["labels"], test_res["preds"], labels=list(range(len(PAM50_CLASSES))),
        target_names=PAM50_CLASSES, zero_division=0,
    ))
    print("  confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(test_res["labels"], test_res["preds"], labels=list(range(len(PAM50_CLASSES)))))

    print("\nReference points:")
    print("  Mean-pool linear probe ceiling (diagnose_image_embeddings.py): ~0.47")
    print("  Trained multimodal model's image branch (5-fold CV mean)     : ~0.37")


if __name__ == "__main__":
    main()
