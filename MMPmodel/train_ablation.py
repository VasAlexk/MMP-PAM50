"""

Trains all 4 ablation variants and reports robustness results.

Variants (matching MMP paper Table 5):
  1. dropout        — Modality dropout only, no projection, no alignment loss
  2. dropout_lp     — Dropout + single linear projection (LP)
  3. dropout_lp_align — Dropout + LP + alignment loss
  4. mmp            — Full MMP: Dropout + cross-attention projection + alignment loss

Usage
    python train_ablation.py \
        --splits data/splits \
        --out    runs/ablation \
        --epochs 50 \
        --batch  32 \
        --lr     1e-4

    # Train only one variant:
    python train_ablation.py --splits data/splits --out runs/ablation --variant mmp
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import MultimodalDataset, collate_fn, load_all_splits, load_split
from model import ModelConfig, MultimodalClassifier, MultimodalLoss
from pipeline_config import NUM_CLASSES, PAM50_CLASSES, SPLIT_META, TRAIN_SEED, require_split_files, require_scaler_files
from training import (
    Trainer,
    compute_class_weights,
    set_seed,
)
from validation import evaluate


VARIANTS = {
    "dropout":          dict(projection_type="none",           use_align_loss=False),
    "dropout_lp":       dict(projection_type="linear",         use_align_loss=False),
    "dropout_lp_align": dict(projection_type="linear",         use_align_loss=True),
    "mmp":              dict(projection_type="cross_attention", use_align_loss=True),
}

VARIANT_LABELS = {
    "dropout":          "Dropout only",
    "dropout_lp":       "Dropout + LP",
    "dropout_lp_align": "Dropout + LP + Align",
    "mmp":              "MMP (Dropout + CA + Align)",
}


def run_robustness(
    model: MultimodalClassifier,
    splits_dir: Path,
    cfg: ModelConfig,
    device: torch.device,
    amp: bool,
) -> dict:
    
    test_samples = load_split(splits_dir, "test")
    loss_fn = MultimodalLoss(cfg).to(device)

    MODALITY_COMBOS = {
        "genomics+image+clinical": [1, 1, 1],
        "genomics+clinical":       [1, 0, 1],
        "genomics+image":          [1, 1, 0],
        "genomics":                [1, 0, 0],
        "image+clinical":          [0, 1, 1],
        "clinical":                [0, 0, 1],
        "image":                   [0, 1, 0],
    }

    results = {}
    for combo_name, mask_vals in MODALITY_COMBOS.items():
        forced_mask = torch.tensor(mask_vals, dtype=torch.float32)

        # Only keep patients who have at least one of the required modalities
        filtered = [
            s for s in test_samples
            if sum(int(s["modality_mask"][i]) * mask_vals[i] for i in range(3)) > 0
        ]
        if not filtered:
            results[combo_name] = float("nan")
            continue

        class ForcedMaskDataset(torch.utils.data.Dataset):
            def __init__(self, ds):
                self.ds = ds
            def __len__(self):
                return len(self.ds)
            def __getitem__(self, idx):
                item = self.ds[idx]
                item["modality_mask"] = forced_mask * item["modality_mask"]
                return item

        ds = MultimodalDataset(filtered, augment=False, split="test")
        masked_ds = ForcedMaskDataset(ds)
        loader = DataLoader(masked_ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=0, collate_fn=collate_fn)
        res = evaluate(model, loader, device, split_name=combo_name,
                       loss_fn=loss_fn, verbose=False, amp=amp)
        results[combo_name] = res["macro_f1"]

    return results


def train_variant(
    variant_name: str,
    splits_dir: Path,
    out_base: str,
    args: argparse.Namespace,
) -> dict:
    variant_cfg = VARIANTS[variant_name]
    out_dir = os.path.join(out_base, variant_name)
    print(f"\n{'='*64}")
    print(f"  Variant: {VARIANT_LABELS[variant_name]}")
    print(f"  Output:  {out_dir}")
    print(f"{'='*64}")

    set_seed(TRAIN_SEED)

    train_s, val_s, _ = load_all_splits(splits_dir)
    class_weights = compute_class_weights(
        train_s, num_classes=NUM_CLASSES, max_weight_ratio=args.class_weight_max_ratio
    )

    train_ds = MultimodalDataset(train_s, augment=True,  split="train")
    val_ds   = MultimodalDataset(val_s,   augment=False, split="val")
    dims = train_ds.get_dims()

    cfg = ModelConfig(
        genomics_dim     = dims["genomics_dim"],
        clinical_dim     = dims["clinical_dim"],
        image_dim        = dims["image_dim"],
        num_classes      = dims["num_classes"],
        num_epochs       = args.epochs,
        batch_size       = args.batch,
        lr               = args.lr,
        dropout          = args.dropout,
        num_workers      = args.workers,
        amp                      = not args.no_amp,
        class_weights            = class_weights,
        projection_type          = variant_cfg["projection_type"],
        use_align_loss           = variant_cfg["use_align_loss"],
        align_to_natural         = not args.legacy_align_target,
        focal_gamma              = args.focal_gamma,
        label_smoothing          = args.label_smoothing,
        modality_dropout_prob    = args.modality_dropout_prob,
        align_loss_weight        = args.align_loss_weight,
        image_aggregation        = args.image_aggregation,
        tile_self_attn_layers    = args.tile_self_attn_layers,
        aux_loss_weight          = args.aux_loss_weight,
        genomics_dropout_prob    = args.genomics_dropout_prob,
        image_dropout_prob       = args.image_dropout_prob,
        clinical_dropout_prob    = args.clinical_dropout_prob,
        token_mlp_hidden_dim     = args.token_mlp_hidden_dim,
        clinical_encoder_hidden_dim = args.clinical_encoder_hidden_dim,
    )

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "variant_config.json"), "w") as f:
        json.dump({"variant": variant_name, "label": VARIANT_LABELS[variant_name],
                   **variant_cfg, "cfg": asdict(cfg)}, f, indent=2)

    trainer = Trainer(
        cfg           = cfg,
        train_dataset = train_ds,
        val_dataset   = val_ds,
        device        = "cuda",
        out_dir       = out_dir,
    )
    trainer.train()

    #Robustness on test set 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = os.path.join(out_dir, "checkpoints", "checkpoint_best.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = MultimodalClassifier(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    robustness = run_robustness(model, splits_dir, cfg, device, amp=not args.no_amp)
    with open(os.path.join(out_dir, "robustness.json"), "w") as f:
        json.dump(robustness, f, indent=2)

    print(f"\nRobustness ({VARIANT_LABELS[variant_name]}):")
    for combo, f1 in robustness.items():
        print(f"  {combo:<30} {f1:.4f}")

    return {"variant": variant_name, "label": VARIANT_LABELS[variant_name],
            "best_val_f1": trainer.best_val_macro_f1, "robustness": robustness}


def print_summary(all_results: list) -> None:
    combos = list(all_results[0]["robustness"].keys())
    header = f"{'Variant':<30}" + "".join(f"{c[:12]:>14}" for c in combos)
    print(f"\n{'='*64}")
    print("  ABLATION SUMMARY — Test Macro-F1 by Modality Combination")
    print(f"{'='*64}")
    print(header)
    print("-" * len(header))
    for r in all_results:
        row = f"{r['label']:<30}" + "".join(f"{r['robustness'][c]:>14.4f}" for c in combos)
        print(row)
    print(f"{'='*64}\n")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ablation study for MMP variants")
    p.add_argument("--splits",   type=Path, required=True)
    p.add_argument("--out",      type=str,  default="runs/ablation")
    p.add_argument("--variant",  choices=list(VARIANTS.keys()), default=None,
                   help="Train only one variant (default: all 4)")
    p.add_argument("--epochs",   type=int,  default=50)
    p.add_argument("--batch",    type=int,  default=32)
    p.add_argument("--lr",       type=float, default=1e-4)
    p.add_argument("--dropout",  type=float, default=0.30)
    p.add_argument("--workers",  type=int,  default=4)
    p.add_argument("--no_amp",   action="store_true")
    p.add_argument("--focal_gamma",           type=float, default=0.0,
                   help="Focal loss gamma (0=CE, 2.0 recommended)")
    p.add_argument("--label_smoothing",       type=float, default=0.0,
                   help="Label smoothing epsilon (0.1 recommended)")
    p.add_argument("--image_aggregation", choices=["attention", "mean"], default="attention",
                   help="How the image encoder pools tile tokens into a patient vector")
    p.add_argument("--tile_self_attn_layers", type=int, default=0,
                   help="Self-attention layers among tiles inside TileToFixedTokens, "
                        "applied before the perceiver cross-attention (TransMIL-style "
                        "instance correlation). 0 = disabled (original behaviour).")
    p.add_argument("--aux_loss_weight", type=float, default=0.0,
                   help="Weight of the per-modality auxiliary classification loss "
                        "(0 = disabled)")
    p.add_argument("--genomics_dropout_prob", type=float, default=None,
                   help="Override --modality_dropout_prob for genomics specifically")
    p.add_argument("--image_dropout_prob", type=float, default=None,
                   help="Override --modality_dropout_prob for image specifically")
    p.add_argument("--clinical_dropout_prob", type=float, default=None,
                   help="Override --modality_dropout_prob for clinical specifically")
    p.add_argument("--modality_dropout_prob", type=float, default=0.30,
                   help="Prob of masking a modality during training")
    p.add_argument("--class_weight_max_ratio", type=float, default=None,
                   help="Cap the largest class weight to at most this multiple of "
                        "the smallest (softens rare-class dominance in the loss, "
                        "e.g. Her2 at 4-class). None = uncapped (default).")
    p.add_argument("--align_loss_weight",     type=float, default=0.10,
                   help="Weight of alignment loss (default 0.10)")
    p.add_argument("--legacy_align_target", action="store_true",
                   help="Use the old alignment target (tokens of the zero-filled "
                        "dropped input) instead of the real-input tokens.")
    p.add_argument("--clinical_encoder_hidden_dim", type=int, default=None,
                   help="Override just the clinical encoder's hidden dim "
                        "(capacity experiment). None = use --encoder_hidden_dim "
                        "default (256), same as genomics/image.")
    p.add_argument("--token_mlp_hidden_dim",  type=int,   default=512,
                   help="Hidden dim of the cross-attention Projector's project_mlp "
                        "(MMP/cross_attention variant only — LinearProjector ignores "
                        "this). Lower it to shrink MMP's parameter count relative to "
                        "the other variants.")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    require_split_files(args.splits)
    require_scaler_files(args.splits)

    variants_to_run = [args.variant] if args.variant else list(VARIANTS.keys())
    all_results = []

    for v in variants_to_run:
        result = train_variant(v, args.splits, args.out, args)
        all_results.append(result)

    if len(all_results) > 1:
        print_summary(all_results)
        with open(os.path.join(args.out, "ablation_summary.json"), "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        print(f"Summary saved → {args.out}/ablation_summary.json")


if __name__ == "__main__":
    main()
