"""
aggregate_ablation_cv.py
Aggregate train_ablation.py's per-fold ablation_summary.json files across a
K-fold CV run and report mean +/- std per variant, per modality combination.

Reads:
    <cv_dir>/fold_0/ablation_summary.json ... fold_{K-1}/ablation_summary.json
Each file is the list-of-4-variant-dicts written by train_ablation.py's
main() for that fold (keys: variant, label, best_val_f1, robustness).

Usage:
    python aggregate_ablation_cv.py --cv_dir runs/ablation_cv --n_folds 5
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser(description="Aggregate ablation results across CV folds")
    p.add_argument("--cv_dir", type=Path, required=True,
                   help="Directory containing fold_0/ ... fold_k/ subdirs, each with "
                        "ablation_summary.json from train_ablation.py")
    p.add_argument("--n_folds", type=int, default=5)
    args = p.parse_args()

    per_variant: dict[str, list[dict]] = {}
    n_complete = 0

    for k in range(args.n_folds):
        path = args.cv_dir / f"fold_{k}" / "ablation_summary.json"
        if not path.exists():
            print(f"  [WARN] Missing: {path} -- skipping fold {k}")
            continue
        with open(path) as fh:
            fold_results = json.load(fh)
        for r in fold_results:
            per_variant.setdefault(r["variant"], []).append(r)
        n_complete += 1

    if n_complete == 0:
        print("No fold results found. Run train_ablation.py per fold first.")
        return

    print("\n" + "=" * 88)
    print(f"  ABLATION CV SUMMARY -- {n_complete}/{args.n_folds} folds completed")
    print("=" * 88)

    combos = sorted({c for rs in per_variant.values() for r in rs for c in r["robustness"]})
    summary = {}

    for variant, results in per_variant.items():
        label = results[0]["label"]
        val_f1s = [r["best_val_f1"] for r in results]
        print(f"\n  {label}  (n={len(results)} folds)")
        print(f"    best_val_f1 : {np.mean(val_f1s):.4f} +/- {np.std(val_f1s):.4f}")
        combo_stats = {}
        for combo in combos:
            vals = [r["robustness"].get(combo) for r in results if combo in r["robustness"]]
            vals = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
            if not vals:
                continue
            mean, std = float(np.mean(vals)), float(np.std(vals))
            combo_stats[combo] = {"mean": mean, "std": std, "n": len(vals)}
            print(f"    {combo:<30} {mean:.4f} +/- {std:.4f}")
        summary[variant] = {
            "label": label,
            "best_val_f1_mean": float(np.mean(val_f1s)),
            "best_val_f1_std": float(np.std(val_f1s)),
            "robustness": combo_stats,
        }

    print("=" * 88)

    out_path = args.cv_dir / "ablation_cv_summary.json"
    with open(out_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nSummary saved -> {out_path}")


if __name__ == "__main__":
    main()
