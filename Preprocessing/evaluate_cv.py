"""
evaluate_cv.py
Aggregate test-set results from all CV folds and report mean ± std.

Reads the test_predictions.csv produced by testing.py for each fold,
then computes per-fold and aggregate macro-F1, weighted-F1, accuracy,
and per-class F1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from pipeline_config import PAM50_CLASSES

PROB_COLS = [f"prob_{c}" for c in PAM50_CLASSES]


def load_fold_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ["pred_label", "true_label"] + PROB_COLS:
        if col not in df.columns:
            raise ValueError(f"{path}: missing column '{col}'")
    return df


def report_fold(fold_idx: int, df: pd.DataFrame) -> dict:
    y_true = df["true_label"].values
    y_pred = df["pred_label"].values

    macro_f1    = f1_score(y_true, y_pred, average="macro",    zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    acc         = accuracy_score(y_true, y_pred)
    per_class   = f1_score(y_true, y_pred, average=None, labels=list(range(len(PAM50_CLASSES))),
                           zero_division=0)

    print(f"  Fold {fold_idx}: macro-F1={macro_f1:.4f}  "
          f"weighted-F1={weighted_f1:.4f}  acc={acc:.4f}  "
          f"[{', '.join(f'{c}:{v:.3f}' for c, v in zip(PAM50_CLASSES, per_class))}]")

    return {
        "fold":         fold_idx,
        "macro_f1":     macro_f1,
        "weighted_f1":  weighted_f1,
        "accuracy":     acc,
        "per_class_f1": {c: float(v) for c, v in zip(PAM50_CLASSES, per_class)},
    }


def ensemble_folds(dfs: list[pd.DataFrame]) -> tuple[np.ndarray, np.ndarray]:
    """Average softmax probs across folds (same test set across all folds)."""
    prob_stack = np.stack([df[PROB_COLS].values for df in dfs], axis=0)
    avg_probs  = prob_stack.mean(axis=0)
    y_pred     = avg_probs.argmax(axis=1)
    y_true     = dfs[0]["true_label"].values
    return y_true, y_pred


def main() -> None:
    p = argparse.ArgumentParser(description="Aggregate CV fold results")
    p.add_argument("--cv_dir",  type=Path, required=True,
                   help="Directory containing fold_0/ … fold_k/ subdirs with test_results/")
    p.add_argument("--n_folds", type=int,  default=5)
    args = p.parse_args()

    print("\n" + "=" * 64)
    print(f"  CV EVALUATION — {args.n_folds} folds")
    print("=" * 64)

    fold_results = []
    dfs = []

    for k in range(args.n_folds):
        csv_path = args.cv_dir / f"fold_{k}" / "test_predictions.csv"
        if not csv_path.exists():
            print(f"  [WARN] Missing: {csv_path} — skipping fold {k}")
            continue
        df = load_fold_csv(csv_path)
        dfs.append(df)
        fold_results.append(report_fold(k, df))

    if not fold_results:
        print("No fold results found. Run testing.py for each fold first.")
        return

    n_complete = len(fold_results)

    # Per-metric mean ± std
    macro_f1s    = [r["macro_f1"]    for r in fold_results]
    weighted_f1s = [r["weighted_f1"] for r in fold_results]
    accs         = [r["accuracy"]    for r in fold_results]

    print()
    print(f"  Folds completed : {n_complete}/{args.n_folds}")
    print(f"  Macro F1        : {np.mean(macro_f1s):.4f} ± {np.std(macro_f1s):.4f}")
    print(f"  Weighted F1     : {np.mean(weighted_f1s):.4f} ± {np.std(weighted_f1s):.4f}")
    print(f"  Accuracy        : {np.mean(accs):.4f} ± {np.std(accs):.4f}")

    # Per-class mean ± std
    print()
    print("  Per-class macro-F1 (mean ± std):")
    for cls in PAM50_CLASSES:
        vals = [r["per_class_f1"][cls] for r in fold_results]
        print(f"    {cls:<8}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")

    # Ensemble across all completed folds
    if len(dfs) > 1:
        y_true, y_pred_ens = ensemble_folds(dfs)
        ens_macro    = f1_score(y_true, y_pred_ens, average="macro",    zero_division=0)
        ens_weighted = f1_score(y_true, y_pred_ens, average="weighted", zero_division=0)
        ens_acc      = accuracy_score(y_true, y_pred_ens)
        print()
        print(f"  Fold-ensemble macro-F1  : {ens_macro:.4f}")
        print(f"  Fold-ensemble weighted-F1: {ens_weighted:.4f}")
        print(f"  Fold-ensemble accuracy  : {ens_acc:.4f}")
        print()
        print(classification_report(
            y_true, y_pred_ens,
            target_names=PAM50_CLASSES,
            zero_division=0,
        ))
        print("  Confusion Matrix (rows=true, cols=pred):")
        print(confusion_matrix(y_true, y_pred_ens))

    print("=" * 64)

    # Save summary JSON
    summary = {
        "n_folds_completed": n_complete,
        "macro_f1_mean":     float(np.mean(macro_f1s)),
        "macro_f1_std":      float(np.std(macro_f1s)),
        "weighted_f1_mean":  float(np.mean(weighted_f1s)),
        "weighted_f1_std":   float(np.std(weighted_f1s)),
        "accuracy_mean":     float(np.mean(accs)),
        "accuracy_std":      float(np.std(accs)),
        "per_class_f1": {
            cls: {
                "mean": float(np.mean([r["per_class_f1"][cls] for r in fold_results])),
                "std":  float(np.std( [r["per_class_f1"][cls] for r in fold_results])),
            }
            for cls in PAM50_CLASSES
        },
        "fold_details": fold_results,
    }
    if len(dfs) > 1:
        summary["ensemble_macro_f1"]    = float(ens_macro)
        summary["ensemble_weighted_f1"] = float(ens_weighted)
        summary["ensemble_accuracy"]    = float(ens_acc)

    out_path = args.cv_dir / "cv_summary.json"
    with open(out_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nSummary saved → {out_path}")


if __name__ == "__main__":
    main()
