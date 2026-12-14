"""
ensemble_test.py
Average softmax probabilities from multiple test_predictions.csv files
and report ensemble macro-F1.
"""

import argparse
import os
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


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in PROB_COLS + ["true_label"] if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    return df


def main() -> None:
    p = argparse.ArgumentParser(description="Ensemble test CSVs by averaging softmax probs")
    p.add_argument("csvs", nargs="+", help="test_predictions.csv files from each seed")
    p.add_argument("--out", default="ensemble_results.csv", help="Output CSV path")
    args = p.parse_args()

    dfs = [load_csv(c) for c in args.csvs]

    # Align all frames on sample_idx / patient_id
    base = dfs[0][["sample_idx", "patient_id", "true_label"]].copy()
    for i, df in enumerate(dfs):
        if not (df["sample_idx"].values == base["sample_idx"].values).all():
            raise RuntimeError(f"CSV {i} has different sample ordering — cannot ensemble")

    # Average probabilities
    prob_stack = np.stack([df[PROB_COLS].values for df in dfs], axis=0)  # [S, N, C]
    avg_probs  = prob_stack.mean(axis=0)                                  # [N, C]

    pred_idx   = avg_probs.argmax(axis=1)
    true_idx   = base["true_label"].values

    macro_f1    = f1_score(true_idx, pred_idx, average="macro",    zero_division=0)
    weighted_f1 = f1_score(true_idx, pred_idx, average="weighted", zero_division=0)
    acc         = accuracy_score(true_idx, pred_idx)

    print("\n" + "=" * 64)
    print(f"  ENSEMBLE RESULTS  ({len(args.csvs)} seeds)")
    print("=" * 64)
    print(f"  Seeds used : {len(args.csvs)}")
    print(f"  Accuracy   : {acc:.4f}")
    print(f"  Macro F1   : {macro_f1:.4f}")
    print(f"  Weighted F1: {weighted_f1:.4f}")
    print()
    print(classification_report(
        true_idx, pred_idx,
        target_names=PAM50_CLASSES,
        zero_division=0,
    ))
    print("  Confusion Matrix (rows=true, cols=pred):")
    print(confusion_matrix(true_idx, pred_idx))
    print("=" * 64)

    # Save ensemble CSV
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    result_df = base.copy()
    for j, cls in enumerate(PAM50_CLASSES):
        result_df[f"prob_{cls}"] = avg_probs[:, j]
    result_df["pred_label"] = pred_idx
    result_df["pred_name"]  = [PAM50_CLASSES[i] for i in pred_idx]
    result_df.to_csv(args.out, index=False)
    print(f"\nEnsemble predictions saved → {args.out}")


if __name__ == "__main__":
    main()
