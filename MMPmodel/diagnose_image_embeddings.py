"""
diagnose_image_embeddings.py
Standalone, read-only diagnostic — does NOT modify the pipeline and does
NOT need a trained checkpoint.

Question: do the raw UNI patient-level image embeddings carry ANY PAM50
signal at all, before blaming the multimodal fusion model / training loop?

Fits two cheap probes directly on the raw image embeddings (train-only fit,
val/test-only eval), bypassing the MultimodalClassifier entirely:
  1. kNN (cosine distance) on raw embeddings
  2. Logistic regression (linear probe) on standardized embeddings

Tile-mode [N, D] embeddings are mean-pooled to [D] here (no attention) —
the point is to test whether the raw UNI features contain signal, not to
reproduce the model's learned MIL pooling.

Usage:
    python diagnose_image_embeddings.py --splits data/splits_v5
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from dataset import load_split
from pipeline_config import PAM50_CLASSES, require_split_files


def _image_present(samples: list[dict]) -> list[dict]:
    """modality_mask layout is (genomics, image, clinical) — index 1 = image."""
    return [s for s in samples if bool(s["modality_mask"][1])]


def _pooled_matrix(samples: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Mean-pool tile-mode [N,D] to [D]; pass vector-mode [D] through unchanged."""
    feats = []
    for s in samples:
        f = np.asarray(s["image_features"], dtype=np.float32)
        feats.append(f.mean(axis=0) if f.ndim == 2 else f)
    X = np.stack(feats)
    y = np.array([int(s["label"]) for s in samples])
    return X, y


def majority_baseline_macro_f1(y: np.ndarray, n_classes: int) -> float:
    counts = np.bincount(y, minlength=n_classes)
    majority = int(np.argmax(counts))
    preds = np.full_like(y, majority)
    return float(f1_score(y, preds, average="macro", zero_division=0))


def report(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    acc = float((y_true == y_pred).mean())
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    print(f"\n--- {name} ---")
    print(f"  accuracy : {acc:.4f}")
    print(f"  macro-F1 : {macro_f1:.4f}")
    print(classification_report(
        y_true, y_pred, labels=list(range(len(PAM50_CLASSES))),
        target_names=PAM50_CLASSES, zero_division=0, digits=4,
    ))
    print("  confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(y_true, y_pred, labels=list(range(len(PAM50_CLASSES)))))


def main() -> None:
    p = argparse.ArgumentParser(
        description="Read-only diagnostic: does raw UNI image embedding carry "
                     "PAM50 signal? No checkpoint needed."
    )
    p.add_argument("--splits", type=Path, required=True,
                    help="Directory produced by prepare_splits.py")
    p.add_argument("--k", type=int, default=5, help="kNN neighbours")
    args = p.parse_args()

    require_split_files(args.splits)

    train = _image_present(load_split(args.splits, "train"))
    val   = _image_present(load_split(args.splits, "val"))
    test  = _image_present(load_split(args.splits, "test"))
    print(f"Image-present patients — train={len(train)}, val={len(val)}, test={len(test)}")
    if not train or not test:
        raise SystemExit("No image-present patients in train or test split — cannot probe.")

    X_train, y_train = _pooled_matrix(train)
    X_val,   y_val   = _pooled_matrix(val)   if val  else (None, None)
    X_test,  y_test  = _pooled_matrix(test)

    print(f"Embedding dim: {X_train.shape[1]}")
    print(f"Train class counts: {np.bincount(y_train, minlength=len(PAM50_CLASSES))} "
          f"({PAM50_CLASSES})")

    baseline_test = majority_baseline_macro_f1(y_test, len(PAM50_CLASSES))
    print(f"\nMajority-class baseline macro-F1 (test): {baseline_test:.4f}")

    # Linear probe (standardized logistic regression)
    scaler = StandardScaler().fit(X_train)
    Xs_train, Xs_test = scaler.transform(X_train), scaler.transform(X_test)

    clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
    clf.fit(Xs_train, y_train)
    if val:
        report("Linear probe (val)", y_val, clf.predict(scaler.transform(X_val)))
    report("Linear probe (test)", y_test, clf.predict(Xs_test))

    # kNN probe (cosine distance, raw embeddings — cosine already handles scale)
    n_neighbors = min(args.k, len(X_train))
    knn = KNeighborsClassifier(n_neighbors=n_neighbors, metric="cosine")
    knn.fit(X_train, y_train)
    if val:
        report(f"kNN (k={n_neighbors}, val)", y_val, knn.predict(X_val))
    report(f"kNN (k={n_neighbors}, test)", y_test, knn.predict(X_test))

    # 5-fold CV on train alone (sanity check independent of the val/test split)
    min_class_count = int(np.bincount(y_train, minlength=len(PAM50_CLASSES))[
        np.bincount(y_train, minlength=len(PAM50_CLASSES)) > 0
    ].min())
    n_splits = min(5, min_class_count)
    if n_splits >= 2:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
        cv_preds = cross_val_predict(
            LogisticRegression(max_iter=2000, class_weight="balanced"),
            Xs_train, y_train, cv=skf,
        )
        report(f"Linear probe ({n_splits}-fold CV on train)", y_train, cv_preds)
    else:
        print("\n(skipping CV-on-train: a class has <2 samples)")

    print("\nVerdict:")
    test_f1 = f1_score(y_test, clf.predict(Xs_test), average="macro", zero_division=0)
    if test_f1 <= baseline_test + 0.02:
        print("  Raw UNI embeddings carry ~NO linearly/locally separable PAM50 signal")
        print("  at the patient level. → problem is upstream of the fusion model:")
        print("  tile extraction / tissue filtering, vector-mode mean-pooling losing")
        print("  signal, image-present cohort size, or a genuine WSI→PAM50 ceiling.")
    else:
        print("  Raw embeddings DO carry some signal above the majority-class baseline.")
        print("  → the multimodal training pipeline (modality dropout, fusion weighting,")
        print("  LR/epochs for the image branch) is likely failing to exploit it —")
        print("  look at train_ablation.py / model.py's image branch config next.")


if __name__ == "__main__":
    main()
