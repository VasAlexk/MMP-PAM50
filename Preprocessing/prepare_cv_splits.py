"""
prepare_cv_splits.py

Creates a 5-fold cross-validation split set for the PAM50 pipeline.

1.  Fix a held-out test set (15 % of all patients, same seed as prepare_splits.py
    so the test patients match those in data/splits_v3).
2.  Pool the remaining 85 % (train + val pool).
3.  Apply stratified 5-fold CV to the pool:
      fold k  →  train on 4/5 of pool, validate on 1/5 of pool.
4.  For each fold, fit MedianImputer + StandardScaler (clinical) AND the
    genomics transformer (log1p -> variance threshold -> correlation-redundancy
    filter -> StandardScaler) on that fold's training patients ONLY, then
    transform val and test (no leakage).
    The genomics transformer is RE-FITTED independently for every fold.
5.  Save each fold as a self-contained directory that training.py / testing.py
    can consume without modification.

Output layout
    <out_dir>/
        cv_metadata.json            overall CV config + patient-ID lists
        fold_0/
            train_samples.pkl       scaled
            val_samples.pkl         scaled
            test_samples.pkl        scaled (same patients, fold-specific scaler)
            clinical_scaler.pkl
            clinical_imputer.pkl
            genomics_transformer.pkl
            split_metadata.json
        fold_1/  …  fold_4/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Allow importing pipeline_config from the same directory
sys.path.insert(0, str(Path(__file__).parent))

from pipeline_config import (
    GENOMICS_TRANSFORMER_PKL,
    GENOMICS_VAR_THRESHOLD,
    GENOMICS_TOP_K_GENES,
    GENOMICS_CORR_THRESHOLD,
    GENOMICS_SUPERVISED_TOP_K,
    IMPUTER_PKL,
    NUM_CLASSES,
    PAM50_CLASSES,
    SCALER_PKL,
    SPLIT_META,
    SPLIT_SEED,
    TEST_PKL,
    TRAIN_FRAC,
    TRAIN_PKL,
    VAL_PKL,
    VAL_FRAC,
)
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

CV_META_FILE = "cv_metadata.json"


# Leakage helpers (mirrored from prepare_splits.py)
class MedianImputer:
    def __init__(self) -> None:
        self.medians_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "MedianImputer":
        self.medians_ = np.nanmedian(X, axis=0)
        self.medians_ = np.where(np.isnan(self.medians_), 0.0, self.medians_)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.medians_ is None:
            raise RuntimeError("MedianImputer has not been fitted.")
        X = X.copy()
        nan_mask = np.isnan(X)
        X[nan_mask] = np.take(self.medians_, np.where(nan_mask)[1])
        return X

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def _extract_clinical_matrix(samples: list[dict]) -> np.ndarray:
    return np.stack([s["clinical_features"].astype(np.float32) for s in samples])


def _select_uncorrelated(
    X_log_sel:  np.ndarray,
    rank_score: np.ndarray,
    corr_threshold: float,
) -> np.ndarray:
    """
    Greedy correlation-redundancy pruning among already variance-selected genes
    (mirrored from prepare_splits.py). Visits genes in descending rank_score
    order; a gene is dropped if its absolute Pearson correlation (log1p space)
    with any gene already kept exceeds corr_threshold — deterministically
    keeping the higher-ranked member of every correlated cluster.

    rank_score is variance when unsupervised, or the train-only ANOVA F-score
    vs the PAM50 label when supervised selection is active (FCBF ordering:
    relevance first, then redundancy).
    """
    n_genes = X_log_sel.shape[1]
    order   = np.argsort(-rank_score)
    corr    = np.corrcoef(X_log_sel, rowvar=False)
    corr    = np.nan_to_num(corr, nan=0.0)

    keep = np.zeros(n_genes, dtype=bool)
    for idx in order:
        if keep.any() and np.any(np.abs(corr[idx, keep]) > corr_threshold):
            continue
        keep[idx] = True
    return keep


# Leakage-free genomics transformer (mirrored from prepare_splits.py)
class GenomicsTransformer:
    """
    log1p -> variance floor (drop constants) -> [if supervised_top_k is set:
    train-only ANOVA F-test on ALL floor-surviving genes] -> top-K cap for
    correlation-matrix tractability (by F-score if supervised, else by
    variance) -> correlation-redundancy filter (FCBF-style: ordered by
    relevance when supervised, else by variance) -> optional top-K by
    relevance -> standardization.
    Fitted on genomics-present TRAINING patients of ONE fold only. Missing-
    genomics patients are re-zeroed to the reduced dim so 'missing == zeros'
    holds (relied on by the model's `genomics * g_mask` masking and the
    dataset's non-zero-gene noise augmentation).
    """

    def __init__(
        self,
        var_threshold:  float = GENOMICS_VAR_THRESHOLD,
        corr_threshold: float | None = GENOMICS_CORR_THRESHOLD,
        top_k_genes:      int | None = GENOMICS_TOP_K_GENES,
        supervised_top_k: int | None = GENOMICS_SUPERVISED_TOP_K,
    ) -> None:
        self.var_threshold:  float = var_threshold
        self.corr_threshold: float | None = corr_threshold
        self.top_k_genes:      int | None = top_k_genes
        self.supervised_top_k: int | None = supervised_top_k
        self.keep_mask_: np.ndarray | None = None
        self.scaler_:    StandardScaler | None = None
        self.n_in_:         int | None = None
        self.n_after_var_:  int | None = None
        self.n_after_corr_: int | None = None
        self.n_out_:        int | None = None
        self.used_relevance_ordering_: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "GenomicsTransformer":
        X = X.astype(np.float32)
        self.n_in_ = int(X.shape[1])
        X_log = np.log1p(X)
        var = X_log.var(axis=0)
        var_mask = var > self.var_threshold       # variance FLOOR only (drop constants)
        if not var_mask.any():
            log.warning(
                f"    Variance threshold {self.var_threshold} would drop ALL "
                "genes; keeping all genes instead."
            )
            var_mask = np.ones(self.n_in_, dtype=bool)

        # Rank by train-only ANOVA F-score vs the PAM50 label (when supervised
        # selection is requested) BEFORE the top-K computational cap and
        # BEFORE redundancy pruning, so a discriminative-but-modest-variance
        # gene is never excluded by a purely unsupervised variance ranking
        # before the label is ever consulted. The F-test itself is cheap
        # (O(N*G)) even over the full floor-surviving gene set — only the
        # correlation matrix below is O(G^2) and needs the top-K cap.
        self.used_relevance_ordering_ = (
            self.supervised_top_k is not None and y is not None
        )
        if self.used_relevance_ordering_:
            var_idx = np.flatnonzero(var_mask)
            f_raw, _ = f_classif(X_log[:, var_idx], y)
            rank_score = np.full(self.n_in_, -1.0, dtype=np.float32)
            rank_score[var_idx] = np.nan_to_num(f_raw, nan=-1.0)

            # top-K cap for correlation-matrix tractability, by RELEVANCE.
            if self.top_k_genes is not None and int(var_mask.sum()) > self.top_k_genes:
                ranked   = var_idx[np.argsort(-rank_score[var_idx])]
                cap_mask = np.zeros(self.n_in_, dtype=bool)
                cap_mask[ranked[: self.top_k_genes]] = True
                var_mask = cap_mask
        else:
            # Unsupervised: top-K cap by variance (original behaviour).
            if self.top_k_genes is not None and int(var_mask.sum()) > self.top_k_genes:
                candidate_idx = np.flatnonzero(var_mask)
                ranked        = candidate_idx[np.argsort(-var[candidate_idx])]
                top_mask = np.zeros(self.n_in_, dtype=bool)
                top_mask[ranked[: self.top_k_genes]] = True
                var_mask = top_mask
            rank_score = var

        self.n_after_var_ = int(var_mask.sum())

        if self.corr_threshold is not None and self.n_after_var_ > 1:
            var_idx    = np.flatnonzero(var_mask)
            local_keep = _select_uncorrelated(
                X_log[:, var_idx], rank_score[var_idx], self.corr_threshold
            )
            self.keep_mask_ = np.zeros(self.n_in_, dtype=bool)
            self.keep_mask_[var_idx[local_keep]] = True
        else:
            self.keep_mask_ = var_mask

        self.n_after_corr_ = int(self.keep_mask_.sum())

        if (
            self.supervised_top_k is not None
            and y is not None
            and self.n_after_corr_ > self.supervised_top_k
        ):
            keep_idx  = np.flatnonzero(self.keep_mask_)
            top_local = keep_idx[np.argsort(-rank_score[keep_idx])[: self.supervised_top_k]]
            supervised_mask = np.zeros(self.n_in_, dtype=bool)
            supervised_mask[top_local] = True
            self.keep_mask_ = supervised_mask

        self.n_out_ = int(self.keep_mask_.sum())
        self.scaler_ = StandardScaler().fit(X_log[:, self.keep_mask_])
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.keep_mask_ is None or self.scaler_ is None:
            raise RuntimeError("GenomicsTransformer has not been fitted.")
        X_log = np.log1p(X.astype(np.float32))
        return self.scaler_.transform(X_log[:, self.keep_mask_]).astype(np.float32)

    def fit_transform(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


def _extract_genomics_matrix(samples: list[dict]) -> np.ndarray:
    return np.stack([s["genomics_features"].astype(np.float32) for s in samples])


def _genomics_present_mask(samples: list[dict]) -> np.ndarray:
    # modality_mask layout is (genomics, image, clinical)
    return np.array([bool(s["modality_mask"][0]) for s in samples])


def _fit_and_apply(
    train_raw: list[dict],
    others:    list[list[dict]],
    names:     list[str],
    var_threshold:  float = GENOMICS_VAR_THRESHOLD,
    corr_threshold: float | None = GENOMICS_CORR_THRESHOLD,
    top_k_genes: int | None = GENOMICS_TOP_K_GENES,
    supervised_top_k: int | None = GENOMICS_SUPERVISED_TOP_K,
) -> tuple[list[list[dict]], MedianImputer, StandardScaler, GenomicsTransformer]:
    """
    Fit clinical (imputer+scaler) AND genomics transformers on train_raw ONLY,
    then apply to train_raw and each list in others.
    Returns (transformed_lists, imputer, scaler, genomics_tf).
    """
    # Clinical — fit on train only
    X_train = _extract_clinical_matrix(train_raw)
    imputer = MedianImputer()
    X_imp   = imputer.fit_transform(X_train)
    scaler  = StandardScaler()
    scaler.fit(X_imp)

    # Genomics — fit on genomics-present train patients only
    Xg_train = _extract_genomics_matrix(train_raw)
    present  = _genomics_present_mask(train_raw)
    labels   = np.array([int(s["label"]) for s in train_raw])
    Xg_fit   = Xg_train[present] if present.any() else Xg_train
    yg_fit   = (labels[present] if present.any() else labels) if supervised_top_k is not None else None
    genomics_tf = GenomicsTransformer(
        var_threshold, corr_threshold, top_k_genes, supervised_top_k
    ).fit(Xg_fit, yg_fit)
    cap_desc = "by F-score" if genomics_tf.used_relevance_ordering_ else "by variance"
    log.info(
        f"    Genomics: log1p → var>{var_threshold} floor → top_k={top_k_genes} "
        f"cap ({cap_desc}) ({genomics_tf.n_after_var_}/{genomics_tf.n_in_}) → "
        f"corr>{corr_threshold} ({genomics_tf.n_after_corr_}/{genomics_tf.n_after_var_}) → "
        f"supervised_top_k={supervised_top_k} ({genomics_tf.n_out_}/{genomics_tf.n_after_corr_}) kept "
        f"(fitted on {Xg_fit.shape[0]} present train patients)"
    )

    def _transform(samples: list[dict], name: str) -> list[dict]:
        # clinical
        Xc    = _extract_clinical_matrix(samples)
        Xc_sc = scaler.transform(imputer.transform(Xc)).astype(np.float32)
        # genomics (re-zero missing to the reduced dim)
        Xg    = _extract_genomics_matrix(samples)
        pres  = _genomics_present_mask(samples)
        Xg_t  = genomics_tf.transform(Xg)
        Xg_t[~pres] = 0.0
        out = []
        for i, s in enumerate(samples):
            ns = dict(s)
            ns["clinical_features"] = Xc_sc[i]
            ns["genomics_features"] = Xg_t[i]
            out.append(ns)
        log.info(
            f"    Transformed {name}: {len(out)} patients "
            f"(clinical {Xc_sc.shape[1]}d, genomics {Xg_t.shape[1]}d)"
        )
        return out

    all_lists = [_transform(train_raw, "train")]
    for lst, nm in zip(others, names):
        all_lists.append(_transform(lst, nm))
    return all_lists, imputer, scaler, genomics_tf


# Stratified split helpers 

def _label_groups(samples: list[dict]) -> dict[int, list[int]]:
    groups: dict[int, list[int]] = {}
    for i, s in enumerate(samples):
        groups.setdefault(int(s["label"]), []).append(i)
    return groups


def stratified_holdout(
    samples: list[dict],
    test_frac: float,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    """Stratified split into (pool, test)."""
    rng    = np.random.default_rng(seed)
    groups = _label_groups(samples)
    pool_idx: list[int] = []
    test_idx: list[int] = []
    for label in sorted(groups):
        idx  = rng.permutation(groups[label]).tolist()
        n    = len(idx)
        n_te = max(1, int(n * test_frac))
        pool_idx.extend(idx[:-n_te])
        test_idx.extend(idx[-n_te:])
    return [samples[i] for i in pool_idx], [samples[i] for i in test_idx]


def stratified_kfold(
    samples: list[dict],
    k: int,
    seed: int,
) -> list[tuple[list[dict], list[dict]]]:
    """
    Returns k (train, val) pairs with stratified folds.
    Each fold uses 1/k of the data as val, the rest as train.
    """
    rng    = np.random.default_rng(seed)
    groups = _label_groups(samples)

    # Assign each sample to a fold bin
    fold_assign = [0] * len(samples)
    for label in sorted(groups):
        idx = rng.permutation(groups[label]).tolist()
        for rank, sample_idx in enumerate(idx):
            fold_assign[sample_idx] = rank % k

    folds: list[tuple[list[dict], list[dict]]] = []
    for f in range(k):
        val_idx   = [i for i, fa in enumerate(fold_assign) if fa == f]
        train_idx = [i for i, fa in enumerate(fold_assign) if fa != f]
        folds.append(
            ([samples[i] for i in train_idx],
             [samples[i] for i in val_idx])
        )
    return folds


#Overlap check 

def _pids(samples: list[dict]) -> set[str]:
    return {s["patient_id"] for s in samples}


def assert_no_overlap(train: list[dict], val: list[dict], test: list[dict]) -> None:
    tv = _pids(train) & _pids(val)
    tt = _pids(train) & _pids(test)
    vt = _pids(val)   & _pids(test)
    violations = []
    if tv: violations.append(f"Train ∩ Val  = {len(tv)}: {sorted(tv)[:3]}")
    if tt: violations.append(f"Train ∩ Test = {len(tt)}: {sorted(tt)[:3]}")
    if vt: violations.append(f"Val   ∩ Test = {len(vt)}: {sorted(vt)[:3]}")
    if violations:
        raise RuntimeError("PATIENT OVERLAP:\n" + "\n".join(violations))


#Persistence 

def _save_pkl(obj: Any, path: Path) -> None:
    with open(path, "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)


def _label_dist(samples: list[dict]) -> dict[str, int]:
    counts = {c: 0 for c in PAM50_CLASSES}
    for s in samples:
        counts[PAM50_CLASSES[s["label"]]] += 1
    return counts


def _pkl_fingerprint(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


#Main 
def prepare_cv_splits(
    source_pkl: Path,
    out_dir:    Path,
    n_folds:    int  = 5,
    test_frac:  float = 1 - TRAIN_FRAC - VAL_FRAC,
    seed:       int   = SPLIT_SEED,
    force:      bool  = False,
    var_threshold:  float = GENOMICS_VAR_THRESHOLD,
    corr_threshold: float | None = GENOMICS_CORR_THRESHOLD,
    top_k_genes: int | None = GENOMICS_TOP_K_GENES,
    supervised_top_k: int | None = GENOMICS_SUPERVISED_TOP_K,
) -> None:
    if out_dir.exists() and any(out_dir.iterdir()) and not force:
        raise FileExistsError(
            f"{out_dir} already exists and is non-empty. Pass --force to overwrite."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info(f"Loading raw samples from {source_pkl}")
    with open(source_pkl, "rb") as fh:
        raw_samples = pickle.load(fh)
    log.info(f"  {len(raw_samples)} patients total")

    # Step 1: hold out test set
    log.info(f"Holding out {test_frac:.0%} as fixed test set (seed={seed})")
    pool_raw, test_raw = stratified_holdout(raw_samples, test_frac, seed)
    log.info(f"  Pool: {len(pool_raw)}  |  Test: {len(test_raw)}")

    # Step 2: stratified k-fold on pool
    log.info(f"Creating {n_folds}-fold CV split on pool (seed={seed})")
    folds = stratified_kfold(pool_raw, n_folds, seed)

    cv_meta: dict[str, Any] = {
        "n_folds":       n_folds,
        "seed":          seed,
        "test_frac":     test_frac,
        "n_total":       len(raw_samples),
        "n_pool":        len(pool_raw),
        "n_test":        len(test_raw),
        "test_patient_ids": sorted(_pids(test_raw)),
        "source_pkl":    str(source_pkl.resolve()),
        "source_fingerprint": _pkl_fingerprint(source_pkl),
        "folds":         [],
    }

    for fold_idx, (train_raw, val_raw) in enumerate(folds):
        log.info(f"\n--- Fold {fold_idx} ---")
        log.info(f"  train={len(train_raw)}  val={len(val_raw)}  test={len(test_raw)}")

        assert_no_overlap(train_raw, val_raw, test_raw)

        # Fit on this fold's training data only
        (train_sc, val_sc, test_sc), imputer, scaler, genomics_tf = _fit_and_apply(
            train_raw,
            [val_raw, test_raw],
            ["val", "test"],
            var_threshold,
            corr_threshold,
            top_k_genes,
            supervised_top_k,
        )

        fold_dir = out_dir / f"fold_{fold_idx}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        _save_pkl(train_sc, fold_dir / TRAIN_PKL)
        _save_pkl(val_sc,   fold_dir / VAL_PKL)
        _save_pkl(test_sc,  fold_dir / TEST_PKL)
        _save_pkl(imputer,  fold_dir / IMPUTER_PKL)
        _save_pkl(scaler,   fold_dir / SCALER_PKL)
        _save_pkl(genomics_tf, fold_dir / GENOMICS_TRANSFORMER_PKL)

        fold_meta = {
            "fold":              fold_idx,
            "n_train":           len(train_sc),
            "n_val":             len(val_sc),
            "n_test":            len(test_sc),
            "genomics_n_in":           genomics_tf.n_in_,
            "genomics_n_after_var":    genomics_tf.n_after_var_,
            "genomics_n_after_corr":   genomics_tf.n_after_corr_,
            "genomics_n_kept":         genomics_tf.n_out_,
            "genomics_var_threshold":  var_threshold,
            "genomics_top_k_genes":    top_k_genes,
            "genomics_corr_threshold": corr_threshold,
            "genomics_supervised_top_k": supervised_top_k,
            "train_label_dist":  _label_dist(train_sc),
            "val_label_dist":    _label_dist(val_sc),
            "test_label_dist":   _label_dist(test_sc),
            "train_patient_ids": sorted(_pids(train_sc)),
            "val_patient_ids":   sorted(_pids(val_sc)),
            "test_patient_ids":  sorted(_pids(test_sc)),
            "split_seed":        seed,
        }
        with open(fold_dir / SPLIT_META, "w") as fh:
            json.dump(fold_meta, fh, indent=2)

        log.info(f"  Saved fold {fold_idx} → {fold_dir}/")

        cv_meta["folds"].append({
            "fold":              fold_idx,
            "n_train":           len(train_sc),
            "n_val":             len(val_sc),
            "train_patient_ids": sorted(_pids(train_sc)),
            "val_patient_ids":   sorted(_pids(val_sc)),
        })

    with open(out_dir / CV_META_FILE, "w") as fh:
        json.dump(cv_meta, fh, indent=2)

    log.info("\n" + "=" * 64)
    log.info(f"CV SPLIT COMPLETE — {n_folds} folds")
    log.info(f"  Fixed test set : {len(test_raw)} patients")
    log.info(f"  Pool           : {len(pool_raw)} patients")
    for i, (tr, va) in enumerate(folds):
        log.info(f"  Fold {i}: train={len(tr)}  val={len(va)}")
    log.info(f"  Output         : {out_dir}/")
    log.info("=" * 64)


#CLI
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Prepare 5-fold CV splits for the PAM50 pipeline."
    )
    p.add_argument("--pkl",   type=Path, required=True,
                   help="Path to multimodal_samples.pkl")
    p.add_argument("--out",   type=Path, required=True,
                   help="Output directory for fold subdirectories")
    p.add_argument("--folds", type=int,  default=5,
                   help="Number of CV folds (default: 5)")
    p.add_argument("--force", action="store_true",
                   help="Overwrite existing output directory")
    p.add_argument("--genomics_var_threshold", type=float, default=GENOMICS_VAR_THRESHOLD,
                   help=("Drop genes whose log1p variance (per-fold train only) is "
                         f"<= this value before standardization. Default: {GENOMICS_VAR_THRESHOLD}."))
    p.add_argument("--genomics_corr_threshold", type=float, default=GENOMICS_CORR_THRESHOLD,
                   help=("After variance/top-K filtering, drop one gene from any pair whose "
                         "|Pearson r| (per-fold train only) exceeds this value, keeping "
                         "whichever gene ranks higher (by ANOVA F-score if "
                         "--genomics_supervised_top_k is set, else by variance). "
                         f"Default: {GENOMICS_CORR_THRESHOLD}. Pass a value >= 1.0 to disable."))
    p.add_argument("--genomics_top_k_genes", type=int, default=GENOMICS_TOP_K_GENES,
                   help=("Computational cap so the correlation matrix stays tractable: "
                         "keep at most this many genes after the variance floor, ranked "
                         "by per-fold train-only log1p variance (unsupervised) OR by "
                         "per-fold train-only ANOVA F-score if "
                         "--genomics_supervised_top_k is set (F-test runs on ALL "
                         f"floor-surviving genes first). Default: {GENOMICS_TOP_K_GENES}. "
                         "Pass 0 to disable."))
    p.add_argument("--genomics_supervised_top_k", type=int, default=GENOMICS_SUPERVISED_TOP_K,
                   help=("Optional: rank variance-surviving genes by a per-fold train-only "
                         "ANOVA F-test against the PAM50 label, use that ranking to order "
                         "the correlation-redundancy filter (FCBF-style), then keep only "
                         f"the top-N genes by that F-score. Default: {GENOMICS_SUPERVISED_TOP_K} "
                         "(disabled)."))
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    top_k = args.genomics_top_k_genes if args.genomics_top_k_genes not in (None, 0) else None
    prepare_cv_splits(
        source_pkl       = args.pkl,
        out_dir          = args.out,
        n_folds          = args.folds,
        force            = args.force,
        var_threshold    = args.genomics_var_threshold,
        corr_threshold   = args.genomics_corr_threshold,
        top_k_genes      = top_k,
        supervised_top_k = args.genomics_supervised_top_k,
    )


if __name__ == "__main__":
    main()
