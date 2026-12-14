"""

SINGLE ENTRY POINT for dataset splitting and leakage-free preprocessing.
1.  Loads multimodal_samples.pkl (raw, unscaled features).
2.  Performs a single stratified split (70 / 15 / 15) using SPLIT_SEED.
3.  Fits StandardScaler and median imputer ONLY on the training patients.
4.  Applies the fitted transformers to val and test clinical features.
4b. Fits the genomics transformer (log1p -> variance threshold ->
    correlation-redundancy filter -> StandardScaler) ONLY on genomics-present
    training patients, then applies it to all splits. If --genomics_gene_names
    is given, the official PAM50 50-gene panel (PAM50_PANEL_ENSEMBL_IDS in
    pipeline_config.py) always survives this selection regardless of
    variance/top-K/correlation filtering (GENOMICS_MUST_KEEP_PAM50_PANEL).
5.  Persists:
        <splits_dir>/train_samples.pkl
        <splits_dir>/val_samples.pkl
        <splits_dir>/test_samples.pkl
        <splits_dir>/split_metadata.json
        <splits_dir>/clinical_scaler.pkl
        <splits_dir>/clinical_imputer.pkl
        <splits_dir>/genomics_transformer.pkl
6.  Prints a full audit report and refuses to overwrite existing splits
    unless --force is passed.

Leakage guarantees
* StandardScaler.fit()  — called only on train_samples clinical vectors.
* Median imputer        — medians computed only on train_samples.
* GenomicsTransformer   — log1p variance, correlation-redundancy pruning, and
                          mean/std computed only on genomics-present
                          train_samples; gene selection mask fitted on train
                          only, then applied to val/test.
* Labels / patient IDs from val/test never touch any fitting step.
* split_metadata.json records the seed, sizes, and every patient ID in each
  split so downstream scripts can verify consistency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import pickle
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import StandardScaler

from pipeline_config import (
    IMPUTER_PKL,
    SCALER_PKL,
    GENOMICS_TRANSFORMER_PKL,
    GENOMICS_VAR_THRESHOLD,
    GENOMICS_TOP_K_GENES,
    GENOMICS_CORR_THRESHOLD,
    GENOMICS_SUPERVISED_TOP_K,
    GENOMICS_MUST_KEEP_PAM50_PANEL,
    PAM50_PANEL_ENSEMBL_IDS,
    SPLIT_META,
    SPLIT_SEED,
    TEST_PKL,
    TRAIN_FRAC,
    TRAIN_PKL,
    VAL_FRAC,
    VAL_PKL,
    NUM_CLASSES,
    PAM50_CLASSES,
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)



# Leakage error sentinel
class LeakageError(RuntimeError):
    """Raised whenever a leakage violation is detected."""

# Stratified split
def stratified_split(
    samples: list[dict],
    train_frac: float = TRAIN_FRAC,
    val_frac:   float = VAL_FRAC,
    seed:       int   = SPLIT_SEED,
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Stratified split by PAM50 label.

    Uses numpy.random.default_rng (modern API, isolated from global state).
    Returns (train, val, test) lists of sample dicts.
    """
    rng = np.random.default_rng(seed)

    label_to_indices: dict[int, list[int]] = {}
    for i, s in enumerate(samples):
        label_to_indices.setdefault(int(s["label"]), []).append(i)

    train_idx: list[int] = []
    val_idx:   list[int] = []
    test_idx:  list[int] = []

    for label in sorted(label_to_indices):
        indices = rng.permutation(label_to_indices[label]).tolist()
        n       = len(indices)
        n_train = int(n * train_frac)
        n_val   = int(n * val_frac)
        train_idx.extend(indices[:n_train])
        val_idx.extend(  indices[n_train : n_train + n_val])
        test_idx.extend( indices[n_train + n_val :])

    return (
        [samples[i] for i in train_idx],
        [samples[i] for i in val_idx],
        [samples[i] for i in test_idx],
    )



# Leakage-free clinical scaler
class MedianImputer:
    """
    Stores per-feature medians computed ONLY from training data.
    Applied identically to val and test (no re-fitting).
    """
    def __init__(self) -> None:
        self.medians_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "MedianImputer":
        """X: float32 array [N, C] — may contain NaN."""
        self.medians_ = np.nanmedian(X, axis=0)
        # If a column is all NaN, replace its median with 0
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
    """Stack clinical_features from a list of samples into [N, C]."""
    return np.stack([s["clinical_features"].astype(np.float32) for s in samples])


def fit_clinical_transformers(
    train_samples: list[dict],
) -> tuple[MedianImputer, StandardScaler]:
    """
    Fit MedianImputer then StandardScaler on TRAINING clinical features only.

    Returns (imputer, scaler) — both already fitted.
    """
    X_train = _extract_clinical_matrix(train_samples)

    log.info(f"Fitting MedianImputer on train clinical matrix {X_train.shape}")
    imputer = MedianImputer()
    X_train_imp = imputer.fit_transform(X_train)

    log.info("Fitting StandardScaler on train clinical matrix (after imputation)")
    scaler = StandardScaler()
    scaler.fit(X_train_imp)

    return imputer, scaler


def apply_clinical_transformers(
    samples: list[dict],
    imputer: MedianImputer,
    scaler:  StandardScaler,
    split_name: str,
) -> list[dict]:
    """
    Apply the ALREADY-FITTED imputer and scaler to a list of samples.
    Returns new sample dicts with transformed clinical_features.
    No fitting occurs here — transform-only.
    """
    X = _extract_clinical_matrix(samples)
    log.info(f"Transforming {split_name} clinical features {X.shape} "
             "(impute → scale, no re-fitting)")
    X_imp    = imputer.transform(X)
    X_scaled = scaler.transform(X_imp).astype(np.float32)

    transformed = []
    for i, s in enumerate(samples):
        new_s = dict(s)                             # shallow copy of the dict
        new_s["clinical_features"] = X_scaled[i]   # replace only clinical vec
        transformed.append(new_s)
    return transformed



def _select_uncorrelated(
    X_log_sel:  np.ndarray,
    rank_score: np.ndarray,
    corr_threshold: float,
    pre_kept: np.ndarray | None = None,
) -> np.ndarray:
    """
    Greedy correlation-redundancy pruning among already variance-selected genes.

    Visits genes in descending rank_score order; a gene is dropped if its
    absolute Pearson correlation (log1p space) with any gene already kept
    exceeds corr_threshold. This deterministically keeps the higher-ranked
    member of every correlated cluster.

    rank_score is variance when no label is available (unsupervised pruning),
    or the train-only ANOVA F-score against the PAM50 label when supervised
    selection is active — i.e. FCBF-style: rank by relevance first, then drop
    the redundant (correlated) member instead of the merely higher-variance
    one.

    X_log_sel  : float32 [N, G_sel] — log1p values, variance-selected genes only.
    rank_score : float32 [G_sel]    — matching per-gene ordering score.
    pre_kept   : bool [G_sel], optional — genes that are unconditionally kept
                 (e.g. the official PAM50 panel), seeded into `keep` before
                 the greedy loop runs. They are never dropped, but they DO
                 still count against later candidates: any other gene whose
                 |correlation| with a pre_kept gene exceeds corr_threshold is
                 still excluded as redundant.
    Returns bool [G_sel] — True where the gene is kept.
    """
    n_genes = X_log_sel.shape[1]
    order   = np.argsort(-rank_score)
    corr    = np.corrcoef(X_log_sel, rowvar=False)
    corr    = np.nan_to_num(corr, nan=0.0)

    keep = pre_kept.copy() if pre_kept is not None else np.zeros(n_genes, dtype=bool)
    for idx in order:
        if keep[idx]:
            continue
        if keep.any() and np.any(np.abs(corr[idx, keep]) > corr_threshold):
            continue
        keep[idx] = True
    return keep


def build_must_keep_mask(
    gene_names: list[str] | None,
    panel_ids:  frozenset[str],
) -> np.ndarray | None:
    """
    Boolean [G] mask marking which columns of the genomics matrix correspond
    to a must-keep gene panel (matched by exact Ensembl gene ID). gene_names
    must be aligned 1:1 with the genomics_features columns. Returns None if
    gene_names is not provided — the whitelist simply cannot be applied.
    """
    if gene_names is None:
        return None
    return np.array([g in panel_ids for g in gene_names], dtype=bool)


# Leakage-free genomics transformer
class GenomicsTransformer:
    """
    Leakage-free genomics preprocessing, fitted on TRAINING data only.

    Pipeline (in the requested order):
        1. log1p        — compress the heavy-tailed TPM distribution
        2. variance     — drop genes whose log1p variance <= var_threshold
                           (a FLOOR only: drops near-constant genes, nothing
                           more)
        3. relevance    — IF supervised_top_k is set and a label is given,
                           score EVERY floor-surviving gene (not just a
                           variance-capped subset) with a train-only ANOVA
                           F-test against the PAM50 label — this is O(N*G),
                           cheap even for the full gene universe. Otherwise,
                           fall back to using variance as the ranking score
                           (unsupervised).
        2b. top-K cap   — keep at most top_k_genes, ranked by the step-3
                           score (F-score if supervised, else variance).
                           This is purely a computational cap so the O(G^2)
                           correlation matrix in step 4 stays tractable — it
                           no longer gatekeeps relevance, since it is applied
                           AFTER the F-test when supervised.
        4. correlation  — among survivors, drop one gene from any pair whose
                           |Pearson r| > corr_threshold, keeping whichever
                           gene ranks higher on the step-3 score. This is the
                           FCBF ordering: relevance first, then redundancy —
                           when supervised, a highly discriminative gene is
                           never dropped just because some higher-variance,
                           label-irrelevant gene happened to be correlated
                           with it.
        5. top-K        — optional: among survivors, keep only the top
                           supervised_top_k genes by the step-3 F-score
        6. standardize  — zero-mean / unit-variance per retained gene

    All statistics (variance, correlation, F-scores, mean, std) are computed
    ONLY from training patients that actually HAVE genomics
    (modality_mask[0] == 1). Patients with a missing genomics modality are
    zero-filled again after transform so the "missing == zeros" contract
    relied on by the model's `genomics * g_mask` masking and by the dataset's
    non-zero-gene noise augmentation stays intact.
    """

    def __init__(
        self,
        var_threshold:  float = GENOMICS_VAR_THRESHOLD,
        corr_threshold: float | None = GENOMICS_CORR_THRESHOLD,
        top_k_genes:       int | None = GENOMICS_TOP_K_GENES,
        supervised_top_k:  int | None = GENOMICS_SUPERVISED_TOP_K,
        must_keep_mask:    np.ndarray | None = None,
    ) -> None:
        self.var_threshold:  float = var_threshold
        self.corr_threshold: float | None = corr_threshold
        self.top_k_genes:      int | None = top_k_genes
        self.supervised_top_k: int | None = supervised_top_k
        #: bool [G_in], optional — genes that bypass the variance floor,
        #: GENOMICS_TOP_K_GENES cap, and correlation pruning entirely (e.g.
        #: the official PAM50 panel). GENOMICS_TOP_K_GENES / supervised_top_k
        #: then govern only how many ADDITIONAL genes are picked beyond this
        #: guaranteed set.
        self.must_keep_mask: np.ndarray | None = must_keep_mask
        self.keep_mask_: np.ndarray | None = None     # bool [G_in] genes retained
        self.scaler_:    StandardScaler | None = None
        self.n_in_:         int | None = None
        self.n_after_var_:  int | None = None           # genes kept after step 2
        self.n_after_corr_: int | None = None           # genes kept after step 4
        self.n_out_:        int | None = None           # genes kept after step 5 (final)
        self.n_must_keep_:  int = 0                     # genes forced in via must_keep_mask
        self.used_relevance_ordering_: bool = False     # True = F-score-first FCBF order

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "GenomicsTransformer":
        """
        X: float32 [N_present, G] — RAW TPM from genomics-present TRAIN patients.
        y: int [N_present] — PAM50 label per row, required only when
           supervised_top_k is set (step 4).
        """
        X = X.astype(np.float32)
        self.n_in_ = int(X.shape[1])

        must_keep = (
            self.must_keep_mask.astype(bool)
            if self.must_keep_mask is not None
            else np.zeros(self.n_in_, dtype=bool)
        )
        if must_keep.shape[0] != self.n_in_:
            raise ValueError(
                f"must_keep_mask length ({must_keep.shape[0]}) does not match "
                f"the gene universe ({self.n_in_})."
            )
        self.n_must_keep_ = int(must_keep.sum())

        X_log = np.log1p(X)                       # 1. log1p
        var   = X_log.var(axis=0)                 # 2. variance on log1p space
        var_mask = (var > self.var_threshold) | must_keep  # floor, bypassed by must-keep

        # Guard: never drop every gene.
        if not var_mask.any():
            log.warning(
                f"  Variance threshold {self.var_threshold} would drop ALL genes; "
                "keeping all genes instead."
            )
            var_mask = np.ones(self.n_in_, dtype=bool)

        # 3. relevance score for ordering the redundancy filter below.
        # FCBF-style: rank by relevance (train-only ANOVA F-test vs the PAM50
        # label) BEFORE pruning redundant/correlated genes, so a
        # highly-discriminative gene never gets discarded just because a
        # higher-variance but label-irrelevant gene happened to be
        # correlated with it. Falls back to variance ordering when no
        # supervised selection is requested (label-free pruning).
        self.used_relevance_ordering_ = (
            self.supervised_top_k is not None and y is not None
        )
        if self.used_relevance_ordering_:
            # Score EVERY variance-floor-surviving gene (cheap: O(N*G), unlike
            # the O(G^2) correlation matrix below) so a discriminative-but-
            # modest-variance gene is never excluded by a purely unsupervised
            # variance ranking before the label ever gets consulted.
            var_idx = np.flatnonzero(var_mask)
            f_raw, _ = f_classif(X_log[:, var_idx], y)
            rank_score = np.full(self.n_in_, -1.0, dtype=np.float32)
            rank_score[var_idx] = np.nan_to_num(f_raw, nan=-1.0)

            # 2b. top-K cap for correlation-matrix tractability, applied by
            # RELEVANCE (not variance) now that we have it. The cap only
            # competes among NON-must-keep genes — must_keep genes always
            # survive, so the cap governs the size of the "extra" pool.
            if self.top_k_genes is not None:
                candidate_mask = var_mask & ~must_keep
                candidate_idx  = np.flatnonzero(candidate_mask)
                if candidate_idx.size > self.top_k_genes:
                    ranked   = candidate_idx[np.argsort(-rank_score[candidate_idx])]
                    cap_mask = np.zeros(self.n_in_, dtype=bool)
                    cap_mask[ranked[: self.top_k_genes]] = True
                    var_mask = cap_mask | must_keep
                else:
                    var_mask = candidate_mask | must_keep
        else:
            # Unsupervised: top-K cap by variance (original behaviour) —
            # variance is also the only ranking score we have for step 4.
            # As above, the cap only competes among NON-must-keep genes.
            if self.top_k_genes is not None:
                candidate_mask = var_mask & ~must_keep
                candidate_idx  = np.flatnonzero(candidate_mask)
                if candidate_idx.size > self.top_k_genes:
                    ranked   = candidate_idx[np.argsort(-var[candidate_idx])]
                    top_mask = np.zeros(self.n_in_, dtype=bool)
                    top_mask[ranked[: self.top_k_genes]] = True
                    var_mask = top_mask | must_keep
                else:
                    var_mask = candidate_mask | must_keep
            rank_score = var

        self.n_after_var_ = int(var_mask.sum())

        # 4. correlation-redundancy filter, ordered by rank_score above.
        # must-keep genes are seeded as already-kept: they are never dropped,
        # but candidates highly correlated with them are still excluded.
        if self.corr_threshold is not None and self.n_after_var_ > 1:
            var_idx        = np.flatnonzero(var_mask)
            must_keep_local = must_keep[var_idx]
            local_keep  = _select_uncorrelated(
                X_log[:, var_idx], rank_score[var_idx], self.corr_threshold,
                pre_kept=must_keep_local,
            )
            self.keep_mask_ = np.zeros(self.n_in_, dtype=bool)
            self.keep_mask_[var_idx[local_keep]] = True
        else:
            self.keep_mask_ = var_mask

        self.n_after_corr_ = int(self.keep_mask_.sum())

        # 5. optional top-K truncation by the step-3 F-score (supervised
        # only). As above, the budget applies only to the non-must-keep
        # survivors — must-keep genes are never truncated away.
        if self.supervised_top_k is not None and y is not None:
            non_must_keep_idx = np.flatnonzero(self.keep_mask_ & ~must_keep)
            if non_must_keep_idx.size > self.supervised_top_k:
                top_local = non_must_keep_idx[
                    np.argsort(-rank_score[non_must_keep_idx])[: self.supervised_top_k]
                ]
                supervised_mask = must_keep.copy()
                supervised_mask[top_local] = True
                self.keep_mask_ = supervised_mask

        self.n_out_ = int(self.keep_mask_.sum())
        X_sel = X_log[:, self.keep_mask_]
        self.scaler_ = StandardScaler().fit(X_sel)   # 5. standardize
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.keep_mask_ is None or self.scaler_ is None:
            raise RuntimeError("GenomicsTransformer has not been fitted.")
        X_log = np.log1p(X.astype(np.float32))
        X_sel = X_log[:, self.keep_mask_]
        return self.scaler_.transform(X_sel).astype(np.float32)

    def fit_transform(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


def _extract_genomics_matrix(samples: list[dict]) -> np.ndarray:
    """Stack genomics_features from a list of samples into [N, G]."""
    return np.stack([s["genomics_features"].astype(np.float32) for s in samples])


def _genomics_present_mask(samples: list[dict]) -> np.ndarray:
    """Boolean [N]: True where the patient actually has genomics (modality_mask[0])."""
    # modality_mask layout is (genomics, image, clinical)
    return np.array([bool(s["modality_mask"][0]) for s in samples])


def fit_genomics_transformer(
    train_samples: list[dict],
    var_threshold: float,
    corr_threshold: float | None = GENOMICS_CORR_THRESHOLD,
    top_k_genes: int | None = GENOMICS_TOP_K_GENES,
    supervised_top_k: int | None = GENOMICS_SUPERVISED_TOP_K,
    must_keep_mask: np.ndarray | None = None,
) -> GenomicsTransformer:
    """
    Fit the GenomicsTransformer on TRAINING genomics-present patients only.
    """
    X       = _extract_genomics_matrix(train_samples)
    present = _genomics_present_mask(train_samples)
    labels  = np.array([int(s["label"]) for s in train_samples])
    n_present = int(present.sum())

    if n_present == 0:
        log.warning(
            "  No training patient has genomics present — "
            "fitting GenomicsTransformer on all (zero) rows."
        )
        X_fit = X
        y_fit = labels if supervised_top_k is not None else None
    else:
        X_fit = X[present]
        y_fit = labels[present] if supervised_top_k is not None else None

    supervised_active = supervised_top_k is not None
    log.info(
        f"Fitting GenomicsTransformer on {X_fit.shape[0]} genomics-present "
        f"train patients × {X_fit.shape[1]} genes "
        + (
            f"(log1p → var>{var_threshold} floor → ANOVA F-test on ALL survivors "
            f"→ top_k={top_k_genes} by F-score → corr>{corr_threshold} "
            f"(relevance order) → supervised_top_k={supervised_top_k} → standardize)"
            if supervised_active else
            f"(log1p → var>{var_threshold} → top_k={top_k_genes} by variance → "
            f"corr>{corr_threshold} (variance order) → standardize)"
        )
    )
    tf = GenomicsTransformer(
        var_threshold, corr_threshold, top_k_genes, supervised_top_k, must_keep_mask
    ).fit(X_fit, y_fit)
    cap_desc = "by F-score" if tf.used_relevance_ordering_ else "by variance"
    log.info(
        f"  Variance floor + top-K cap ({cap_desc}) kept {tf.n_after_var_}/{tf.n_in_} "
        f"genes ({tf.n_in_ - tf.n_after_var_} dropped)"
    )
    if corr_threshold is not None:
        order_desc = (
            "relevance-first FCBF order, i.e. train-only ANOVA F-score"
            if tf.used_relevance_ordering_ else "variance order (unsupervised)"
        )
        log.info(
            f"  Correlation filter (|r|>{corr_threshold}, {order_desc}) kept "
            f"{tf.n_after_corr_}/{tf.n_after_var_} genes "
            f"({tf.n_after_var_ - tf.n_after_corr_} further dropped as redundant)"
        )
    if supervised_top_k is not None and tf.n_out_ < tf.n_after_corr_:
        log.info(
            f"  Supervised ANOVA F-test top-K kept {tf.n_out_}/{tf.n_after_corr_} "
            f"genes (top {supervised_top_k} by train-only F-score vs PAM50 label)"
        )
    if tf.n_must_keep_ > 0:
        log.info(
            f"  Must-keep whitelist: {tf.n_must_keep_} genes forced into the final "
            "selection regardless of variance/top-K/correlation filtering"
        )
    return tf


def apply_genomics_transformer(
    samples: list[dict],
    transformer: GenomicsTransformer,
    split_name: str,
) -> list[dict]:
    """
    Apply the ALREADY-FITTED genomics transformer to a list of samples.
    Missing-genomics patients are re-zeroed to the NEW reduced dimension so the
    "missing == zeros" contract holds. No fitting occurs here.
    """
    X       = _extract_genomics_matrix(samples)
    present = _genomics_present_mask(samples)
    log.info(
        f"Transforming {split_name} genomics {X.shape} → "
        f"({X.shape[0]}, {transformer.n_out_})  "
        "(log1p → select → standardize, no re-fitting)"
    )
    X_t = transformer.transform(X)          # [N, G_out]
    X_t[~present] = 0.0                      # keep missing modality == zeros

    transformed = []
    for i, s in enumerate(samples):
        new_s = dict(s)                          # shallow copy of the dict
        new_s["genomics_features"] = X_t[i]     # replace only genomics vec
        transformed.append(new_s)
    return transformed



# Overlap / leakage checks


def _patient_ids(samples: list[dict]) -> set[str]:
    return {s["patient_id"] for s in samples}


def assert_no_overlap(
    train: list[dict],
    val:   list[dict],
    test:  list[dict],
) -> None:
    """
    Hard check: raise LeakageError if any patient appears in more than one
    split.  This is called before writing any pkl file.
    """
    train_ids = _patient_ids(train)
    val_ids   = _patient_ids(val)
    test_ids  = _patient_ids(test)

    tv = train_ids & val_ids
    tt = train_ids & test_ids
    vt = val_ids   & test_ids

    violations = []
    if tv:
        violations.append(f"Train ∩ Val  = {len(tv)} patients: {sorted(tv)[:5]}")
    if tt:
        violations.append(f"Train ∩ Test = {len(tt)} patients: {sorted(tt)[:5]}")
    if vt:
        violations.append(f"Val   ∩ Test = {len(vt)} patients: {sorted(vt)[:5]}")

    if violations:
        raise LeakageError(
            "PATIENT OVERLAP DETECTED — split integrity violated:\n"
            + "\n".join(violations)
        )

    log.info("✓ No patient overlap between train / val / test splits.")


def assert_label_coverage(
    train: list[dict],
    val:   list[dict],
    test:  list[dict],
) -> None:
    """Warn if any PAM50 class is absent from a split (not fatal, just logged)."""
    for name, split in [("train", train), ("val", val), ("test", test)]:
        present = {s["label"] for s in split}
        missing = set(range(NUM_CLASSES)) - present
        if missing:
            missing_names = [PAM50_CLASSES[i] for i in sorted(missing)]
            log.warning(f"  Split '{name}' is missing classes: {missing_names}")
        else:
            log.info(f"  Split '{name}': all {NUM_CLASSES} PAM50 classes present.")


# Metadata + fingerprinting

def _pkl_fingerprint(path: Path) -> str:
    """SHA-256 of the pkl file — used to detect silent pkl mutations."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _label_distribution(samples: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {c: 0 for c in PAM50_CLASSES}
    for s in samples:
        counts[PAM50_CLASSES[s["label"]]] += 1
    return counts


def write_split_metadata(
    out_dir:       Path,
    source_pkl:    Path,
    train:         list[dict],
    val:           list[dict],
    test:          list[dict],
    seed:          int,
    train_frac:    float,
    val_frac:      float,
) -> None:
    meta: dict[str, Any] = {
        "split_seed":         seed,
        "train_frac":         train_frac,
        "val_frac":           val_frac,
        "test_frac":          round(1.0 - train_frac - val_frac, 6),
        "source_pkl":         str(source_pkl.resolve()),
        "source_fingerprint": _pkl_fingerprint(source_pkl),
        "n_train":            len(train),
        "n_val":              len(val),
        "n_test":             len(test),
        "n_total":            len(train) + len(val) + len(test),
        "train_label_dist":   _label_distribution(train),
        "val_label_dist":     _label_distribution(val),
        "test_label_dist":    _label_distribution(test),
        "train_patient_ids":  sorted(_patient_ids(train)),
        "val_patient_ids":    sorted(_patient_ids(val)),
        "test_patient_ids":   sorted(_patient_ids(test)),
    }
    meta_path = out_dir / SPLIT_META
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2)
    log.info(f"Split metadata written → {meta_path}")



# Persistence helpers
def _save_pkl(obj: Any, path: Path) -> None:
    with open(path, "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    log.info(f"  Saved {path.name}  ({path.stat().st_size / 1024:.1f} KB)")


def _load_pkl(path: Path) -> Any:
    with open(path, "rb") as fh:
        return pickle.load(fh)


# Guard: refuse to overwrite without --force
def _check_existing_splits(out_dir: Path, force: bool) -> None:
    existing = [out_dir / f for f in (TRAIN_PKL, VAL_PKL, TEST_PKL, SPLIT_META)
                if (out_dir / f).exists()]
    if existing and not force:
        names = [p.name for p in existing]
        raise FileExistsError(
            f"Split files already exist in {out_dir}: {names}\n"
            "Pass --force to overwrite (this invalidates all existing checkpoints)."
        )
    if existing and force:
        log.warning(
            "WARNING: --force passed. Existing split files will be overwritten. "
            "All previously trained checkpoints that relied on the old split are "
            "now INVALID and must be retrained."
        )


# Main pipeline
def prepare_splits(
    source_pkl: Path,
    out_dir:    Path,
    force:      bool = False,
    var_threshold:  float = GENOMICS_VAR_THRESHOLD,
    corr_threshold: float | None = GENOMICS_CORR_THRESHOLD,
    top_k_genes: int | None = GENOMICS_TOP_K_GENES,
    supervised_top_k: int | None = GENOMICS_SUPERVISED_TOP_K,
    genomics_gene_names: Path | None = None,
) -> None:
    """
    Full pipeline:
      1. Load raw samples.
      2. Stratified split.
      3. Overlap check.
      4. Fit imputer + scaler on train only.
      5. Apply transformers to all three splits.
      6. Save pkl files, transformers, and metadata.
    """
    _check_existing_splits(out_dir, force)
    out_dir.mkdir(parents=True, exist_ok=True)

    #1. Load 
    log.info(f"Loading raw samples from {source_pkl}")
    raw_samples = _load_pkl(source_pkl)
    log.info(f"  {len(raw_samples)} patients loaded")

    #2. Stratified split 
    log.info(
        f"Stratified split (seed={SPLIT_SEED}, "
        f"train={TRAIN_FRAC:.0%}, val={VAL_FRAC:.0%}, "
        f"test={1-TRAIN_FRAC-VAL_FRAC:.0%})"
    )
    train_raw, val_raw, test_raw = stratified_split(
        raw_samples, TRAIN_FRAC, VAL_FRAC, SPLIT_SEED
    )
    log.info(
        f"  Sizes — train: {len(train_raw)}, "
        f"val: {len(val_raw)}, test: {len(test_raw)}"
    )

    #3. Overlap / coverage checks 
    assert_no_overlap(train_raw, val_raw, test_raw)
    assert_label_coverage(train_raw, val_raw, test_raw)

    # 4. Fit transformers on TRAINING data ONLY (clinical + genomics)
    log.info("Fitting clinical transformers on TRAINING data only …")
    imputer, scaler = fit_clinical_transformers(train_raw)

    log.info("Fitting genomics transformer on TRAINING data only …")
    must_keep_mask = None
    if GENOMICS_MUST_KEEP_PAM50_PANEL:
        if genomics_gene_names is not None:
            gene_names = np.load(genomics_gene_names, allow_pickle=True).tolist()
            train_genomics_dim = train_raw[0]["genomics_features"].shape[0]
            if len(gene_names) != train_genomics_dim:
                log.warning(
                    f"  --genomics_gene_names has {len(gene_names)} genes but the "
                    f"genomics feature vector has {train_genomics_dim} — cannot "
                    "align them; PAM50 must-keep whitelist disabled for this run."
                )
            else:
                must_keep_mask = build_must_keep_mask(gene_names, PAM50_PANEL_ENSEMBL_IDS)
                log.info(
                    f"  PAM50 must-keep whitelist: {int(must_keep_mask.sum())}/"
                    f"{len(PAM50_PANEL_ENSEMBL_IDS)} official panel genes found in "
                    "the gene universe — will be forced into the final selection"
                )
        else:
            log.warning(
                "  GENOMICS_MUST_KEEP_PAM50_PANEL is True but --genomics_gene_names "
                "was not provided — the PAM50 must-keep whitelist is disabled for "
                "this run (variance/correlation/F-test selection only)."
            )

    genomics_tf = fit_genomics_transformer(
        train_raw, var_threshold, corr_threshold, top_k_genes, supervised_top_k,
        must_keep_mask=must_keep_mask,
    )

    #5. Apply to all three splits (transform-only for val / test)
    log.info("Applying clinical transformers to all splits …")
    train_scaled = apply_clinical_transformers(train_raw, imputer, scaler, "train")
    val_scaled   = apply_clinical_transformers(val_raw,   imputer, scaler, "val")
    test_scaled  = apply_clinical_transformers(test_raw,  imputer, scaler, "test")

    log.info("Applying genomics transformer to all splits …")
    train_scaled = apply_genomics_transformer(train_scaled, genomics_tf, "train")
    val_scaled   = apply_genomics_transformer(val_scaled,   genomics_tf, "val")
    test_scaled  = apply_genomics_transformer(test_scaled,  genomics_tf, "test")

    #6. Save 
    log.info("Saving split files …")
    _save_pkl(train_scaled, out_dir / TRAIN_PKL)
    _save_pkl(val_scaled,   out_dir / VAL_PKL)
    _save_pkl(test_scaled,  out_dir / TEST_PKL)
    _save_pkl(imputer,      out_dir / IMPUTER_PKL)
    _save_pkl(scaler,       out_dir / SCALER_PKL)
    _save_pkl(genomics_tf,  out_dir / GENOMICS_TRANSFORMER_PKL)

    write_split_metadata(
        out_dir    = out_dir,
        source_pkl = source_pkl,
        train      = train_scaled,
        val        = val_scaled,
        test       = test_scaled,
        seed       = SPLIT_SEED,
        train_frac = TRAIN_FRAC,
        val_frac   = VAL_FRAC,
    )

    #Audit report
    log.info("=" * 64)
    log.info("SPLIT PREPARATION COMPLETE")
    log.info("=" * 64)
    log.info(f"  Source      : {source_pkl}")
    log.info(f"  Output dir  : {out_dir}")
    log.info(f"  Split seed  : {SPLIT_SEED}")
    log.info(f"  Train size  : {len(train_scaled)}")
    log.info(f"  Val size    : {len(val_scaled)}")
    log.info(f"  Test size   : {len(test_scaled)}")
    log.info("  Label distribution:")
    for name, dist in [
        ("train", _label_distribution(train_scaled)),
        ("val",   _label_distribution(val_scaled)),
        ("test",  _label_distribution(test_scaled)),
    ]:
        dist_str = "  ".join(f"{k}={v}" for k, v in dist.items())
        log.info(f"    {name:<6}: {dist_str}")
    log.info("  Scaler      : fitted on train only, saved to clinical_scaler.pkl")
    log.info("  Imputer     : fitted on train only, saved to clinical_imputer.pkl")
    log.info(
        f"  Genomics    : log1p → var>{var_threshold}/top_k={top_k_genes} "
        f"({genomics_tf.n_after_var_}/{genomics_tf.n_in_}) → corr>{corr_threshold} "
        f"({genomics_tf.n_after_corr_}/{genomics_tf.n_after_var_}) → "
        f"supervised_top_k={supervised_top_k} ({genomics_tf.n_out_}/{genomics_tf.n_after_corr_}) "
        f"→ standardize (must-keep PAM50 genes: {genomics_tf.n_must_keep_}), "
        "fitted on train only, saved to genomics_transformer.pkl"
    )
    log.info("  ✓  No patient overlap across splits")
    log.info("  ✓  Clinical features scaled without val/test leakage")
    log.info("  ✓  Genomics log1p/selection/scaling fitted on train only (no leakage)")
    log.info("=" * 64)



# CLI
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Prepare leakage-free train/val/test splits for the PAM50 pipeline. "
            "Run this ONCE before training."
        )
    )
    p.add_argument(
        "--pkl", type=Path, required=True,
        help="Path to multimodal_samples.pkl produced by preprocess_multimodal.py",
    )
    p.add_argument(
        "--out", type=Path, required=True,
        help="Directory where split pkl files and metadata will be written",
    )
    p.add_argument(
        "--force", action="store_true",
        help=(
            "Overwrite existing split files. "
            "WARNING: invalidates all checkpoints trained on the old split."
        ),
    )
    p.add_argument(
        "--genomics_var_threshold", type=float, default=GENOMICS_VAR_THRESHOLD,
        help=(
            "Drop genes whose log1p variance (train only) is <= this value, "
            f"before standardization. Default: {GENOMICS_VAR_THRESHOLD}. "
            "0.0 = drop only constant genes; raise for more aggressive reduction."
        ),
    )
    p.add_argument(
        "--genomics_corr_threshold", type=float, default=GENOMICS_CORR_THRESHOLD,
        help=(
            "After variance/top-K filtering, drop one gene from any pair whose "
            "|Pearson r| (log1p, train only) exceeds this value, keeping "
            "whichever gene ranks higher (by ANOVA F-score if "
            "--genomics_supervised_top_k is set, else by variance). "
            f"Default: {GENOMICS_CORR_THRESHOLD}. Pass a value >= 1.0 to disable."
        ),
    )
    p.add_argument(
        "--genomics_top_k_genes", type=int, default=GENOMICS_TOP_K_GENES,
        help=(
            "Computational cap so the correlation matrix stays tractable: keep "
            "at most this many genes after the variance floor, ranked by "
            "train-only log1p variance (unsupervised) OR by train-only ANOVA "
            "F-score if --genomics_supervised_top_k is set (the F-test runs on "
            f"ALL floor-surviving genes first). Default: {GENOMICS_TOP_K_GENES}. "
            "Pass 0 or omit via the Python API (None) to disable."
        ),
    )
    p.add_argument(
        "--genomics_supervised_top_k", type=int, default=GENOMICS_SUPERVISED_TOP_K,
        help=(
            "Optional: rank variance-surviving genes by a train-only ANOVA "
            "F-test against the PAM50 label, use that ranking to order the "
            "correlation-redundancy filter (FCBF-style: relevance first, then "
            "redundancy), then keep only the top-N genes by that F-score. "
            f"Default: {GENOMICS_SUPERVISED_TOP_K} (disabled)."
        ),
    )
    p.add_argument(
        "--genomics_gene_names", type=Path, default=None,
        help=(
            "Path to genomics_gene_names.npy (ENSG IDs aligned 1:1 with the "
            "genomics feature columns), produced by build_genomics_matrix.py. "
            "Required for the PAM50 must-keep gene whitelist "
            "(GENOMICS_MUST_KEEP_PAM50_PANEL in pipeline_config.py) to take "
            "effect — without it, the whitelist is skipped with a warning."
        ),
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    top_k = args.genomics_top_k_genes if args.genomics_top_k_genes not in (None, 0) else None
    prepare_splits(
        source_pkl          = args.pkl,
        out_dir             = args.out,
        force               = args.force,
        var_threshold       = args.genomics_var_threshold,
        corr_threshold      = args.genomics_corr_threshold,
        top_k_genes         = top_k,
        supervised_top_k    = args.genomics_supervised_top_k,
        genomics_gene_names = args.genomics_gene_names,
    )


if __name__ == "__main__":
    main()
