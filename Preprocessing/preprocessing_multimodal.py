"""
TCGA-BRCA multimodal preprocessing pipeline.

RAW, UNSCALED samples in multimodal_samples.pkl.
Scaling: prepare_splits.py AFTER splitting, fitted
exclusively on training patients.

Pipeline stages
Step 1: Genomics    : load TPM matrix
Step 2: Clinical    : either curated PanCanAtlas + IHC columns
                      (--patient_clinical_file / --ihc_file) or a generic
                      per-TSV merge (--clinical_dir); clean, impute (no scaling)
Step 3: Image       : load pre-extracted embeddings
Step 4: Labels      : map PAM50 strings → int
Step 5: Merge       : align by patient ID, zero-fill missing modalities
Step 6: Save        : multimodal_samples.pkl + multimodal_manifest.csv
"""

from __future__ import annotations

import argparse
import logging
import pickle
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline_config import PAM50_INT

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)


# Constants

TCGA_ID_RE   = re.compile(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})", re.IGNORECASE)
HCM_EXPT_RE  = re.compile(r"(HCM-[A-Z]+-\d+)",              re.IGNORECASE)

MISSING_TOKENS = {
    "--", "not reported", "not available",
    "[not available]", "[not applicable]",
    "[unknown]", "unknown", "",
}

PAM50_ALIASES = {
    "luminal a":     "LumA",  "luma":   "LumA",
    "luminal b":     "LumB",  "lumb":   "LumB",
    "her2-enriched": "Her2",  "her2":   "Her2",
    "basal-like":    "Basal", "basal":  "Basal",
    # Normal-like is still recognised here (so it can be logged and excluded
    # explicitly below) even though it is not one of PAM50_INT's 4 classes.
    "normal-like":   "Normal","normal": "Normal",
}

_PID_PRIORITY     = [
    "patient_id", "cases.submitter_id", "submitter_id",
    "bcr_patient_barcode", "barcode", "case_id", "case_submitter_id",
]
_SUBTYPE_PRIORITY = ["pam50", "pam50_subtype", "subtype", "subtype_call", "call"]

_NUMERIC_COERCE_THRESH  = 0.70
_DEFAULT_MAX_CATEGORIES = 20
#: Categories occurring in fewer than this fraction of patients are grouped
#: into a single "Other" bucket before one-hot encoding, so a handful of rare
#: values can't each spawn their own near-constant one-hot column.
_DEFAULT_RARE_CATEGORY_MIN_FREQ = 0.02

# Curated patient-level features from the TCGA PanCanAtlas patient clinical
# file. Used instead of --clinical_dir's generic per-TSV scan when
# --patient_clinical_file is supplied.
#
# FRACTION_GENOME_ALTERED, MUTATION_COUNT, TMB_NONSYNONYMOUS and
# ANEUPLOIDY_SCORE are deliberately excluded even though cBioPortal ships
# them in the same clinical_data.tsv export: they are WES/copy-number
# derived molecular summary statistics, not clinical data, and they
# correlate strongly with PAM50 subtype (e.g. Basal has high aneuploidy) —
# keeping them would blur the clinical/genomics modality boundary in
# robustness and ablation analyses.
PATIENT_CLINICAL_COLS: dict[str, list[str]] = {
    "numeric": [
        "AGE", "WEIGHT",
    ],
    "categorical": [
        "PATH_T_STAGE",
        "PATH_N_STAGE",
        "PATH_M_STAGE",
        "AJCC_PATHOLOGIC_TUMOR_STAGE",
        "RADIATION_THERAPY",
        "GENETIC_ANCESTRY_LABEL",
        "HISTOLOGICAL_GRADE",
        "CANCER_TYPE_DETAILED",
    ],
}

# IHC status columns from TCGA.BRCA.sampleMap/BRCA_clinicalMatrix — the
# strongest clinical predictors of PAM50 subtype (ER/PR/HER2 status).
IHC_COLS: list[str] = [
    "breast_carcinoma_estrogen_receptor_status",
    "breast_carcinoma_progesterone_receptor_status",
    "lab_proc_her2_neu_immunohistochemistry_receptor_status",
    "her2_immunohistochemistry_level_result",
    "er_level_cell_percentage_category",
    "menopause_status",
    "histological_type",
]

IHC_NUMERIC_COLS: list[str] = [
    "breast_carcinoma_immunohistochemistry_pos_cell_score",
    "lymph_node_examined_count",
    "initial_weight",
]

# Maps cBioPortal display-name headers → column IDs used in PATIENT_CLINICAL_COLS.
_CBIOPORTAL_COL_MAP: dict[str, str] = {
    "patient id":                                                               "PATIENT_ID",
    "diagnosis age":                                                            "AGE",
    "patient weight":                                                           "WEIGHT",
    "american joint committee on cancer metastasis stage code":                 "PATH_M_STAGE",
    "neoplasm disease lymph node stage american joint committee on cancer code": "PATH_N_STAGE",
    "american joint committee on cancer tumor stage code":                      "PATH_T_STAGE",
    "neoplasm disease stage american joint committee on cancer code":            "AJCC_PATHOLOGIC_TUMOR_STAGE",
    "radiation therapy":                                                        "RADIATION_THERAPY",
    "genetic ancestry label":                                                   "GENETIC_ANCESTRY_LABEL",
    "neoplasm histologic grade":                                                "HISTOLOGICAL_GRADE",
    "cancer type detailed":                                                     "CANCER_TYPE_DETAILED",
}



# Helpers
def extract_patient_id(s: str) -> str | None:
    """Return a recognised patient ID (TCGA or HCM-EXPT) from a filename or path string."""
    s = str(s)
    for pattern in (TCGA_ID_RE, HCM_EXPT_RE):
        m = pattern.search(s)
        if m:
            return m.group(1).upper()
    return None


def _try_load_torch(path: Path) -> np.ndarray | None:
    try:
        import torch
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(obj, torch.Tensor):
            return obj.numpy()
        if isinstance(obj, dict):
            tensors = [v for v in obj.values() if isinstance(v, torch.Tensor)]
            if len(tensors) == 1:
                return tensors[0].numpy()
    except Exception as exc:
        log.warning(f"  Could not load {path.name} as torch tensor: {exc}")
    return None



# Step 1 Genomics
def _patient_id_col(df: pd.DataFrame) -> str | None:
    """Return the first column that looks like a patient ID column."""
    candidates = [
        "patient_id", "cases.submitter_id", "submitter_id",
        "bcr_patient_barcode", "barcode", "case_id",
    ]
    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c in lower:
            return lower[c]
    return None


def load_genomics(genomics_dir: Path, top_k_genes: int | None = None) -> tuple[np.ndarray, list[str], list[str]]:
    """
    Load the RAW pre-processed genomics matrix.
    Returns (matrix [P, G], patient_ids [P], gene_names [G]).

    LEAKAGE PREVENTION
    ------------------
    No gene selection, log1p, or scaling happens here. Computing gene variance
    over the full cohort (train + val + test) before the split would leak
    val/test information into feature selection. All genomics preprocessing
    (log1p -> variance-threshold selection -> standardization) is now fitted on
    the TRAINING split only inside prepare_splits.py (GenomicsTransformer).
    """
    if top_k_genes is not None:
        raise RuntimeError(
            "load_genomics() no longer performs variance-based gene selection.\n"
            "It used to compute gene variance over ALL patients (train+val+test) "
            "before the split, which leaks information into feature selection.\n"
            "Genomics selection + log1p + standardization are now fitted "
            "train-only in prepare_splits.py. Remove --top_k_genes and instead "
            "use prepare_splits.py --genomics_var_threshold."
        )
    #NPY matrix + patient-ID sidecar
    mat_path  = genomics_dir / "genomics_matrix.npy"
    pid_path  = genomics_dir / "genomics_patient_ids.npy"
    gene_path = genomics_dir / "genomics_gene_names.npy"

    if mat_path.exists() and pid_path.exists():
        matrix = np.load(mat_path)
        pids   = np.load(pid_path, allow_pickle=True).tolist()
        genes  = (
            np.load(gene_path, allow_pickle=True).tolist()
            if gene_path.exists()
            else [f"gene_{i}" for i in range(matrix.shape[1])]
        )
        if top_k_genes is not None and top_k_genes < matrix.shape[1]:
            raise RuntimeError(
                "top_k_genes selection is disabled here to prevent leakage; "
                "use prepare_splits.py --genomics_var_threshold instead."
            )
        log.info(f"Genomics (npy): {matrix.shape[0]} patients, {matrix.shape[1]} features (RAW)")
        return matrix, pids, genes

    #Single matrix TSV (rows=patients) 
    for tsv_name in ("genomics_matrix.tsv", "genomics.tsv"):
        tsv_path = genomics_dir / tsv_name
        if tsv_path.exists():
            df  = pd.read_csv(tsv_path, sep="\t", index_col=0)
            pid_col = _patient_id_col(df.reset_index())
            if pid_col is not None:
                df = pd.read_csv(tsv_path, sep="\t")
                pids  = df[pid_col].apply(
                    lambda x: extract_patient_id(str(x)) or str(x)
                ).tolist()
                df = df.drop(columns=[pid_col])
            else:
                # First column was used as index — it IS the patient IDs
                pids  = [extract_patient_id(str(i)) or str(i) for i in df.index]
            genes  = df.columns.tolist()
            matrix = df.values.astype(np.float32)
            log.info(
                f"Genomics (tsv matrix '{tsv_name}'): "
                f"{matrix.shape[0]} patients, {matrix.shape[1]} features"
            )
            return matrix, pids, genes

    #Per-patient .npy files 
    npy_files = sorted(genomics_dir.glob("*.npy"))
    if npy_files:
        pids, vecs = [], []
        for f in npy_files:
            pid = extract_patient_id(f.stem)
            if pid is None:
                continue
            pids.append(pid)
            vecs.append(np.load(f))
        if vecs:
            matrix = np.stack(vecs)
            genes  = [f"gene_{i}" for i in range(matrix.shape[1])]
            log.info(
                f"Genomics (per-patient npy): "
                f"{matrix.shape[0]} patients, {matrix.shape[1]} features"
            )
            return matrix, pids, genes

    #Per-patient .tsv files 
    tsv_files = sorted(genomics_dir.glob("*.tsv"))
    if tsv_files:
        pids, vecs, genes = [], [], None
        for f in tsv_files:
            pid = extract_patient_id(f.stem)
            if pid is None:
                continue
            df = pd.read_csv(f, sep="\t", header=0)
            # Expect two columns: gene_id + value (any name)
            if df.shape[1] == 2:
                if genes is None:
                    genes = df.iloc[:, 0].tolist()
                vec = pd.to_numeric(df.iloc[:, 1], errors="coerce").fillna(0).values.astype(np.float32)
            elif df.shape[1] == 1:
                if genes is None:
                    genes = [f"gene_{i}" for i in range(len(df))]
                vec = pd.to_numeric(df.iloc[:, 0], errors="coerce").fillna(0).values.astype(np.float32)
            else:
                log.warning(f"  Skipping {f.name}: unexpected shape {df.shape}")
                continue
            pids.append(pid)
            vecs.append(vec)
        if vecs:
            matrix = np.stack(vecs)
            genes  = genes or [f"gene_{i}" for i in range(matrix.shape[1])]
            log.info(
                f"Genomics (per-patient tsv): "
                f"{matrix.shape[0]} patients, {matrix.shape[1]} features"
            )
            return matrix, pids, genes

    raise FileNotFoundError(
        f"No genomics data found in {genomics_dir}.\n"
        "Expected one of:\n"
        "  • genomics_matrix.npy + genomics_patient_ids.npy\n"
        "  • genomics_matrix.tsv  (rows=patients, first col=patient_id)\n"
        "  • <TCGA-XX-XXXX>.npy per patient\n"
        "  • <TCGA-XX-XXXX>.tsv per patient (2 cols: gene_id, value)"
    )



# Step 2 Clinical
def load_clinical_tables(clinical_dir: Path) -> dict[str, pd.DataFrame]:
    tables = {}
    for tsv in sorted(clinical_dir.glob("*.tsv")):
        df = pd.read_csv(tsv, sep="\t", dtype=str, low_memory=False)
        tables[tsv.stem] = df
        log.info(f"  Loaded {tsv.name}: {df.shape}")
    if not tables:
        raise FileNotFoundError(f"No TSV files found in {clinical_dir}")
    return tables


def clean_clinical_values(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].str.strip()
            df[col].replace({tok: np.nan for tok in MISSING_TOKENS}, inplace=True)
    return df


def _coerce_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.select_dtypes(include="object").columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        non_null  = df[col].notna().sum()
        if non_null == 0:
            continue
        if converted.notna().sum() / non_null >= _NUMERIC_COERCE_THRESH:
            df[col] = converted
    return df


def _looks_like_patient_id_col(df: pd.DataFrame, col: str, min_match_frac: float = 0.8) -> bool:
    """
    True if a sample of `col`'s values actually look like TCGA/HCM barcodes.

    Some TCGA exports (e.g. Xena's BRCA_clinicalMatrix) have a column
    literally named "patient_id" that holds only the last 4-char suffix of
    the barcode ("AAAU") rather than the full "TCGA-XX-XXXX" — matching on
    column NAME alone silently picks that column, which then fails to join
    against any other table's full-barcode patient_id column (zero overlap).
    Validating the VALUES catches this before it causes a silent join failure.
    """
    sample = df[col].dropna().astype(str).head(10).tolist()
    if not sample:
        return False
    hits = sum(1 for v in sample if TCGA_ID_RE.match(v) or HCM_EXPT_RE.match(v))
    return (hits / len(sample)) >= min_match_frac


def _resolve_patient_id_col(df: pd.DataFrame) -> str | None:
    lower_map = {c.lower(): c for c in df.columns}
    for candidate in _PID_PRIORITY:
        col = None
        if candidate in df.columns:
            col = candidate
        elif candidate in lower_map:
            col = lower_map[candidate]
        if col is not None and _looks_like_patient_id_col(df, col):
            return col
    for col in df.columns:
        if _looks_like_patient_id_col(df, col):
            return col
    return None


def _primary_tumor_priority(df: pd.DataFrame) -> pd.Series | None:
    """
    bool Series, True where the row is a Primary Tumor sample, based on
    'sample_type' (preferred, human-readable) or 'sample_type_id' (TCGA code
    '01' = Primary Tumor, '06' = Metastatic, '11' = Solid Tissue Normal — may
    already have been numeric-coerced to 1.0 by _coerce_numeric_columns by
    the time this runs). Returns None if neither column is present.
    """
    if "sample_type" in df.columns:
        return df["sample_type"].astype(str).str.strip().str.lower() == "primary tumor"
    if "sample_type_id" in df.columns:
        def _is_01(v: object) -> bool:
            if pd.isna(v):
                return False
            s = str(v).strip()
            try:
                return int(float(s)) == 1
            except ValueError:
                return s == "01"
        return df["sample_type_id"].apply(_is_01)
    return None


def _aggregate_per_patient(df: pd.DataFrame, pid_col: str) -> pd.DataFrame:
    """
    Collapse multiple rows per patient into one.

    Numeric columns -> mean of non-null values.
    Other columns   -> first non-null value, by row order within the group.

    When a patient has more than one row (e.g. a matched Solid Tissue Normal
    sample alongside the Primary Tumor, as in Xena's BRCA_clinicalMatrix),
    rows are first sorted so the Primary Tumor row comes first within each
    group — ER/PR/HER2/histology fields from non-tumor tissue are not
    meaningful PAM50 predictors, so picking an arbitrary row would silently
    corrupt them for that patient.
    """
    df = df.copy()
    is_primary = _primary_tumor_priority(df)
    if is_primary is not None:
        n_multi = int(df[pid_col].duplicated(keep=False).sum())
        if n_multi:
            log.info(
                f"    {n_multi} rows belong to patients with >1 sample — "
                "preferring Primary Tumor rows for aggregation"
            )
        df = (
            df.assign(_is_primary=is_primary)
              .sort_values("_is_primary", ascending=False, kind="mergesort")
              .drop(columns="_is_primary")
        )

    numeric_cols = [
        c for c in df.columns
        if c != pid_col and pd.api.types.is_numeric_dtype(df[c])
    ]
    other_cols = [
        c for c in df.columns
        if c != pid_col and c not in numeric_cols
    ]
    agg_rules: dict = {c: "mean" for c in numeric_cols}
    agg_rules.update({
        c: (lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan)
        for c in other_cols
    })
    return df.groupby(pid_col, sort=True).agg(agg_rules).reset_index()


def _group_rare_categories(
    df: pd.DataFrame,
    cat_cols: list[str],
    min_freq: float,
) -> pd.DataFrame:
    """
    Replace categories occurring in fewer than `min_freq` of rows with "Other",
    per categorical column. Keeps one-hot encoding from spawning a near-constant
    column for every rare value (e.g. a handful of patients with an unusual
    histologic subtype). Applied before get_dummies, on the whole cohort — same
    leakage tolerance already accepted for numeric median imputation above
    (scaling/label-based selection still happens train-only downstream).
    """
    if min_freq <= 0 or not cat_cols:
        return df
    df = df.copy()
    n = len(df)
    for c in cat_cols:
        freq = df[c].value_counts(normalize=True, dropna=False)
        rare = freq[freq < min_freq].index
        if len(rare) == 0:
            continue
        df[c] = df[c].where(~df[c].isin(rare), "Other")
        log.info(
            f"    Grouped {len(rare)} rare categories in '{c}' into 'Other' "
            f"(< {min_freq:.1%} of {n} patients)"
        )
    return df


def encode_clinical_features_raw(
    df:             pd.DataFrame,
    pid_col:        str,
    max_categories: int = _DEFAULT_MAX_CATEGORIES,
    rare_category_min_freq: float = _DEFAULT_RARE_CATEGORY_MIN_FREQ,
) -> tuple[np.ndarray, list[str], list[str]]:
    """
    Returns (raw_unscaled_matrix [P, C], patient_ids [P], feature_names [C]).
    """
    df = df.copy()
    patient_ids = df[pid_col].tolist()
    df = df.drop(columns=[pid_col])

    # Drop near-constant / all-missing columns
    df = df.loc[:, df.notna().mean() > 0.01]
    df = df.loc[:, df.nunique(dropna=False) > 1]

    df = _coerce_numeric_columns(df)

    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()

    # Median impute numerics (whole cohort — OK, scaler fitted on train later)
    for c in num_cols:
        df[c] = df[c].fillna(df[c].median())
    for c in cat_cols:
        df[c] = df[c].fillna("UNK")

    # Group rare categories into "Other" BEFORE the cardinality cutoff below.
    # A column with e.g. 30 raw uniques where 25 occur in <2% of patients
    # each collapses to a handful of categories once bucketed — dropping it
    # for raw cardinality first would discard real signal that bucketing
    # would otherwise have rescued.
    df = _group_rare_categories(df, cat_cols, rare_category_min_freq)

    # Drop categoricals that are STILL high-cardinality after bucketing
    # (free-text / ID-like columns with many genuinely distinct values).
    high_card = [c for c in cat_cols if df[c].nunique(dropna=True) > max_categories]
    if high_card:
        log.info(
            f"  Dropping {len(high_card)} high-cardinality categoricals "
            f"(>{max_categories} unique after rare-bucketing): {high_card[:5]}"
            f"{'...' if len(high_card) > 5 else ''}"
        )
        cat_cols = [c for c in cat_cols if c not in high_card]
        df = df.drop(columns=high_card)

    # One-hot encode
    ohe = (
        pd.get_dummies(df[cat_cols], prefix=cat_cols, dtype=float)
        if cat_cols else pd.DataFrame(index=df.index)
    )

    # Numeric matrix — NOT scaled here
    num_matrix = (
        df[num_cols].values.astype(np.float32)
        if num_cols
        else np.zeros((len(df), 0), dtype=np.float32)
    )

    feature_names = num_cols + ohe.columns.tolist()
    matrix = (
        np.hstack([num_matrix, ohe.values.astype(np.float32)])
        if ohe.shape[1] > 0
        else num_matrix
    )
    return matrix.astype(np.float32), patient_ids, feature_names


def preprocess_clinical(
    clinical_dir:   Path,
    output_dir:     Path,
    max_categories: int = _DEFAULT_MAX_CATEGORIES,
    rare_category_min_freq: float = _DEFAULT_RARE_CATEGORY_MIN_FREQ,
) -> tuple[np.ndarray, list[str], list[str]]:
    """
    Full clinical pipeline — merge, clean, encode, save.
    Returns (raw_unscaled_matrix, pids, feature_names).
    Scaling happens later in prepare_splits.py.
    """
    # Fast-path: accept already-preprocessed .npy files (clinical_matrix.npy
    # or clinical_matrix_raw.npy) produced by a prior run.
    for mat_name in ("clinical_matrix.npy", "clinical_matrix_raw.npy"):
        mat_path  = clinical_dir / mat_name
        pid_path  = clinical_dir / "clinical_patient_ids.npy"
        feat_path = clinical_dir / "clinical_feature_names.npy"
        if mat_path.exists() and pid_path.exists():
            matrix = np.load(mat_path).astype(np.float32)
            pids   = np.load(pid_path, allow_pickle=True).tolist()
            feat_names = (
                np.load(feat_path, allow_pickle=True).tolist()
                if feat_path.exists()
                else [f"clin_{i}" for i in range(matrix.shape[1])]
            )
            log.info(
                f"Clinical (npy): {matrix.shape[0]} patients, "
                f"{matrix.shape[1]} features"
            )
            return matrix, pids, feat_names

    tables = load_clinical_tables(clinical_dir)
    merged: pd.DataFrame | None = None

    for name, df in tables.items():
        df = clean_clinical_values(df)
        pid_col = _resolve_patient_id_col(df)
        if pid_col is None:
            log.warning(f"  Skipping {name}: no patient ID column found")
            continue

        # Some TCGA exports (e.g. Xena's BRCA_clinicalMatrix) have an
        # unrelated column literally named "patient_id" that isn't usable as
        # a join key (see _resolve_patient_id_col) but is still present as
        # ordinary data. If the resolved key is a different column, move
        # that one out of the way first so the rename below doesn't collide.
        if pid_col != "patient_id" and "patient_id" in df.columns:
            df = df.rename(columns={"patient_id": "patient_id_raw"})

        df[pid_col] = df[pid_col].apply(
            lambda x: x[:12].upper() if isinstance(x, str) else x
        )
        non_pid = [c for c in df.columns if c != pid_col]
        df[non_pid] = _coerce_numeric_columns(df[non_pid])
        df = _aggregate_per_patient(df, pid_col)
        df = df.rename(columns={pid_col: "patient_id"})
        df.columns = [
            f"{name}__{c}" if c != "patient_id" else c for c in df.columns
        ]
        merged = df if merged is None else merged.merge(df, on="patient_id", how="outer")

    if merged is None or merged.empty:
        raise ValueError("Clinical merge produced no data.")

    log.info(
        f"Clinical merged: {merged.shape[0]} patients, "
        f"{merged.shape[1] - 1} raw features"
    )

    matrix, pids, feat_names = encode_clinical_features_raw(
        merged, "patient_id", max_categories=max_categories,
        rare_category_min_freq=rare_category_min_freq,
    )
    log.info(f"Clinical encoded (unscaled): {matrix.shape}")
    log.info("  NOTE: StandardScaler will be fitted on the training split "
             "only — see prepare_splits.py")

    np.save(output_dir / "clinical_matrix_raw.npy",      matrix)
    np.save(output_dir / "clinical_patient_ids.npy",     np.array(pids))
    np.save(output_dir / "clinical_feature_names.npy",   np.array(feat_names))
    return matrix, pids, feat_names


def load_ihc_features(ihc_path: Path) -> pd.DataFrame:
    """
    Load ER/PR/HER2 IHC status from TCGA.BRCA.sampleMap/BRCA_clinicalMatrix.

    File format: standard TSV, first column = 16-char sampleID
    (e.g. TCGA-3C-AAAU-01), truncated here to a 12-char patient_id.
    Returns a DataFrame indexed by patient_id, unscaled.
    """
    df = pd.read_csv(ihc_path, sep="\t", dtype=str, low_memory=False)
    df.columns = df.columns.str.strip()

    pid_col = "sampleID"
    if pid_col not in df.columns:
        pid_col = df.columns[0]

    df[pid_col] = df[pid_col].str[:12].str.upper()
    df = clean_clinical_values(df)

    available_cat = [c for c in IHC_COLS        if c in df.columns]
    available_num = [c for c in IHC_NUMERIC_COLS if c in df.columns]
    available     = available_cat + available_num

    missing = [c for c in IHC_COLS + IHC_NUMERIC_COLS if c not in df.columns]
    if missing:
        log.warning(f"IHC: columns not found: {missing}")
    if not available:
        log.warning("IHC: no usable columns found — skipping IHC merge")
        return pd.DataFrame()

    df = df[[pid_col] + available].copy()
    df = df.drop_duplicates(subset=pid_col)

    for c in available_cat:
        df[c] = df[c].fillna("UNK")
    for c in available_num:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.set_index(pid_col)
    log.info(
        f"IHC features: {len(df)} patients, {len(available)} columns "
        f"({len(available_cat)} categorical, {len(available_num)} numeric)"
    )
    return df


def load_patient_clinical_features(
    path:       Path,
    output_dir: Path,
    ihc_path:   Path | None = None,
) -> tuple[np.ndarray, list[str], list[str]]:
    """
    Curated TCGA PanCanAtlas patient clinical file (+ optional IHC file) →
    raw (unscaled) matrix. Numeric columns are median-imputed but NOT
    standardized — StandardScaler is fitted train-only in prepare_splits.py.

    Auto-detects PanCanAtlas ('#'-prefixed metadata rows) vs. flat cBioPortal
    exports (single display-name header row).
    """
    with open(path, encoding="utf-8") as fh:
        first_line = fh.readline()

    if first_line.startswith("#"):
        df = pd.read_csv(path, sep="\t", skiprows=4, dtype=str)
    else:
        df = pd.read_csv(path, sep="\t", dtype=str)
        rename_map = {
            col: _CBIOPORTAL_COL_MAP[col.strip().lower()]
            for col in df.columns
            if col.strip().lower() in _CBIOPORTAL_COL_MAP
        }
        if rename_map:
            df = df.rename(columns=rename_map)
            log.info(f"cBioPortal format detected: renamed {len(rename_map)} columns")

    df.columns = df.columns.str.strip()
    df = df[~df.iloc[:, 0].str.startswith("#", na=False)].copy()
    df = clean_clinical_values(df)

    pid_col = "PATIENT_ID"
    if pid_col not in df.columns:
        pid_col = _resolve_patient_id_col(df)
        if pid_col is None:
            raise ValueError(f"Cannot find patient-ID column in {path}")

    df[pid_col] = df[pid_col].str[:12].str.upper()
    df = df.drop_duplicates(subset=pid_col)

    want      = PATIENT_CLINICAL_COLS["numeric"] + PATIENT_CLINICAL_COLS["categorical"]
    available = [c for c in want if c in df.columns]
    missing   = [c for c in want if c not in df.columns]
    if missing:
        log.warning(f"Patient clinical: columns not found, skipping: {missing}")

    df          = df[[pid_col] + available].copy()
    patient_ids = df[pid_col].tolist()

    num_cols = [c for c in PATIENT_CLINICAL_COLS["numeric"]     if c in available]
    cat_cols = [c for c in PATIENT_CLINICAL_COLS["categorical"] if c in available]

    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        median = df[c].median()
        df[c] = df[c].fillna(0.0 if np.isnan(median) else median)

    for c in cat_cols:
        df[c] = df[c].fillna("UNK")

    ohe = (
        pd.get_dummies(df[cat_cols], prefix=cat_cols, dtype=float)
        if cat_cols
        else pd.DataFrame(index=df.index)
    )

    # Drop numeric columns that are still all-zero (were entirely NaN)
    valid_num_cols = [c for c in num_cols if df[c].std() > 0]
    if len(valid_num_cols) < len(num_cols):
        dropped = set(num_cols) - set(valid_num_cols)
        log.warning(f"Patient clinical: dropping all-NaN numeric columns: {dropped}")

    num_matrix = (
        df[valid_num_cols].values.astype(np.float32)
        if valid_num_cols
        else np.zeros((len(df), 0), dtype=np.float32)
    )

    feature_names = valid_num_cols + ohe.columns.tolist()
    matrix = (
        np.hstack([num_matrix, ohe.values.astype(np.float32)])
        if ohe.shape[1] > 0
        else num_matrix
    )

    if ihc_path is not None:
        ihc_df = load_ihc_features(ihc_path)
        if not ihc_df.empty:
            ihc_aligned = ihc_df.reindex(patient_ids)

            ihc_cat = [c for c in IHC_COLS        if c in ihc_aligned.columns]
            ihc_num = [c for c in IHC_NUMERIC_COLS if c in ihc_aligned.columns]

            parts:     list[np.ndarray] = []
            new_names: list[str]        = []

            if ihc_cat:
                cat_part = ihc_aligned[ihc_cat].fillna("UNK")
                ihc_ohe  = pd.get_dummies(cat_part, prefix=ihc_cat, dtype=float)
                parts.append(ihc_ohe.values.astype(np.float32))
                new_names += ihc_ohe.columns.tolist()

            if ihc_num:
                num_part = ihc_aligned[ihc_num].copy()
                for c in ihc_num:
                    median = num_part[c].median()
                    num_part[c] = num_part[c].fillna(0.0 if np.isnan(median) else median)
                parts.append(num_part.values.astype(np.float32))
                new_names += ihc_num

            if parts:
                matrix        = np.hstack([matrix] + parts)
                feature_names = feature_names + new_names
                log.info(
                    f"IHC merged: +{len(new_names)} features "
                    f"({len(ihc_cat)} cat cols → one-hot, {len(ihc_num)} numeric)"
                )

    matrix = matrix.astype(np.float32)
    log.info(
        f"Patient clinical (raw): {matrix.shape[0]} patients, {matrix.shape[1]} features "
        f"({len(valid_num_cols)} numeric, {ohe.shape[1]} one-hot from {len(cat_cols)} categoricals)"
    )
    log.info("  NOTE: StandardScaler will be fitted on the training split "
             "only — see prepare_splits.py")

    np.save(output_dir / "clinical_matrix_raw.npy",    matrix)
    np.save(output_dir / "clinical_patient_ids.npy",   np.array(patient_ids))
    np.save(output_dir / "clinical_feature_names.npy", np.array(feature_names))

    return matrix, patient_ids, feature_names


# Step 3 — Image
def _find_image_files(image_dir: Path) -> list[Path]:
    exts = {".npy", ".pt", ".svs"}
    return sorted(f for f in image_dir.rglob("*") if f.suffix.lower() in exts)


def tumor_bearing_pids(manifest_path: Path) -> set[str] | None:
    """
    Patient IDs που έχουν ΤΟΥΛΑΧΙΣΤΟΝ ένα tumor slide (sample-type 01/06).
    Κρατά tumor-only ΚΑΙ mixed· πετά μόνο normal-only και HCM.
    Επιστρέφει None αν δεν δοθεί manifest (=> καμία αλλαγή στη συμπεριφορά).
    """
    if manifest_path is None or not manifest_path.exists():
        log.warning("No image manifest given — skipping normal-only image filter")
        return None
    m = pd.read_csv(manifest_path)
    keep: set[str] = set()
    for _, r in m.iterrows():
        types: set[str] = set()
        for s in str(r.source_slide_path).split(";"):
            mt = re.search(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-(\d{2})", s)
            if mt:
                types.add(mt.group(1))
        if types & {"01", "06"}:          # έχει έστω ένα tumor slide
            keep.add(str(r.patient_id))
    log.info(f"Image filter: {len(keep)} tumor-bearing patients from manifest")
    return keep


def load_image_features(
    image_dir:         Path,
    image_mode:        str,
    output_dir:        Path,
    default_image_dim: int = 768,
    keep_pids:         set[str] | None = None,
) -> dict[str, np.ndarray]:
    files = _find_image_files(image_dir)
    if not files:
        log.warning(f"No image files found in {image_dir}")
        return {}

    embedding_files = [f for f in files if f.suffix.lower() in {".npy", ".pt"}]
    raw_svs         = [f for f in files if f.suffix.lower() == ".svs"]

    if raw_svs:
        rows = [
            {"patient_id": extract_patient_id(str(f)), "file_path": str(f)}
            for f in raw_svs
        ]
        pd.DataFrame(rows).to_csv(output_dir / "image_manifest_raw.csv", index=False)
        log.info(f"Wrote raw-slide manifest ({len(raw_svs)} entries)")

    pid_to_arrays: dict[str, list[np.ndarray]] = {}
    for f in embedding_files:
        pid = extract_patient_id(str(f))
        if pid is None:
            log.warning(f"  Cannot extract patient ID from {f.name}, skipping")
            continue
        arr: np.ndarray | None = (
            np.load(f) if f.suffix.lower() == ".npy" else _try_load_torch(f)
        )
        if arr is None:
            continue
        pid_to_arrays.setdefault(pid, []).append(arr)

    if keep_pids is not None:
        before = len(pid_to_arrays)
        pid_to_arrays = {p: a for p, a in pid_to_arrays.items() if p in keep_pids}
        log.info(f"Image filter: kept {len(pid_to_arrays)}/{before} patients "
                 f"(dropped {before - len(pid_to_arrays)} normal-only/HCM)")

    features: dict[str, np.ndarray] = {}
    for pid, arrays in pid_to_arrays.items():
        arrays_2d = [a[np.newaxis] if a.ndim == 1 else a for a in arrays]
        stacked   = np.concatenate(arrays_2d, axis=0)
        features[pid] = (
            stacked.mean(axis=0).astype(np.float32)
            if image_mode == "vector"
            else stacked.astype(np.float32)
        )

    log.info(
        f"Image features loaded for {len(features)} patients (mode={image_mode})"
    )
    return features


def _make_image_placeholder(
    image_features:    dict[str, np.ndarray],
    image_mode:        str,
    default_image_dim: int,
) -> np.ndarray:
    sample = next(iter(image_features.values()), None)
    D = sample.shape[-1] if sample is not None else default_image_dim
    return (
        np.zeros(D, dtype=np.float32)
        if image_mode == "vector"
        else np.zeros((1, D), dtype=np.float32)
    )

# Step 4 — Labels
def load_labels(labels_path: Path) -> dict[str, int]:
    sep = "\t" if labels_path.suffix == ".tsv" else ","
    df  = pd.read_csv(labels_path, sep=sep, dtype=str)
    df.columns = df.columns.str.strip().str.lower()

    pid_col: str | None = None
    for c in _PID_PRIORITY:
        if c in df.columns:
            pid_col = c
            break
    if pid_col is None:
        pid_col = next(
            (c for c in df.columns
             if "patient" in c or "barcode" in c or "submitter" in c),
            df.columns[0],
        )

    sub_col: str | None = None
    for c in _SUBTYPE_PRIORITY:
        if c in df.columns:
            sub_col = c
            break
    if sub_col is None:
        sub_col = next(
            (c for c in df.columns if "pam50" in c or "subtype" in c or "call" in c),
            df.columns[1] if len(df.columns) > 1 else df.columns[0],
        )

    log.info(f"Labels: pid_col='{pid_col}', sub_col='{sub_col}'")
    labels: dict[str, int] = {}
    excluded_normal = 0
    for _, row in df.iterrows():
        pid = str(row[pid_col]).strip().upper()[:12]
        raw = str(row[sub_col]).strip().lower()
        canonical = PAM50_ALIASES.get(raw)
        if canonical is None:
            continue
        if canonical not in PAM50_INT:
            # Normal-like: recognised alias, but excluded from PAM50_CLASSES
            # (pipeline_config.py) — see that file for why.
            excluded_normal += 1
            continue
        labels[pid] = PAM50_INT[canonical]

    log.info(f"Labels loaded: {len(labels)} patients "
             f"({excluded_normal} Normal-like patients excluded)")
    return labels


# Step 5 — Modality mask
def build_modality_mask(
    pid:            str,
    genomics_pids:  set[str],
    image_features: dict[str, np.ndarray],
    clinical_pids:  set[str],
) -> np.ndarray:
    return np.array([
        float(pid in genomics_pids),
        float(pid in image_features),
        float(pid in clinical_pids),
    ], dtype=np.float32)



# Step 5 — Merge
def build_multimodal_samples(
    genomics_matrix:   np.ndarray,
    genomics_pids:     list[str],
    clinical_matrix:   np.ndarray,
    clinical_pids:     list[str],
    image_features:    dict[str, np.ndarray],
    labels:            dict[str, int],
    image_mode:        str,
    default_image_dim: int = 768,
) -> list[dict]:
    """
    Merge all modalities per patient.
    Skips patients without labels or without any modality.
    Missing modalities receive zero-filled placeholders.
    Clinical features at this point are RAW (unscaled).
    """
    gen_map  = {pid: i for i, pid in enumerate(genomics_pids)}
    clin_map = {pid: i for i, pid in enumerate(clinical_pids)}

    gen_set  = set(genomics_pids)
    clin_set = set(clinical_pids)

    G = genomics_matrix.shape[1] if genomics_matrix.size else 1
    C = clinical_matrix.shape[1] if clinical_matrix.size else 1
    img_ph = _make_image_placeholder(image_features, image_mode, default_image_dim)

    all_pids = sorted(
        set(genomics_pids) | set(clinical_pids)
        | set(image_features.keys()) | set(labels.keys())
    )

    samples: list[dict] = []
    skipped_no_label = skipped_no_modality = 0

    for pid in all_pids:
        if pid not in labels:
            skipped_no_label += 1
            continue

        mask = build_modality_mask(pid, gen_set, image_features, clin_set)
        if mask.sum() == 0:
            skipped_no_modality += 1
            continue

        gen_vec  = (
            genomics_matrix[gen_map[pid]].astype(np.float32)
            if pid in gen_map
            else np.zeros(G, dtype=np.float32)
        )
        clin_vec = (
            clinical_matrix[clin_map[pid]].astype(np.float32)
            if pid in clin_map
            else np.zeros(C, dtype=np.float32)
        )
        img_vec = image_features.get(pid, img_ph)

        samples.append({
            "patient_id":        pid,
            "genomics_features": gen_vec,
            "image_features":    img_vec,
            "clinical_features": clin_vec,   # unscaled — scaled by prepare_splits.py
            "label":             labels[pid],
            "modality_mask":     mask,
        })

    log.info(
        f"Built {len(samples)} multimodal samples "
        f"(skipped: {skipped_no_label} no-label, "
        f"{skipped_no_modality} no-modality)"
    )
    return samples



#Save
def save_outputs(samples: list[dict], output_dir: Path) -> None:
    pkl_path = output_dir / "multimodal_samples.pkl"
    with open(pkl_path, "wb") as fh:
        pickle.dump(samples, fh, protocol=pickle.HIGHEST_PROTOCOL)
    log.info(f"Saved {pkl_path}  (clinical features are RAW — run prepare_splits.py next)")

    rows = []
    for s in samples:
        mask = s["modality_mask"]
        rows.append({
            "patient_id":       s["patient_id"],
            "label":            s["label"],
            "genomics_present": int(mask[0]),
            "image_present":    int(mask[1]),
            "clinical_present": int(mask[2]),
            "genomics_dim":     s["genomics_features"].shape,
            "image_dim":        s["image_features"].shape,
            "clinical_dim":     s["clinical_features"].shape,
        })
    pd.DataFrame(rows).to_csv(output_dir / "multimodal_manifest.csv", index=False)
    log.info("Saved multimodal_manifest.csv")


# CLI
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="TCGA-BRCA multimodal preprocessing pipeline "
                    "(produces raw unscaled samples)"
    )
    p.add_argument("--genomics_dir",      type=Path, required=True)
    p.add_argument("--clinical_dir",      type=Path, default=None,
                   help="Dir of raw clinical TSVs, generically merged/encoded. "
                        "Ignored if --patient_clinical_file is given.")
    p.add_argument("--patient_clinical_file", type=Path, default=None,
                   help="TCGA PanCanAtlas patient clinical TSV (preferred over "
                        "--clinical_dir). Uses curated columns: AGE, WEIGHT, "
                        "staging, ancestry, radiation.")
    p.add_argument("--ihc_file", type=Path, default=None,
                   help="TCGA BRCA clinical matrix (TCGA.BRCA.sampleMap/"
                        "BRCA_clinicalMatrix). Adds ER/PR/HER2 IHC status as "
                        "one-hot/numeric features. Only used with "
                        "--patient_clinical_file.")
    p.add_argument("--image_dir",         type=Path, required=True)
    p.add_argument("--labels_path",       type=Path, required=True)
    p.add_argument("--output_dir",        type=Path, required=True)
    p.add_argument("--image_mode",        choices=["vector", "tiles"], default="vector")
    p.add_argument("--default_image_dim", type=int, default=768)
    p.add_argument("--max_categories",    type=int, default=_DEFAULT_MAX_CATEGORIES)
    p.add_argument("--rare_category_min_freq", type=float,
                   default=_DEFAULT_RARE_CATEGORY_MIN_FREQ,
                   help=("Categories occurring in fewer than this fraction of "
                         "patients are grouped into 'Other' before one-hot "
                         f"encoding. Default: {_DEFAULT_RARE_CATEGORY_MIN_FREQ}. "
                         "Pass 0 to disable."))
    p.add_argument("--top_k_genes",       type=int, default=None,
                   help="DEPRECATED / leaky — do not use. Genomics gene selection "
                        "now happens train-only in prepare_splits.py "
                        "(--genomics_var_threshold). Passing this raises an error.")
    p.add_argument("--image_manifest", type=Path, default=None,
                   help="image_feature_manifest.csv· αν δοθεί, πετά normal-only "
                        "(κρατά μόνο ασθενείς με tumor slide 01/06)")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    log.info("=== Step 1: Genomics ===")
    gen_matrix, gen_pids, _ = load_genomics(args.genomics_dir, top_k_genes=args.top_k_genes)

    log.info("=== Step 2: Clinical (raw, no scaler) ===")
    if args.patient_clinical_file is not None:
        clin_matrix, clin_pids, _ = load_patient_clinical_features(
            args.patient_clinical_file, args.output_dir,
            ihc_path=args.ihc_file,
        )
    elif args.clinical_dir is not None:
        clin_matrix, clin_pids, _ = preprocess_clinical(
            args.clinical_dir, args.output_dir,
            max_categories=args.max_categories,
            rare_category_min_freq=args.rare_category_min_freq,
        )
    else:
        raise ValueError("Provide either --patient_clinical_file or --clinical_dir")

    log.info("=== Step 3: Image ===")
    keep_pids = tumor_bearing_pids(args.image_manifest)
    img_features = load_image_features(
        args.image_dir, args.image_mode, args.output_dir,
        default_image_dim=args.default_image_dim,
        keep_pids=keep_pids,
    )

    log.info("=== Step 4: Labels ===")
    labels = load_labels(args.labels_path)

    log.info("=== Step 5: Merge ===")
    samples = build_multimodal_samples(
        gen_matrix, gen_pids,
        clin_matrix, clin_pids,
        img_features, labels,
        args.image_mode,
        default_image_dim=args.default_image_dim,
    )

    log.info("=== Step 6: Save ===")
    save_outputs(samples, args.output_dir)

    log.info("=== Done ===")
    log.info(
        "NEXT STEP: run prepare_splits.py to create leakage-free train/val/test "
        "splits and fit the clinical scaler on training data only."
    )
    if samples:
        mc = np.array([s["modality_mask"] for s in samples]).sum(axis=0)
        log.info(f"  Total patients   : {len(samples)}")
        log.info(f"  Genomics present : {int(mc[0])}")
        log.info(f"  Image present    : {int(mc[1])}")
        log.info(f"  Clinical present : {int(mc[2])}")
        inv = {v: k for k, v in PAM50_INT.items()}
        dist = pd.Series([s["label"] for s in samples]).value_counts().sort_index()
        for lbl, cnt in dist.items():
            log.info(f"  {inv[lbl]} ({lbl}): {cnt}")


if __name__ == "__main__":
    main()
