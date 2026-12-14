"""
pipeline_config.py
ALL other scripts import from here. 
"""

from __future__ import annotations

from pathlib import Path




#: Seed used ONLY by prepare_splits.py to create and persist the three split
SPLIT_SEED: int = 42

#: Seed for model weight initialisation, dropout, data augmentation, and all
TRAIN_SEED: int = 0


# Split fractions


TRAIN_FRAC: float = 0.70
VAL_FRAC:   float = 0.15
# test fraction = 1 - TRAIN_FRAC - VAL_FRAC  (implicitly 0.15)


# PAM50


#: Normal-like is excluded: it is the smallest, least reproducible PAM50 call
#: (lowest concordance even between genomic PAM50 callers) and almost every
#: imaging-based subtype paper drops it for the same reason. Patients whose
#: source label is Normal-like are filtered out in preprocessing_multimodal.py
#: (load_labels()) before any split/train/eval script ever sees them.
PAM50_CLASSES: list[str] = ["LumA", "LumB", "Her2", "Basal"]
PAM50_INT:     dict[str, int] = {c: i for i, c in enumerate(PAM50_CLASSES)}
NUM_CLASSES:   int = len(PAM50_CLASSES)

# Split file names  (relative to the splits directory)


TRAIN_PKL:    str = "train_samples.pkl"
VAL_PKL:      str = "val_samples.pkl"
TEST_PKL:     str = "test_samples.pkl"
SPLIT_META:   str = "split_metadata.json"   # records seed, sizes, patient IDs


# Scaler file name  (saved alongside split files)


SCALER_PKL:   str = "clinical_scaler.pkl"   # StandardScaler fitted on train only
IMPUTER_PKL:  str = "clinical_imputer.pkl"  # median imputer fitted on train only

GENOMICS_TRANSFORMER_PKL: str = "genomics_transformer.pkl"  # fitted on train only

GENOMICS_VAR_THRESHOLD: float = 0.0

GENOMICS_TOP_K_GENES: int | None = 1000

GENOMICS_CORR_THRESHOLD: float = 0.75

GENOMICS_SUPERVISED_TOP_K: int | None = 1000

#: Official PAM50 nearest-centroid panel (Parker et al. 2009), as Ensembl
#: gene IDs — unversioned, matching genomics_gene_names.npy. Verified via
#: the live Ensembl REST API (check_pam50_gene_overlap.py); 50/50 symbols
#: resolved (ORC6L is the gene's older alias for ORC6 and is not a separate
#: 51st gene).
PAM50_PANEL_ENSEMBL_IDS: frozenset[str] = frozenset({
    "ENSG00000133627",  # ACTR3B
    "ENSG00000011426",  # ANLN
    "ENSG00000107262",  # BAG1
    "ENSG00000171791",  # BCL2
    "ENSG00000089685",  # BIRC5
    "ENSG00000106605",  # BLVRA
    "ENSG00000134057",  # CCNB1
    "ENSG00000105173",  # CCNE1
    "ENSG00000117399",  # CDC20
    "ENSG00000094804",  # CDC6
    "ENSG00000062038",  # CDH3
    "ENSG00000117724",  # CENPF
    "ENSG00000138180",  # CEP55
    "ENSG00000171604",  # CXXC5
    "ENSG00000146648",  # EGFR
    "ENSG00000141736",  # ERBB2
    "ENSG00000091831",  # ESR1
    "ENSG00000174371",  # EXO1
    "ENSG00000160867",  # FGFR4
    "ENSG00000129514",  # FOXA1
    "ENSG00000054598",  # FOXC1
    "ENSG00000173890",  # GPR160
    "ENSG00000141738",  # GRB7
    "ENSG00000142945",  # KIF2C
    "ENSG00000186847",  # KRT14
    "ENSG00000128422",  # KRT17
    "ENSG00000186081",  # KRT5
    "ENSG00000186868",  # MAPT
    "ENSG00000135679",  # MDM2
    "ENSG00000165304",  # MELK
    "ENSG00000261857",  # MIA
    "ENSG00000148773",  # MKI67
    "ENSG00000115648",  # MLPH
    "ENSG00000099953",  # MMP11
    "ENSG00000101057",  # MYBL2
    "ENSG00000136997",  # MYC
    "ENSG00000171428",  # NAT1
    "ENSG00000080986",  # NDC80
    "ENSG00000143228",  # NUF2
    "ENSG00000091651",  # ORC6 (formerly ORC6L)
    "ENSG00000082175",  # PGR
    "ENSG00000092621",  # PHGDH
    "ENSG00000164611",  # PTTG1
    "ENSG00000171848",  # RRM2
    "ENSG00000104332",  # SFRP1
    "ENSG00000141424",  # SLC39A6
    "ENSG00000151715",  # TMEM45B
    "ENSG00000176890",  # TYMS
    "ENSG00000175063",  # UBE2C
    "ENSG00000077152",  # UBE2T
})

#: If True, the official PAM50 panel genes above are always kept by
#: GenomicsTransformer regardless of the variance floor, GENOMICS_TOP_K_GENES
#: cap, or GENOMICS_CORR_THRESHOLD pruning — guaranteeing the model always
#: has access to the exact genes that define the PAM50 labels. Requires
#: prepare_splits.py to be given --genomics_gene_names; without it, this
#: flag has no effect (a warning is logged instead).
GENOMICS_MUST_KEEP_PAM50_PANEL: bool = False


# Helpers
def require_split_files(splits_dir: Path) -> None:
    missing = []
    for fname in (TRAIN_PKL, VAL_PKL, TEST_PKL, SPLIT_META):
        p = splits_dir / fname
        if not p.exists():
            missing.append(str(p))
    if missing:
        raise FileNotFoundError(
            "Required split files are missing. "
            "Run prepare_splits.py first.\n"
            "Missing:\n" + "\n".join(f"  {m}" for m in missing)
        )


def require_scaler_files(splits_dir: Path) -> None:

    missing = []
    for fname in (SCALER_PKL, IMPUTER_PKL):
        p = splits_dir / fname
        if not p.exists():
            missing.append(str(p))
    if missing:
        raise FileNotFoundError(
            "Fitted scaler/imputer files are missing. "
            "Run prepare_splits.py first.\n"
            "Missing:\n" + "\n".join(f"  {m}" for m in missing)
        )
