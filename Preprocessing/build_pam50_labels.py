#!/usr/bin/env python3
"""
build_pam50_labels.py

Build a clean PAM50 label file for the TCGA-BRCA cohort.

Primary source : TCGA.BRCA.sampleMap_BRCA_clinicalMatrix  (column PAM50Call_RNAseq)
Fallback source: cBioPortal patient file                  (column Subtype = BRCA_LumA …)

The two sources are merged per patient: PAM50Call_RNAseq is used when present,
otherwise the cBioPortal Subtype call fills the gap. Output is a 2-column TSV
(patient_id, pam50) that load_labels() in preprocessing_multimodal.py reads cleanly.

Usage:
    python build_pam50_labels.py \
        --clinical_matrix data/raw/clinical/TCGA.BRCA.sampleMap_BRCA_clinicalMatrix \
        --patient_file    data/raw/clinical/brca_tcga_pan_can_atlas_2018_clinical_data.tsv \
        --out             data/raw/labels/pam50_labels_brca.tsv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# Canonical names + every raw alias we expect from either source.
PAM50_ALIASES = {
    "luminal a": "LumA", "luma": "LumA", "brca_luma": "LumA",
    "luminal b": "LumB", "lumb": "LumB", "brca_lumb": "LumB",
    "her2-enriched": "Her2", "her2": "Her2", "brca_her2": "Her2",
    "basal-like": "Basal", "basal": "Basal", "brca_basal": "Basal",
    "normal-like": "Normal", "normal": "Normal", "brca_normal": "Normal",
}

MISSING = {"", "na", "nan", "none", "not reported", "not available",
           "[not available]", "[unknown]", "unknown", "--"}


def normalise(raw) -> str | None:
    """Map a raw subtype string to a canonical PAM50 name, or None if unknown."""
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if s in MISSING:
        return None
    return PAM50_ALIASES.get(s)


def patient_id(s) -> str:
    """12-char uppercase TCGA patient barcode (TCGA-XX-XXXX)."""
    return str(s).strip().upper()[:12]


def load_source(path: Path, id_col_candidates, subtype_col) -> dict[str, str]:
    """Return {patient_id: canonical_pam50} for the rows that parse cleanly."""
    # Auto-handle PanCanAtlas '#' metadata rows.
    with open(path, encoding="utf-8") as fh:
        first = fh.readline()
    skip = 4 if first.startswith("#") else 0

    df = pd.read_csv(path, sep="\t", dtype=str, skiprows=skip, low_memory=False)
    df.columns = df.columns.str.strip()

    # Resolve the patient-ID column.
    id_col = next((c for c in id_col_candidates if c in df.columns), df.columns[0])
    if subtype_col not in df.columns:
        print(f"  [skip] '{subtype_col}' not in {path.name} "
              f"(have: {list(df.columns)[:8]}…)")
        return {}

    out: dict[str, str] = {}
    seen = unknown = 0
    for _, row in df.iterrows():
        canon = normalise(row[subtype_col])
        if canon is None:
            if str(row[subtype_col]).strip().lower() not in MISSING:
                unknown += 1
            continue
        out[patient_id(row[id_col])] = canon
        seen += 1
    print(f"  {path.name}: {seen} parsed from '{subtype_col}' "
          f"({unknown} non-empty unrecognised, dropped)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clinical_matrix", type=Path, required=True,
                    help="TCGA.BRCA.sampleMap_BRCA_clinicalMatrix (primary)")
    ap.add_argument("--patient_file", type=Path, default=None,
                    help="cBioPortal patient TSV with a 'Subtype' column (fallback)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--primary_col", default="PAM50Call_RNAseq")
    ap.add_argument("--fallback_col", default="Subtype")
    args = ap.parse_args()

    print("Primary source (PAM50Call_RNAseq):")
    primary = load_source(
        args.clinical_matrix,
        id_col_candidates=["sampleID", "sample_id", "patient_id", "bcr_patient_barcode"],
        subtype_col=args.primary_col,
    )

    fallback: dict[str, str] = {}
    if args.patient_file is not None:
        print("Fallback source (Subtype):")
        fallback = load_source(
            args.patient_file,
            id_col_candidates=["Patient ID", "PATIENT_ID", "patient_id",
                               "Sample ID", "sampleID"],
            subtype_col=args.fallback_col,
        )

    # Merge: primary wins, fallback fills gaps.
    merged = dict(fallback)        # start with fallback
    merged.update(primary)         # primary overwrites
    filled_by_fallback = sum(1 for p in fallback if p not in primary)

    rows = sorted(merged.items())
    out_df = pd.DataFrame(rows, columns=["patient_id", "pam50"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, sep="\t", index=False)

    # Report.
    print("\n=== Coverage ===")
    print(f"  From PAM50Call_RNAseq : {len(primary)}")
    print(f"  Added via Subtype     : {filled_by_fallback}")
    print(f"  TOTAL labelled        : {len(merged)}")
    print("\n=== Class distribution ===")
    for cls, n in out_df["pam50"].value_counts().items():
        print(f"  {cls:<7}: {n}")
    print(f"\nSaved → {args.out}")


if __name__ == "__main__":
    main()
