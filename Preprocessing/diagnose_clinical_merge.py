"""
Standalone diagnostic — does NOT modify the pipeline.
Checks which patient-ID column preprocessing_multimodal.py resolves for each
clinical TSV, and how much overlap actually exists between the two ID sets.

Usage:
    python diagnose_clinical_merge.py --clinical_dir data/raw/clinical
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from preprocessing_multimodal import (
    _resolve_patient_id_col,
    clean_clinical_values,
    load_clinical_tables,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--clinical_dir", type=Path, required=True)
    args = p.parse_args()

    tables = load_clinical_tables(args.clinical_dir)

    id_sets: dict[str, set[str]] = {}
    for name, df in tables.items():
        df = clean_clinical_values(df)
        pid_col = _resolve_patient_id_col(df)
        print(f"\n=== {name} ===")
        print(f"  columns (first 10): {list(df.columns[:10])}")
        print(f"  resolved pid_col  : {pid_col!r}")
        if pid_col is None:
            continue
        raw_vals = df[pid_col].dropna().astype(str).head(5).tolist()
        print(f"  sample raw values : {raw_vals}")
        truncated = df[pid_col].dropna().astype(str).apply(lambda x: x[:12].upper())
        print(f"  sample truncated  : {truncated.head(5).tolist()}")
        print(f"  n rows            : {len(df)}")
        print(f"  n unique (trunc)  : {truncated.nunique()}")
        id_sets[name] = set(truncated.tolist())

    if len(id_sets) == 2:
        (n1, s1), (n2, s2) = id_sets.items()
        overlap = s1 & s2
        print(f"\n=== Overlap ===")
        print(f"  {n1}: {len(s1)} unique IDs")
        print(f"  {n2}: {len(s2)} unique IDs")
        print(f"  overlap           : {len(overlap)}")
        print(f"  only in {n1}: {len(s1 - s2)} (sample: {sorted(s1 - s2)[:5]})")
        print(f"  only in {n2}: {len(s2 - s1)} (sample: {sorted(s2 - s1)[:5]})")


if __name__ == "__main__":
    main()
