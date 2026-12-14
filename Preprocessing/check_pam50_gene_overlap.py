"""
check_pam50_gene_overlap.py
=============================
Diagnostic: how much of the official PAM50 50-gene panel survived this
pipeline's variance + correlation-based gene selection?

The PAM50 subtype LABELS in this dataset are themselves derived from the
official 50-gene nearest-centroid panel (Parker et al. 2009, "Supervised
Risk Predictor of Breast Cancer Based on Intrinsic Subtypes"). This
pipeline instead selects genomics features by variance
(GENOMICS_TOP_K_GENES) plus correlation-redundancy pruning
(GENOMICS_CORR_THRESHOLD), which does not specifically protect the 50
genes that define the labels. If several of them were dropped, that's a
plausible explanation for genomics-only macro-F1 being lower than typical
PAM50-classification benchmarks (which mostly use the actual 50-gene panel
or the full transcriptome).

Resolves the official gene SYMBOLS to Ensembl gene IDs via a single batch
POST request to the public Ensembl REST API (requires internet access),
then checks which of those Ensembl IDs are present among the genes that
survived this pipeline's GenomicsTransformer (<splits_dir>/genomics_transformer.pkl).

Usage
-----
    python check_pam50_gene_overlap.py \
        --gene_names data/processed/genomics/genomics_gene_names.npy \
        --splits data/splits_v5
"""

from __future__ import annotations

import argparse
import json
import pickle
import urllib.request
from pathlib import Path

import numpy as np

from pipeline_config import GENOMICS_TRANSFORMER_PKL

# genomics_transformer.pkl was saved while prepare_splits.py ran as __main__,
# so the pickled GenomicsTransformer instance is tagged as belonging to
# module "__main__". Importing the class here — while THIS script is the
# one running as __main__ — makes it resolvable again for pickle.load().
from prepare_splits import GenomicsTransformer  # noqa: F401

ENSEMBL_LOOKUP_URL = "https://rest.ensembl.org/lookup/symbol/homo_sapiens"

# Official PAM50 gene panel (Parker et al. 2009 / Prosigna assay).
# ORC6L is the gene's older HGNC symbol; ORC6 is its current one — both are
# queried since TCGA-era annotations sometimes use the older symbol.
PAM50_GENE_SYMBOLS = [
    "ACTR3B", "ANLN", "BAG1", "BCL2", "BIRC5", "BLVRA", "CCNB1", "CCNE1",
    "CDC20", "CDC6", "CDH3", "CENPF", "CEP55", "CXXC5", "EGFR", "ERBB2",
    "ESR1", "EXO1", "FGFR4", "FOXA1", "FOXC1", "GPR160", "GRB7", "KIF2C",
    "KRT14", "KRT17", "KRT5", "MAPT", "MDM2", "MELK", "MIA", "MKI67",
    "MLPH", "MMP11", "MYBL2", "MYC", "NAT1", "NDC80", "NUF2", "ORC6",
    "ORC6L", "PGR", "PHGDH", "PTTG1", "RRM2", "SFRP1", "SLC39A6",
    "TMEM45B", "TYMS", "UBE2C", "UBE2T",
]


def resolve_symbols_to_ensembl(symbols: list[str]) -> dict[str, str]:
    """Batch-resolve HGNC gene symbols to Ensembl gene IDs via the Ensembl REST API."""
    payload = json.dumps({"symbols": symbols}).encode("utf-8")
    req = urllib.request.Request(
        ENSEMBL_LOOKUP_URL,
        data=payload,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read())
    return {symbol: info["id"] for symbol, info in data.items() if info}


def main() -> None:
    p = argparse.ArgumentParser(
        description="Check how much of the official PAM50 panel survived gene selection."
    )
    p.add_argument("--gene_names", type=Path, required=True,
                   help="Path to genomics_gene_names.npy (full ENSG universe, "
                        "produced by build_genomics_matrix.py)")
    p.add_argument("--splits", type=Path, required=True,
                   help="Splits dir containing genomics_transformer.pkl")
    args = p.parse_args()

    all_gene_names = np.load(args.gene_names, allow_pickle=True).tolist()
    tf_path = args.splits / GENOMICS_TRANSFORMER_PKL
    with open(tf_path, "rb") as fh:
        tf = pickle.load(fh)
    keep_mask = tf.keep_mask_
    if len(all_gene_names) != len(keep_mask):
        raise RuntimeError(
            f"gene_names length ({len(all_gene_names)}) != keep_mask length "
            f"({len(keep_mask)}) — this gene_names file doesn't match this "
            "genomics_transformer.pkl."
        )
    selected = {g for g, k in zip(all_gene_names, keep_mask) if k}
    print(f"Selected genes (post variance + correlation pruning): {len(selected)}")

    print("Resolving official PAM50 gene symbols -> Ensembl IDs via Ensembl REST API...")
    unique_symbols = sorted(set(PAM50_GENE_SYMBOLS))
    symbol_to_ensg = resolve_symbols_to_ensembl(unique_symbols)
    unresolved = [s for s in unique_symbols if s not in symbol_to_ensg]
    if unresolved:
        print(f"  Could not resolve via Ensembl REST API: {unresolved}")

    present, missing = [], []
    for symbol, ensg in symbol_to_ensg.items():
        (present if ensg in selected else missing).append((symbol, ensg))

    print(f"\nPAM50 symbols resolved: {len(symbol_to_ensg)}/{len(unique_symbols)}")
    print(f"\nPAM50 genes PRESENT in the {len(selected)} selected genes: {len(present)}")
    for symbol, ensg in sorted(present):
        print(f"    {symbol:<10} {ensg}")

    print(f"\nPAM50 genes MISSING from the {len(selected)} selected genes "
          f"(dropped by variance/top-K or correlation pruning): {len(missing)}")
    for symbol, ensg in sorted(missing):
        print(f"    {symbol:<10} {ensg}")

    out = {
        "n_selected_genes": len(selected),
        "pam50_present":    sorted(f"{s} ({e})" for s, e in present),
        "pam50_missing":    sorted(f"{s} ({e})" for s, e in missing),
        "pam50_unresolved": unresolved,
    }
    out_path = args.splits / "pam50_gene_overlap.json"
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
