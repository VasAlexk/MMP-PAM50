"""
Converts per-case STAR RNA-seq TSVs into a patient-level NumPy matrix.
Resolves UUID → TCGA barcode automatically via the GDC REST API.

Outputs saved to --output_dir:
    genomics_matrix.npy        float32 [P, G]  TPM values per patient × gene
    genomics_patient_ids.npy   str     [P]     12-char TCGA patient IDs
    genomics_gene_names.npy    str     [G]     ENSG IDs (version suffix stripped)

Usage:
    python Preprocessing/build_genomics_matrix.py \
        --data_dir   data/raw/genomic \
        --manifest   data/raw/manifests/genomics_manifest.txt \
        --output_dir data/processed/genomics
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

# Column in the STAR count TSV to use as the expression value
COUNT_COL:   str   = "tpm_unstranded"

# Restrict to protein-coding genes; set to None to keep all gene types
GENE_TYPE:   str | None = "protein_coding"

# Fill value for genes absent in a particular TSV file
MISSING_VAL: float = 0.0

GDC_API_URL: str = "https://api.gdc.cancer.gov/files"

# Pause between batch requests to avoid tripping GDC's rate limiter
_REQUEST_DELAY_SEC:    float = 0.5
# Retries for a batch that errors out or returns suspiciously few hits
_MAX_RETRIES:          int   = 3
_RETRY_BACKOFF_SEC:    float = 2.0
_MIN_BATCH_HIT_RATIO:  float = 0.5

# Regex to extract 12-char TCGA patient barcode from any string
TCGA_ID_RE = re.compile(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})", re.IGNORECASE)
_TUMOR_SAMPLE_TYPES = {"01", "06"}
SAMPLE_TYPE_RE = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-(\d{2})", re.IGNORECASE)



# Manifest loading and GDC API barcode resolution

def _fetch_barcodes_from_gdc(
    uuids: list[str],
    batch_size: int = 200,
    debug_unresolved: int = 0,
) -> dict[str, str]:
    
    uuid_to_barcode: dict[str, str] = {}
    n_batches     = (len(uuids) - 1) // batch_size + 1
    debug_shown   = 0

    for i in range(0, len(uuids), batch_size):
        batch     = uuids[i : i + batch_size]
        batch_num = i // batch_size + 1

        payload = json.dumps({
            "filters": {
                "op": "in",
                "content": {"field": "file_id", "value": batch},
            },
            "fields": "file_id,cases.submitter_id,associated_entities.entity_submitter_id",
            "size":   str(len(batch)),
            "format": "JSON",
        }).encode("utf-8")

        hits: list = []
        for attempt in range(1, _MAX_RETRIES + 1):
            req = urllib.request.Request(
                GDC_API_URL,
                data    = payload,
                headers = {"Content-Type": "application/json"},
                method  = "POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = json.loads(resp.read())
                hits = data.get("data", {}).get("hits", [])
            except Exception as exc:
                log.warning(
                    f"  Batch {batch_num}/{n_batches} attempt "
                    f"{attempt}/{_MAX_RETRIES} failed: {exc}"
                )
                hits = []

            hit_ratio = len(hits) / len(batch) if batch else 1.0
            if hit_ratio >= _MIN_BATCH_HIT_RATIO:
                break

            if attempt < _MAX_RETRIES:
                log.warning(
                    f"  Batch {batch_num}/{n_batches}: only {len(hits)}/{len(batch)} "
                    f"hits (possible GDC rate limiting) — retrying "
                    f"(attempt {attempt + 1}/{_MAX_RETRIES})"
                )
                time.sleep(_RETRY_BACKOFF_SEC * attempt)
            else:
                log.error(
                    f"  Batch {batch_num}/{n_batches}: giving up after "
                    f"{_MAX_RETRIES} attempts, only {len(hits)}/{len(batch)} "
                    "hits resolved"
                )

        # Extract barcode from each hit, skipping non-tumor samples
        for hit in hits:
            file_uuid = hit.get("file_id", "")
            cases     = hit.get("cases", [])
            resolved  = False
            if cases:
                barcode = cases[0].get("submitter_id", "")
                m = TCGA_ID_RE.match(barcode.upper())
                if m:
                    sample_barcode = ""
                    for entity in hit.get("associated_entities", []):
                        sample_barcode = entity.get("entity_submitter_id", "")
                        if sample_barcode:
                            break
                    st = SAMPLE_TYPE_RE.match(sample_barcode.upper())
                    if st is not None and st.group(1) not in _TUMOR_SAMPLE_TYPES:
                        log.info(
                            f"  Skipping {file_uuid} ({m.group(1).upper()}): "
                            f"non-tumor sample type {st.group(1)} ({sample_barcode})"
                        )
                        resolved = True  # not an error — just excluded
                    else:
                        uuid_to_barcode[file_uuid] = m.group(1).upper()
                        resolved = True

            if not resolved and debug_shown < debug_unresolved:
                log.warning(f"  Unresolved hit raw JSON ({file_uuid}): {json.dumps(hit)}")
                debug_shown += 1

        log.info(
            f"  Batch {batch_num}/{n_batches}: "
            f"resolved {len(uuid_to_barcode)} barcodes so far "
            f"({len(hits)}/{len(batch)} hits this batch)"
        )

        time.sleep(_REQUEST_DELAY_SEC)

    return uuid_to_barcode


def load_manifest(manifest_path: Path, debug_unresolved: int = 0) -> dict[str, str]:
   
    df = pd.read_csv(manifest_path, sep="\t", dtype=str)
    df.columns = df.columns.str.strip().str.lower()

    id_col = next(c for c in df.columns if c in {"id", "file_id"})
    uuids  = df[id_col].str.strip().tolist()
    log.info(f"Manifest: {len(uuids)} UUIDs to resolve via GDC API")

    uuid_to_barcode = _fetch_barcodes_from_gdc(uuids, debug_unresolved=debug_unresolved)
    log.info(f"Resolved {len(uuid_to_barcode)} / {len(uuids)} UUIDs")

    unresolved = len(uuids) - len(uuid_to_barcode)
    if unresolved > 0:
        log.warning(f"  {unresolved} UUIDs could not be resolved and will be skipped")

    return uuid_to_barcode


# TSV reader


def read_star_tsv(path: Path, gene_type_filter: str | None) -> pd.Series:
    
    df = pd.read_csv(path, sep="\t", comment="#", header=0, dtype=str)

    # Remove STAR aggregate rows (not real genes)
    df = df[~df["gene_id"].str.startswith("N_")]

    # Restrict to requested gene biotype if specified
    if gene_type_filter:
        df = df[df["gene_type"] == gene_type_filter]

    # Strip Ensembl version suffix for consistent gene IDs across cohorts
    df["gene_id"] = df["gene_id"].str.split(".").str[0]

    df[COUNT_COL] = pd.to_numeric(df[COUNT_COL], errors="coerce").fillna(MISSING_VAL)

    return df.set_index("gene_id")[COUNT_COL]


# Matrix builder


def build_genomics_matrix(
    data_dir:        Path,
    uuid_to_barcode: dict[str, str],
    output_dir:      Path,
) -> None:
   
    # Discover all STAR count TSVs; prefer explicitly named files first
    tsv_files = sorted(data_dir.rglob("*star_gene_counts*.tsv"))
    if not tsv_files:
        tsv_files = sorted(
            f for f in data_dir.rglob("*.tsv")
            if "logs" not in [p.lower() for p in f.parts]
        )

    log.info(f"Found {len(tsv_files)} TSV files under {data_dir}")
    if not tsv_files:
        raise FileNotFoundError(
            f"No TSV files found in {data_dir}. "
            "Verify that --data_dir contains UUID subdirectories."
        )

    #  Pass 1: build gene universe from first 5 files ---
    log.info("Pass 1: collecting gene universe...")
    all_genes: pd.Index | None = None
    for f in tsv_files[:5]:
        s = read_star_tsv(f, GENE_TYPE)
        all_genes = s.index if all_genes is None else all_genes.union(s.index)
    all_genes = sorted(all_genes)
    log.info(f"Gene universe: {len(all_genes)} genes (type_filter={GENE_TYPE!r})")

    # Pass 2: read every file and build the matrix ---
    log.info("Pass 2: building matrix...")
    rows: list[np.ndarray] = []
    pids: list[str]        = []
    skipped = 0

    for f in tsv_files:
        # UUID lives in the parent directory name (not the filename itself)
        uuid = next(
            (part for part in f.parent.parts if len(part) == 36 and part.count("-") == 4),
            None,
        )

        barcode = uuid_to_barcode.get(uuid) if uuid else None
        if barcode is None:
            log.warning(f"  Skipping {f.parent.name}/{f.name} — no barcode resolved")
            skipped += 1
            continue

        s   = read_star_tsv(f, GENE_TYPE)
        vec = s.reindex(all_genes, fill_value=MISSING_VAL).values.astype(np.float32)
        rows.append(vec)
        pids.append(barcode)

    log.info(f"Loaded {len(rows)} patients, skipped {skipped}")

  
    seen: dict[str, int] = {}
    dedup_rows: list[np.ndarray] = []
    dedup_pids: list[str] = []
    for pid, row in zip(pids, rows):
        if pid in seen:
            log.warning(f"  Duplicate tumor sample for {pid} — keeping the first, dropping this one")
            continue
        seen[pid] = len(dedup_pids)
        dedup_pids.append(pid)
        dedup_rows.append(row)
    if len(dedup_pids) != len(pids):
        log.warning(f"  Dropped {len(pids) - len(dedup_pids)} duplicate-patient rows after tumor-only filtering")
    rows, pids = dedup_rows, dedup_pids

    if not rows:
        raise RuntimeError(
            "No patient data was loaded. "
            "Check that manifest UUIDs match the folder names in --data_dir."
        )

    matrix = np.stack(rows)   # [P, G]
    log.info(f"Final matrix shape: {matrix.shape}  (patients × genes)")

    # Save outputs
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "genomics_matrix.npy",      matrix)
    np.save(output_dir / "genomics_patient_ids.npy", np.array(pids))
    np.save(output_dir / "genomics_gene_names.npy",  np.array(all_genes))
    log.info(f"Saved to {output_dir}/")
    log.info("  genomics_matrix.npy")
    log.info("  genomics_patient_ids.npy")
    log.info("  genomics_gene_names.npy")


# CLI

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build genomics matrix from GDC STAR RNA-seq TSVs"
    )
    p.add_argument("--data_dir",   type=Path, required=True,
                   help="Root GDC download dir containing UUID subdirs")
    p.add_argument("--manifest",   type=Path, required=True,
                   help="GDC manifest .txt file (id/filename/md5/size/state)")
    p.add_argument("--output_dir", type=Path, required=True,
                   help="Where to save the three .npy output files")
    p.add_argument("--debug_unresolved", type=int, default=0,
                   help="Log the raw GDC JSON hit for the first N UUIDs that "
                        "fail to resolve to a barcode (cases missing or "
                        "submitter_id doesn't match TCGA-XX-XXXX), to "
                        "diagnose why they're being skipped.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    log.info("=== Step 1: Resolve barcodes via GDC API ===")
    uuid_to_barcode = load_manifest(args.manifest, debug_unresolved=args.debug_unresolved)

    log.info("=== Step 2: Build genomics matrix ===")
    build_genomics_matrix(args.data_dir, uuid_to_barcode, args.output_dir)

    log.info("=== Done ===")


if __name__ == "__main__":
    main()
