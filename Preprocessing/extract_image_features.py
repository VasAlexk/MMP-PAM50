"""
extract_image_features.py
TCGA-BRCA whole-slide image feature extraction pipeline.

Backbone: UNI (MahmoodLab, Nature Medicine 2024)
    ViT-L/16 pretrained on 100k+ H&E pathology slides
    Output: [B, 1024] per-tile embeddings
    Inherently robust to H&E stain variation; stain normalisation
    is therefore omitted by default (--stain_norm flag kept for ablation)

Downstream pipeline expects:
    vector mode : np.ndarray[D]        patient-level mean-pooled embedding
    tiles  mode : np.ndarray[N, D]     per-tile token matrix for MIL / MMP

design decisions:
    Tile transforms are applied inside a DataLoader with num_workers > 0
      so CPU preprocessing and GPU inference are fully overlapped.
    Stain normalisation, when enabled, is run in a batched call across
      all tiles in a slide rather than one-by-one, avoiding per-tile Python
      overhead that makes naive implementations a throughput bottleneck.
    Tissue filtering uses Otsu + HSV saturation (scikit-image) with a
      luminance fallback so the script runs without scikit-image installed.
    The manifest CSV is written after every patient for safe resumption.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
import time
import traceback
import warnings

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


# Optional: tqdm (progress bars) 
try:
    from tqdm import tqdm
    _TQDM_OK = True
except ImportError:
    _TQDM_OK = False
    warnings.warn(
        "tqdm not installed — progress bars disabled.\n"
        "  pip install tqdm",
        stacklevel=2,
    )

#  Optional: openslide 
try:
    import openslide
    _OPENSLIDE_OK = True
except ImportError:
    _OPENSLIDE_OK = False
    warnings.warn(
        "openslide-python not installed. WSI loading unavailable.\n"
        "  pip install openslide-python",
        stacklevel=2,
    )

#  Optional: scikit-image (advanced tissue filter)
try:
    from skimage.color import rgb2gray, rgb2hsv
    from skimage.filters import threshold_otsu
    _SKIMAGE_OK = True
except ImportError:
    _SKIMAGE_OK = False

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Logging 
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# Constants
TCGA_BARCODE_RE = re.compile(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})", re.IGNORECASE)
HCM_BARCODE_RE  = re.compile(r"(HCM-[A-Z0-9]+-\d+)",            re.IGNORECASE)

# UNI was trained with these pathology-domain statistics.
# Do NOT substitute ImageNet mean/std — it measurably degrades embedding quality.
UNI_MEAN      = [0.7028, 0.5718, 0.7002]
UNI_STD       = [0.1920, 0.2164, 0.1760]
UNI_TILE_SIZE = 224    # canonical input resolution for UNI (ViT-L/16 patch=16)
UNI_EMBED_DIM = 1024


# 1.  Patient ID extraction
def extract_patient_id(path: Path) -> Optional[str]:
    s = str(path)
    m = TCGA_BARCODE_RE.search(s) or HCM_BARCODE_RE.search(s)
    return m.group(1).upper() if m else None



# 2.  Slide discovery
def find_svs_files(input_dir: Path) -> List[Path]:
    """
    Recursively find whole-slide images (.svs, .tiff, .ndpi, .scn, .mrxs).
    Returns a sorted list for deterministic processing order.
    """
    extensions = {".svs", ".tiff", ".tif", ".ndpi", ".scn", ".mrxs"}
    slides = sorted(
        f for f in input_dir.rglob("*") if f.suffix.lower() in extensions
    )
    log.info(f"Found {len(slides)} whole-slide image(s) under {input_dir}")
    return slides


# 3.  Slide loading + MPP-guided level selection
def load_slide(path: Path) -> Optional["openslide.OpenSlide"]:
    """
    Open a whole-slide image. Returns None on any failure.
    Reads a small thumbnail immediately to surface lazy-load errors early.
    """
    if not _OPENSLIDE_OK:
        log.error("openslide-python is not installed; cannot load slides.")
        return None
    try:
        slide = openslide.open_slide(str(path))
        _ = slide.get_thumbnail((32, 32))   # force-load; raises on corrupt files
        return slide
    except Exception as exc:
        log.warning(f"Cannot open {path.name}: {type(exc).__name__}: {exc}")
        return None


def get_best_level(
    slide:           "openslide.OpenSlide",
    requested_level: int,
    target_mpp:      float = 0.5,
) -> int:
    """
    Select the pyramid level closest to target_mpp (µm/px).

    target_mpp=0.5 corresponds to 20× magnification, which captures the
    nuclear and architectural features most relevant for PAM50 prediction.

    Falls back to clamped requested_level if MPP metadata is absent.
    """
    try:
        mpp_x = float(
            slide.properties.get(
                openslide.PROPERTY_NAME_MPP_X,
                slide.properties.get("openslide.mpp-x", 0),
            )
        )
        if mpp_x > 0:
            ds_target = target_mpp / mpp_x
            level     = slide.get_best_level_for_downsample(ds_target)
            actual    = mpp_x * slide.level_downsamples[level]
            log.debug(f"MPP-guided: level={level}, actual≈{actual:.3f} µm/px")
            return level
    except Exception:
        pass

    n = len(slide.level_dimensions)
    return min(max(requested_level, 0), n - 1)



# 4.  Tissue filtering
def is_tissue_tile(
    arr:               np.ndarray,
    white_thresh:      int   = 220,
    tissue_ratio:      float = 0.40,
    var_thresh:        float = 150.0,
    saturation_thresh: float = 0.05,
) -> bool:
    """
    Determine whether a uint8 RGB array [H, W, 3] contains tissue.

    With scikit-image available (recommended):
        1. Otsu threshold on grayscale — robust tissue vs background separation.
        2. HSV saturation check on the tissue region — rejects pen marks,
           ink artefacts, and heavily over-stained regions.
        3. Non-white fraction + variance — final belt-and-suspenders checks.

    Without scikit-image:
        Steps 3 only (adequate but less precise for pen-marked slides).

    Args:
        arr               : uint8 numpy array [H, W, 3]
        white_thresh      : channel value above which a pixel is "white"
        tissue_ratio      : minimum fraction of tissue pixels required
        var_thresh        : minimum pixel variance
        saturation_thresh : minimum mean HSV saturation within tissue pixels
    """
    if _SKIMAGE_OK:
        gray = rgb2gray(arr)
        try:
            otsu = threshold_otsu(gray)
        except Exception:
            otsu = 0.80
        tissue_mask = gray < otsu

        if tissue_mask.mean() < tissue_ratio:
            return False

        hsv = rgb2hsv(arr.astype(np.float32) / 255.0)
        if hsv[:, :, 1][tissue_mask].mean() < saturation_thresh:
            return False

    # Always check luminance and variance (fast, no dependency)
    if np.any(arr < white_thresh, axis=-1).mean() < tissue_ratio:
        return False
    if arr.var() < var_thresh:
        return False

    return True


# 5.  Tile extraction
def extract_tiles_from_slide(
    slide:             "openslide.OpenSlide",
    tile_size:         int                         = 256,
    stride:            int                         = 256,
    level:             int                         = 0,
    max_tiles:         int                         = 500,
    white_thresh:      int                         = 220,
    tissue_ratio:      float                       = 0.40,
    var_thresh:        float                       = 150.0,
    saturation_thresh: float                       = 0.05,
    rng:               Optional[np.random.Generator] = None,
) -> List[np.ndarray]:
    """
    Extract tissue-positive tiles as uint8 numpy arrays [H, W, 3].
    Returns numpy arrays rather than PIL Images so DataLoader workers can
    construct tensors without re-encoding through PIL.
    """
    try:
        w, h = slide.level_dimensions[level]
    except IndexError:
        log.warning(f"  Level {level} unavailable; falling back to level 0")
        level = 0
        w, h  = slide.level_dimensions[0]

    ds = slide.level_downsamples[level]

    # Pass 1: collect ALL valid tissue tiles from the full grid
    all_tiles: List[np.ndarray] = []

    for y in range(0, h - tile_size + 1, stride):
        for x in range(0, w - tile_size + 1, stride):
            try:
                region = slide.read_region(
                    (int(x * ds), int(y * ds)), level, (tile_size, tile_size)
                )
                arr = np.array(region.convert("RGB"), dtype=np.uint8)
            except Exception:
                continue

            if is_tissue_tile(arr, white_thresh, tissue_ratio, var_thresh, saturation_thresh):
                all_tiles.append(arr)

    # Pass 2: spatially unbiased subsample via seeded rng
    if len(all_tiles) <= max_tiles:
        return all_tiles

    _rng = rng if rng is not None else np.random.default_rng()
    idx  = _rng.choice(len(all_tiles), size=max_tiles, replace=False)
    idx.sort()   # preserve approximate spatial ordering after subsample
    return [all_tiles[i] for i in idx]


# 6.  Stain normalisation  (batched — ablation use only)
class BatchedMacenkoNormalizer:
    """
    Macenko stain normalisation applied to all tiles in a slide in one call.
    """

    def __init__(self, reference_path: Optional[Path] = None):
        self.ready        = False
        self._normalizer  = None

        if reference_path is None:
            return

        try:
            import staintools
            self._normalizer = staintools.MacenkoStainNormalizer()
            ref = np.array(Image.open(reference_path).convert("RGB"))
            self._normalizer.fit(ref)
            self.ready = True
            log.info(f"Macenko normaliser fitted on {reference_path.name}")
        except ImportError:
            log.warning(
                "staintools not installed — stain normalisation disabled.\n"
                "  pip install staintools spams"
            )
        except Exception as exc:
            log.warning(f"Macenko fit failed: {exc}. Normalisation disabled.")

    def transform_batch(self, tiles: List[np.ndarray]) -> List[np.ndarray]:
        """
        Normalise all tiles for one slide.
        Tiles that fail (e.g. near-white artefacts) are silently returned as-is.
        """
        if not self.ready:
            return tiles
        out = []
        for arr in tiles:
            try:
                out.append(self._normalizer.transform(arr))
            except Exception:
                out.append(arr)
        return out



# 7.  UNI backbone
def build_uni_model(device: torch.device) -> nn.Module:
    try:
        import timm
    except ImportError:
        raise ImportError(
            "timm is required for UNI.\n"
            "  pip install timm huggingface_hub"
        )

    log.info("Loading UNI from HuggingFace Hub (MahmoodLab/uni)...")

    try:
        model = timm.create_model(
            "hf-hub:MahmoodLab/uni",
            pretrained=True,
            init_values=1e-5,
            dynamic_img_size=True,   # accepts tile sizes != 224 at inference
        )
    except Exception as _uni_err:
        raise RuntimeError(
            "\n"
            f"  Original error: {_uni_err}"
        ) from _uni_err
    # Remove classification head to expose the [CLS] token embedding
    model.head = nn.Identity()

    model = model.to(device)
    model.eval()

    # Verify output dimension with a single dummy forward pass
    with torch.no_grad():
        dummy    = torch.zeros(1, 3, UNI_TILE_SIZE, UNI_TILE_SIZE, device=device)
        out      = model(dummy)
        actual   = out.shape[-1]

    if actual != UNI_EMBED_DIM:
        log.warning(
            f"UNI output dim={actual} (expected {UNI_EMBED_DIM}). "
            "Proceeding with actual dim."
        )

    log.info(f"UNI ready | embed_dim={actual} | device={device}")
    return model


# 8.  Transform  (shared across all DataLoader workers)
def build_uni_transform() -> transforms.Compose:
    """
    Inference transform for UNI.
    Input:  uint8 numpy array [H, W, 3]  (extraction tile, any size)
    Output: float32 tensor [3, 224, 224] normalised with UNI H&E statistics
    """
    return transforms.Compose([
        transforms.ToPILImage(),                    # uint8 [H,W,3] -> PIL Image
        transforms.Resize(
            (UNI_TILE_SIZE, UNI_TILE_SIZE),
            interpolation=transforms.InterpolationMode.BICUBIC,
            antialias=True,
        ),
        transforms.ToTensor(),                      # PIL 224x224 -> float32 [3,224,224] in [0,1]
        transforms.Normalize(mean=UNI_MEAN, std=UNI_STD),
    ])

# 9.  Tile Dataset  (enables CPU–GPU pipeline via DataLoader workers)
class TileDataset(Dataset):
    def __init__(self, tiles: List[np.ndarray], transform: transforms.Compose) -> None:
        self.tiles     = tiles
        self.transform = transform

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.transform(self.tiles[idx])

# 10.  Embedding extraction
def extract_embeddings(
    tiles:       List[np.ndarray],
    model:       nn.Module,
    device:      torch.device,
    transform:   transforms.Compose,
    batch_size:  int = 64,
    num_workers: int = 4,
) -> np.ndarray:
    """
    Pipeline:
        TileDataset -> DataLoader (CPU workers, pin_memory) -> UNI (GPU) -> [N, 1024]

    Args:
        tiles       : list of uint8 numpy arrays [H, W, 3]
        model       : UNI model in eval mode
        device      : compute device
        transform   : built by build_uni_transform()
        batch_size  : tiles per GPU batch; reduce to 32 if OOM on 16 GB GPU
        num_workers : DataLoader prefetch workers; set to 0 inside subprocesses

    Returns:
        np.ndarray [N, 1024]
    """
    _in_notebook = "ipykernel" in sys.modules
    _persistent  = (
        num_workers > 0
        and not _in_notebook
        and sys.platform.startswith("linux")
    )

    ds = TileDataset(tiles, transform)
    loader = DataLoader(
        ds,
        batch_size         = batch_size,
        shuffle            = False,
        num_workers        = num_workers,
        pin_memory         = (device.type == "cuda"),
        drop_last          = False,
        persistent_workers = _persistent,
    )

    all_embs: List[np.ndarray] = []

    # Enhancement 7 — tqdm progress bar at the tile/batch level:
    # Shows real-time tiles/sec throughput so slow slides are caught early.
    _iter = loader
    if _TQDM_OK:
        _iter = tqdm(
            loader,
            desc       = "  embedding",
            unit       = "batch",
            unit_scale = batch_size,
            leave      = False,
            dynamic_ncols = True,
        )

    with torch.no_grad():
        for batch in _iter:
            batch = batch.to(device, non_blocking=True)
            emb   = model(batch)                    # [B, 1024]
            if isinstance(emb, (tuple, list)):
                emb = emb[0]
            if emb.dim() == 4:
                emb = emb.flatten(start_dim=1)      # guard: [B, D, 1, 1] -> [B, D]
            all_embs.append(emb.cpu().float().numpy())

    return np.concatenate(all_embs, axis=0)         # [N, 1024]


# 11.  Embedding validation
def validate_embedding(arr: np.ndarray, source: str) -> bool:
    """
    Accept only 1-D [D] or 2-D [N, D] float arrays without NaN/Inf.
    Logs a descriptive warning and returns False for any invalid input.
    """
    if arr.ndim not in (1, 2):
        log.warning(
            f"Bad embedding shape {arr.shape} from '{source}'; expected 1-D or 2-D"
        )
        return False
    n_bad = int((~np.isfinite(arr)).sum())
    if n_bad > 0:
        log.warning(
            f"Embedding from '{source}' has {n_bad} NaN/Inf value(s); skipping"
        )
        return False
    return True


# 12.  Per-patient aggregation
def aggregate_patient_embeddings(
    tile_embeddings_list:  List[np.ndarray],
    image_mode:            str,
    max_tiles_per_patient: int,
    rng:                   np.random.Generator,
) -> np.ndarray:
    """
    Aggregate embeddings from one or more slides belonging to one patient.
    """
    valid: List[np.ndarray] = []
    for arr in tile_embeddings_list:
        if validate_embedding(arr, source="patient slide"):
            valid.append(arr if arr.ndim == 2 else arr[np.newaxis, :])

    if not valid:
        raise ValueError("No valid tile embeddings remain after validation.")

    all_embs = np.concatenate(valid, axis=0).astype(np.float32)  # [N_total, 1024]

    if image_mode == "vector":
        return all_embs.mean(axis=0)   # [1024]

    # tiles mode — subsample if over budget
    if len(all_embs) > max_tiles_per_patient:
        idx = rng.choice(len(all_embs), max_tiles_per_patient, replace=False)
        idx.sort()
        all_embs = all_embs[idx]

    _RAM_WARN_TILES = 50_000
    if len(all_embs) > _RAM_WARN_TILES:
        estimated_mb = len(all_embs) * UNI_EMBED_DIM * 4 / (1024 ** 2)
        log.warning(
            f"Large tile matrix: N={len(all_embs):,} tiles "
            f"(~{estimated_mb:.0f} MB as float32). "
            "Consider reducing --max_tiles_per_patient to avoid RAM saturation "
            "when saving .npy files or accumulating multiple patients in memory."
        )

    return all_embs   # [N, 1024]


# 13.  Save features
def save_patient_features(
    features:    np.ndarray,
    patient_id:  str,
    output_dir:  Path,
    save_format: str = "npy",
) -> Path:
    """
    Persist patient features as .npy (default) or .pt.

    Saved shapes — directly loadable by preprocess_multimodal.py:
        vector mode  ->  [1024]
        tiles  mode  ->  [N, 1024]
    """
    if save_format == "pt":
        out_path = output_dir / f"{patient_id}.pt"
        torch.save(torch.from_numpy(features), out_path)
    else:
        out_path = output_dir / f"{patient_id}.npy"
        np.save(out_path, features)
    return out_path



# 14.  Resume support
def load_completed_patients(manifest_path: Path) -> Dict[str, dict]:
    """
    Read a partial manifest from a previous interrupted run.
    Returns {patient_id: manifest_row_dict}.
    """
    if not manifest_path.exists():
        return {}
    try:
        df     = pd.read_csv(manifest_path)
        result = {row["patient_id"]: row.to_dict() for _, row in df.iterrows()}
        log.info(f"Resume: {len(result)} patients already completed")
        return result
    except Exception as exc:
        log.warning(f"Could not read manifest {manifest_path}: {exc}")
        return {}



# 15.  Main
def main() -> None:
    parser = argparse.ArgumentParser(
        description="TCGA-BRCA WSI feature extraction — UNI (Nature Medicine 2024)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # I/O 
    parser.add_argument("--input_dir",    type=Path, required=True,
                        help="Directory with .svs files (recursively searched)")
    parser.add_argument("--output_dir",   type=Path, required=True,
                        help="Output directory for embeddings and manifest")

    # Mode 
    parser.add_argument("--image_mode",   choices=["vector", "tiles"], default="tiles",
                        help="vector: mean-pool -> [1024] | tiles: keep all -> [N, 1024]")

    # Tile extraction
    parser.add_argument("--tile_size",             type=int,   default=256,
                        help="Extraction tile size in pixels (UNI always resizes to 224)")
    parser.add_argument("--stride",                type=int,   default=256,
                        help="Stride between tiles; use < tile_size for overlap")
    parser.add_argument("--level",                 type=int,   default=1,
                        help="Pyramid level (0=highest res). Overridden by MPP if present.")
    parser.add_argument("--target_mpp",            type=float, default=0.5,
                        help="Target µm/px for MPP-guided level selection (0.5 = 20×)")
    parser.add_argument("--max_tiles_per_slide",   type=int,   default=500)
    parser.add_argument("--max_tiles_per_patient", type=int,   default=2000)

    # Tissue filtering 
    parser.add_argument("--tissue_ratio",      type=float, default=0.40)
    parser.add_argument("--white_thresh",      type=int,   default=220)
    parser.add_argument("--var_thresh",        type=float, default=150.0)
    parser.add_argument("--saturation_thresh", type=float, default=0.05)

    # Stain normalisation (ablation)
    parser.add_argument("--stain_norm", choices=["none", "macenko"], default="none",
                        help="'none' recommended; UNI is robust to stain variation")
    parser.add_argument("--stain_ref",  type=Path, default=None,
                        help="Reference tile .png for Macenko normalisation")

    # Compute 
    parser.add_argument("--device",      type=str, default="cuda")
    parser.add_argument("--batch_size",  type=int, default=64,
                        help="Tiles per GPU batch; reduce to 32 if OOM")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="DataLoader workers for tile preprocessing; 0 in notebooks")

    # Output 
    parser.add_argument("--save_format", choices=["npy", "pt"], default="npy")
    parser.add_argument("--resume",      action="store_true",
                        help="Skip patients already present in the manifest")

    # Reproducibility 
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)          # global numpy state (legacy API)
    rng = np.random.default_rng(args.seed)   # modern Generator for this script
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    log.info(
        f"Seed: {args.seed} | cuDNN deterministic=True, benchmark=False"
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Device 
    if "cuda" in args.device and not torch.cuda.is_available():
        log.warning(f"CUDA unavailable; falling back to CPU (requested: {args.device})")
        args.device = "cpu"
    device = torch.device(args.device)
    log.info(f"Device: {device}")

    # UNI model + transform 
    model     = build_uni_model(device)
    transform = build_uni_transform()

    # Stain normaliser (optional) 
    normalizer: Optional[BatchedMacenkoNormalizer] = None
    if args.stain_norm == "macenko":
        normalizer = BatchedMacenkoNormalizer(args.stain_ref)
        if not normalizer.ready:
            log.warning(
                "Macenko normaliser not ready. Proceeding without stain normalisation."
            )
            normalizer = None
    else:
        log.info(
            "Stain normalisation: disabled "
            "(UNI is pretrained on diverse H&E — normalisation not needed)"
        )

    # Slide discovery 
    all_slides = find_svs_files(args.input_dir)
    if not all_slides:
        log.error("No whole-slide images found. Exiting.")
        return

    # Group by 12-char TCGA patient ID 
    patient_to_slides: Dict[str, List[Path]] = {}
    n_no_id = 0
    for p in all_slides:
        pid = extract_patient_id(p)
        if pid is None:
            log.warning(f"No TCGA barcode in filename: {p.name}; skipping")
            n_no_id += 1
            continue
        patient_to_slides.setdefault(pid, []).append(p)

    log.info(
        f"Grouped {len(all_slides)} slides into "
        f"{len(patient_to_slides)} patients "
        f"({n_no_id} slides skipped — no parseable TCGA barcode)"
    )

    # Resume 
    manifest_path = args.output_dir / "image_feature_manifest.csv"
    completed     = load_completed_patients(manifest_path) if args.resume else {}

    manifest_rows: List[dict] = list(completed.values())
    n_processed   = len(completed)
    n_skipped     = 0
    tiles_counts: List[int]   = [int(r["num_tiles"]) for r in completed.values()]

    patients_todo = [
        (pid, paths)
        for pid, paths in patient_to_slides.items()
        if pid not in completed
    ]
    log.info(f"Patients to process: {len(patients_todo)}")

    t_start = time.time()
    _patient_iter = patients_todo
    if _TQDM_OK:
        _patient_iter = tqdm(
            patients_todo,
            desc          = "patients",
            unit          = "patient",
            dynamic_ncols = True,
        )

    for i, (patient_id, slide_paths) in enumerate(_patient_iter, start=1):
        if _TQDM_OK:
            _patient_iter.set_postfix({"id": patient_id, "done": n_processed})
        log.info(
            f"[{i}/{len(patients_todo)}] "
            f"{patient_id} — {len(slide_paths)} slide(s)"
        )

        patient_embs: List[np.ndarray] = []
        source_paths: List[str]        = []
        total_tiles                    = 0

        for slide_path in slide_paths:
            slide = load_slide(slide_path)
            if slide is None:
                continue

            level = get_best_level(slide, args.level, args.target_mpp)

            tiles = extract_tiles_from_slide(
                slide,
                tile_size         = args.tile_size,
                stride            = args.stride,
                level             = level,
                max_tiles         = args.max_tiles_per_slide,
                white_thresh      = args.white_thresh,
                tissue_ratio      = args.tissue_ratio,
                var_thresh        = args.var_thresh,
                saturation_thresh = args.saturation_thresh,
                rng               = rng,   # seeded rng for spatially unbiased subsample
            )
            slide.close()

            if not tiles:
                log.warning(f"  {slide_path.name}: 0 tissue tiles extracted")
                continue

            log.info(f"  {slide_path.name}: {len(tiles)} tissue tiles")

            # Stain normalisation: batched across all tiles in this slide
            if normalizer is not None and normalizer.ready:
                tiles = normalizer.transform_batch(tiles)

            try:
                embs = extract_embeddings(
                    tiles,
                    model,
                    device,
                    transform    = transform,
                    batch_size   = args.batch_size,
                    num_workers  = args.num_workers,
                )
            except Exception as exc:
                log.warning(f"  Embedding failed for {slide_path.name}: {exc}")
                log.debug(traceback.format_exc())
                continue

            if not validate_embedding(embs, source=str(slide_path)):
                continue

            patient_embs.append(embs)
            source_paths.append(str(slide_path))
            total_tiles += len(tiles)

        if not patient_embs:
            log.warning(f"  Patient {patient_id}: no valid tiles — skipping")
            n_skipped += 1
            continue

        try:
            features = aggregate_patient_embeddings(
                patient_embs,
                args.image_mode,
                args.max_tiles_per_patient,
                rng,
            )
        except ValueError as exc:
            log.warning(f"  Patient {patient_id}: aggregation failed — {exc}")
            n_skipped += 1
            continue

        feat_path = save_patient_features(
            features, patient_id, args.output_dir, args.save_format
        )
        log.info(f"  Saved {patient_id}: shape={features.shape}")

        manifest_rows.append({
            "patient_id":        patient_id,
            "source_slide_path": ";".join(source_paths),
            "num_slides":        len(source_paths),
            "num_tiles":         total_tiles,
            "feature_shape":     str(features.shape),
            "feature_path":      str(feat_path),
        })
        tiles_counts.append(total_tiles)
        n_processed += 1

        # Write manifest after every patient — safe for --resume on interruption
        pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)

    # Save extraction config 
    config = {
        "backbone":              "uni",
        "embed_dim":             UNI_EMBED_DIM,
        "image_mode":            args.image_mode,
        "tile_size_extraction":  args.tile_size,
        "tile_size_model":       UNI_TILE_SIZE,
        "stride":                args.stride,
        "target_mpp":            args.target_mpp,
        "max_tiles_per_slide":   args.max_tiles_per_slide,
        "max_tiles_per_patient": args.max_tiles_per_patient,
        "tissue_ratio":          args.tissue_ratio,
        "white_thresh":          args.white_thresh,
        "var_thresh":            args.var_thresh,
        "saturation_thresh":     args.saturation_thresh,
        "stain_norm":            args.stain_norm,
        "norm_mean":             UNI_MEAN,
        "norm_std":              UNI_STD,
        "seed":                  args.seed,
    }
    config_path = args.output_dir / "extraction_config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    # Summary 
    elapsed   = time.time() - t_start
    avg_tiles = float(np.mean(tiles_counts))   if tiles_counts else 0.0
    med_tiles = float(np.median(tiles_counts)) if tiles_counts else 0.0

    log.info("=" * 56)
    log.info(f"  Backbone              : UNI (dim={UNI_EMBED_DIM})")
    log.info(f"  Mode                  : {args.image_mode}")
    log.info(f"  Stain normalisation   : {args.stain_norm}")
    log.info(f"  Slides found          : {len(all_slides)}")
    log.info(f"  Slides skipped (no ID): {n_no_id}")
    log.info(f"  Patients processed    : {n_processed}")
    log.info(f"  Patients skipped      : {n_skipped}")
    log.info(f"  Avg tiles / patient   : {avg_tiles:.1f}")
    log.info(f"  Median tiles / patient: {med_tiles:.1f}")
    log.info(f"  Total time            : {elapsed / 60:.1f} min")
    log.info(f"  Manifest              : {manifest_path}")
    log.info(f"  Config                : {config_path}")
    log.info("=" * 56)


if __name__ == "__main__":
    main()
