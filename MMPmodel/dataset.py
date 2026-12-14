"""
dataset.py
PyTorch Dataset for the TCGA-BRCA multimodal PAM50 pipeline.

leakage contract
This file does NOT contain split_samples().  Splitting is performed
  once, and only once, by prepare_splits.py.
All scripts must load pre-saved pkl files via load_split().
Calling the removed split_samples() will raise a clear ImportError
  so that code written against the old API fails loudly at import time.

Sample dict contract (produced by preprocess_multimodal.py + prepare_splits.py)
{
    "patient_id"        : str,
    "genomics_features" : np.ndarray[G],         float32
    "image_features"    : np.ndarray[D] or [N,D], float32
    "clinical_features" : np.ndarray[C],          float32  (already scaled)
    "label"             : int,                    0–4
    "modality_mask"     : np.ndarray[3],          float32 {0,1}
}
"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from pipeline_config import (
    NUM_CLASSES,
    PAM50_CLASSES,
    SPLIT_META,
    TRAIN_PKL,
    VAL_PKL,
    TEST_PKL,
    require_split_files,
)


# Patch selection (run before pooling)
def select_dominant_clusters(
    embeddings: np.ndarray,
    k: int,
    keep_frac: float,
    min_tiles: int,
    seed: int,
) -> np.ndarray:
    """
    Unsupervised patch selection on one patient's UNI tile embeddings.

    diagnose_image_embeddings.py found a ~0.47 macro-F1 ceiling on plain
    mean-pooled tile embeddings, and probe_image_mil.py showed trained
    attention-MIL pooling doesn't raise that ceiling either — the pooled
    vector is built from tumor + stroma + necrosis + artifact tiles all
    mixed together. This keeps only the dominant tissue-morphology
    cluster(s), so pooling (mean or attention) operates on a cleaner set.

    Method (Jaber et al. 2020-style; this pipeline has no ROI masks or
    tumor-purity field, see preprocessing_multimodal.py, so there is no
    ground truth to identify "tumor" clusters directly):
      1. L2-normalize embeddings (UNI embeddings are already compared via
         cosine elsewhere in this project, e.g. diagnose_image_embeddings.py's
         kNN probe — L2-norm + Euclidean k-means is monotonically
         equivalent to cosine k-means)
      2. k-means with k clusters
      3. Rank clusters by tile count, largest first
      4. Keep the smallest set of largest clusters whose tiles cover
         >= keep_frac of the patient's tissue

    ASSUMPTION, not a guarantee: these are TCGA "Primary Tumor" slides, so
    the dominant tissue morphology is presumed tumor-enriched. A patient
    whose dominant cluster is actually stroma (e.g. a low-cellularity
    tumor) will have the wrong cluster kept — there's no way to verify this
    per patient without pixel-level annotations this pipeline doesn't have.

    Patients at or below min_tiles are returned unfiltered.
    """
    n = embeddings.shape[0]
    if n <= min_tiles:
        return np.arange(n)

    k_eff = min(k, n)
    if k_eff < 2:
        return np.arange(n)

    unit_embeddings = normalize(embeddings, norm="l2", axis=1)
    cluster_ids = KMeans(n_clusters=k_eff, n_init=10, random_state=seed).fit_predict(
        unit_embeddings
    )

    sizes = np.bincount(cluster_ids, minlength=k_eff)
    order = np.argsort(sizes)[::-1]  # largest cluster first

    target = max(int(np.ceil(keep_frac * n)), min_tiles)
    kept_clusters: list[int] = []
    covered = 0
    for c in order:
        kept_clusters.append(int(c))
        covered += int(sizes[c])
        if covered >= target:
            break

    idx = np.where(np.isin(cluster_ids, kept_clusters))[0]
    idx.sort()  # preserve original (approximate spatial) tile ordering
    return idx



# Hard guard — remove the old split_samples API so any leftover caller
def split_samples(*args: Any, **kwargs: Any) -> None:  # type: ignore[return]
    raise RuntimeError(
        "split_samples() has been removed from dataset.py to prevent accidental "
        "re-splitting.  Use prepare_splits.py to create splits and load them "
        "with load_split()."
    )


def get_dataloaders(*args: Any, **kwargs: Any) -> None:  # type: ignore[return]
    raise RuntimeError(
        "get_dataloaders() has been removed from dataset.py.  "
        "Load splits via load_split() and construct DataLoaders explicitly "
        "in training.py / testing.py."
    )



# Split loading
def load_split(splits_dir: Path | str, split: str) -> list[dict]:
   
    splits_dir = Path(splits_dir)
    require_split_files(splits_dir)

    name_map = {"train": TRAIN_PKL, "val": VAL_PKL, "test": TEST_PKL}
    if split not in name_map:
        raise ValueError(f"split must be one of {list(name_map)}, got '{split}'")

    pkl_path = splits_dir / name_map[split]
    with open(pkl_path, "rb") as fh:
        samples = pickle.load(fh)

    return samples


def load_all_splits(splits_dir: Path | str) -> tuple[list[dict], list[dict], list[dict]]:
    splits_dir = Path(splits_dir)
    train = load_split(splits_dir, "train")
    val   = load_split(splits_dir, "val")
    test  = load_split(splits_dir, "test")
    return train, val, test


def load_samples(pkl_path: str | Path) -> list[dict]:
    with open(pkl_path, "rb") as fh:
        return pickle.load(fh)

# Dataset
class MultimodalDataset(Dataset):
    def __init__(
        self,
        samples:         list[dict],
        augment:         bool  = False,
        split:           str   = "unknown",
        patch_selection: bool  = False,
        patch_k:         int   = 10,
        patch_keep_frac: float = 0.5,
        patch_min_tiles: int   = 20,
        patch_seed:      int   = 42,
    ) -> None:
        if not samples:
            raise ValueError("samples list is empty.")
        self.samples = samples
        self.augment = augment
        self.split   = split
        self.patch_selection = patch_selection

        # Guard: augmentation must only be active on training data.
        if augment and split not in ("train", "unknown"):
            warnings.warn(
                f"MultimodalDataset(augment=True) on split='{split}'. "
                "Augmentation should only be enabled for the training split.",
                stacklevel=2,
            )

        # Pre-compute feature dims from first sample
        s = samples[0]
        self.genomics_dim  = s["genomics_features"].shape[0]
        self.image_dim     = s["image_features"].shape[-1]  # [D] or [N,D] → D
        self.clinical_dim  = s["clinical_features"].shape[0]

        # Patch selection indices, keyed by patient_id — computed eagerly so
        # every worker process (and every epoch) reuses the same selection
        # instead of re-clustering on every DataLoader re-spawn.
        self._patch_idx: dict[str, np.ndarray] = {}
        if self.patch_selection:
            for sample in self.samples:
                feats = sample["image_features"]
                if feats.ndim == 2:
                    self._patch_idx[sample["patient_id"]] = select_dominant_clusters(
                        feats, patch_k, patch_keep_frac, patch_min_tiles, patch_seed,
                    )

    # Dunder 

    def __len__(self) -> int:
        return len(self.samples)

    def __repr__(self) -> str:
        return (
            f"MultimodalDataset(split={self.split!r}, n={len(self)}, "
            f"genomics_dim={self.genomics_dim}, image_dim={self.image_dim}, "
            f"clinical_dim={self.clinical_dim}, augment={self.augment})"
        )

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]

        image_arr = s["image_features"]
        if self.patch_selection and s["patient_id"] in self._patch_idx:
            image_arr = image_arr[self._patch_idx[s["patient_id"]]]

        genomics = torch.from_numpy(s["genomics_features"].astype(np.float32))   # [G]
        clinical = torch.from_numpy(s["clinical_features"].astype(np.float32))   # [C]
        image    = torch.from_numpy(image_arr.astype(np.float32))                # [D] or [N,D]
        mask     = torch.from_numpy(s["modality_mask"].astype(np.float32))       # [3]
        label    = torch.tensor(int(s["label"]), dtype=torch.long)               # scalar

    
        if self.augment:
            noise    = torch.randn_like(genomics) * 0.01
            genomics = genomics + noise * (genomics != 0).float()

        return {
            "genomics_features": genomics,
            "image_features":    image,
            "clinical_features": clinical,
            "modality_mask":     mask,
            "label":             label,
            "patient_id":        s["patient_id"],
        }



    def get_dims(self) -> dict[str, int]:
        
        return {
            "genomics_dim":  self.genomics_dim,
            "image_dim":     self.image_dim,
            "clinical_dim":  self.clinical_dim,
            "num_classes":   NUM_CLASSES,
        }

    def get_class_weights(self) -> torch.Tensor:
       
        if self.split not in ("train", "unknown"):
            warnings.warn(
                f"get_class_weights() called on split='{self.split}'. "
                "Class weights should only be derived from the training split.",
                stacklevel=2,
            )
        counts = torch.zeros(NUM_CLASSES)
        for s in self.samples:
            counts[int(s["label"])] += 1
        weights = 1.0 / counts.clamp(min=1)
        return (weights / weights.sum()) * NUM_CLASSES

    def patient_ids(self) -> list[str]:
        """Return list of patient IDs in dataset order."""
        return [s["patient_id"] for s in self.samples]


# Collate function
def collate_fn(batch: list[dict]) -> dict[str, Any]:
    """
    Custom collate that handles both vector [D] and tile [N, D] image modes
    in the same batch.  For tile mode, pads to max N and returns an
    image_tile_mask.

    Output keys match the model's forward() signature:
        genomics, image, clinical, label, modality_mask,
        image_tile_mask (None in vector mode), patient_id
    """
    image_vals = [b["image_features"] for b in batch]

    if image_vals[0].dim() == 2:          # tile mode [N, D]
        max_n     = max(v.shape[0] for v in image_vals)
        D         = image_vals[0].shape[1]
        image     = torch.zeros(len(batch), max_n, D)
        tile_mask = torch.zeros(len(batch), max_n)
        for i, v in enumerate(image_vals):
            n = v.shape[0]
            image[i, :n]     = v
            tile_mask[i, :n] = 1.0
        out_image     = image
        out_tile_mask = tile_mask
    else:                                  # vector mode [D]
        out_image     = torch.stack(image_vals)
        out_tile_mask = None

    return {
        "genomics":        torch.stack([b["genomics_features"]  for b in batch]),
        "image":           out_image,
        "clinical":        torch.stack([b["clinical_features"]  for b in batch]),
        "label":           torch.stack([b["label"]              for b in batch]),
        "modality_mask":   torch.stack([b["modality_mask"]      for b in batch]),
        "image_tile_mask": out_tile_mask,
        "patient_id":      [b["patient_id"]                     for b in batch],
    }


# Weighted sampler
def make_weighted_sampler(dataset: MultimodalDataset) -> WeightedRandomSampler:
    """
    Build a WeightedRandomSampler that up-samples minority PAM50 classes.
    Must only be used with the training dataset.
    """
    if dataset.split not in ("train", "unknown"):
        warnings.warn(
            f"make_weighted_sampler() called on split='{dataset.split}'. "
            "This sampler is intended for training only.",
            stacklevel=2,
        )
    class_weights  = dataset.get_class_weights()
    sample_weights = torch.tensor(
        [class_weights[int(s["label"])].item() for s in dataset.samples]
    )
    return WeightedRandomSampler(
        weights     = sample_weights,
        num_samples = len(sample_weights),
        replacement = True,
    )

# Sanity check (run as script)
if __name__ == "__main__":
    import sys

    splits_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/splits")

    print(f"\nLoading splits from {splits_dir} …")
    train_s, val_s, test_s = load_all_splits(splits_dir)

    train_ds = MultimodalDataset(train_s, augment=True,  split="train")
    val_ds   = MultimodalDataset(val_s,   augment=False, split="val")
    test_ds  = MultimodalDataset(test_s,  augment=False, split="test")

    for ds in (train_ds, val_ds, test_ds):
        print(f"  {ds}")

    loader = DataLoader(
        train_ds, batch_size=4, shuffle=True,
        num_workers=0, collate_fn=collate_fn
    )
    batch = next(iter(loader))
    print("\nFirst training batch:")
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k:22s}: shape={tuple(v.shape)}, dtype={v.dtype}")
        elif v is not None:
            print(f"  {k:22s}: {v[:2]} …")
        else:
            print(f"  {k:22s}: None")

    print("\n✓ dataset.py sanity check passed.")
