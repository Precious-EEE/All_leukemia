"""Dataset indexing, leakage-aware splitting and PyTorch datasets.

Every dataset is turned into a DataFrame with columns:
    path     - image file
    label    - binary target: 1 = leukaemic blast (ALL), 0 = normal / benign
    subtype  - fine-grained class where available (else equal to label)
    patient  - subject identifier used for group-aware splitting
    dataset  - source dataset name
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

IMG_EXT = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def _images(root: str | Path) -> list[Path]:
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMG_EXT)


# --------------------------------------------------------------------------- #
# Dataset indexers
# --------------------------------------------------------------------------- #
def index_cnmc(root: str | Path) -> pd.DataFrame:
    """C-NMC 2019 (ISBI challenge). Files look like ``.../all/UID_11_10_1_all.bmp``
    or ``.../hem/UID_H10_43_1_hem.bmp``; the token after ``UID_`` is the subject."""
    rows = []
    for p in _images(root):
        cls = p.parent.name.lower()
        if cls not in ("all", "hem"):
            continue
        m = re.match(r"UID_(H?\d+)_", p.name)
        if m is None:
            continue  # unlabeled / unknown file
        lab = int(cls == "all")
        rows.append(dict(path=str(p), label=lab, subtype=lab, patient=f"cnmc_{m.group(1)}", dataset="cnmc"))
    return pd.DataFrame(rows)


def index_allidb2(root: str | Path) -> pd.DataFrame:
    """ALL-IDB2: ``ImXXX_Y.tif`` with Y=1 blast, Y=0 normal. No patient IDs are
    published, so every image is its own group (only used as an external test set)."""
    rows = []
    for p in _images(root):
        m = re.match(r"Im(\d+)_([01])$", p.stem)
        if m is None:
            continue
        lab = int(m.group(2))
        rows.append(dict(path=str(p), label=lab, subtype=lab, patient=f"allidb2_{m.group(1)}", dataset="allidb2"))
    return pd.DataFrame(rows)


ARIA_SUBTYPES = ["benign", "early", "pre", "pro"]


def _aria_subtype(folder: str) -> int | None:
    f = folder.lower()
    if "benign" in f or "hematogone" in f:
        return 0
    if "early" in f:
        return 1
    if "pre" in f:
        return 2
    if "pro" in f:
        return 3
    return None


def index_aria(root: str | Path, subset: str = "Original") -> pd.DataFrame:
    """Kaggle ALL dataset (Aria et al., 3,256 PBS images from 89 patients;
    Benign / Early Pre-B / Pre-B / Pro-B). Uses the ``Original`` images if that
    folder exists. Patient IDs are not released, so groups are per image."""
    root = Path(root)
    if (root / subset).is_dir():
        root = root / subset
    rows = []
    for p in _images(root):
        st = _aria_subtype(p.parent.name)
        if st is None:
            continue
        rows.append(dict(path=str(p), label=int(st > 0), subtype=st,
                         patient=f"aria_{p.parent.name}_{p.stem}", dataset="aria"))
    return pd.DataFrame(rows)


INDEXERS = {"cnmc": index_cnmc, "allidb2": index_allidb2, "aria": index_aria}


def index_dataset(name: str, root: str | Path) -> pd.DataFrame:
    df = INDEXERS[name](root)
    if df.empty:
        raise FileNotFoundError(f"No images for dataset '{name}' found under {root}. See README for layout.")
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def split_dataframe(df: pd.DataFrame, mode: str = "patient", seed: int = 0,
                    val_frac: float = 0.15, test_frac: float = 0.15) -> pd.DataFrame:
    """Add a ``split`` column (train/val/test).

    mode="patient": all images of a subject land in the same split (no leakage).
    mode="image":   naive per-image split, as used in much prior work (leaky).
    Splits are stratified by the (majority) label of each group.
    """
    df = df.copy()
    groups = df["patient"] if mode == "patient" else df["path"]
    df["_g"] = groups.values
    glab = df.groupby("_g")["label"].agg(lambda s: int(s.mean() >= 0.5))
    rng = np.random.default_rng(seed)
    assign = {}
    for _, gids in glab.groupby(glab):
        ids = gids.index.to_numpy().copy()
        rng.shuffle(ids)
        n = len(ids)
        n_test = max(1, round(n * test_frac))
        n_val = max(1, round(n * val_frac))
        for g in ids[:n_test]:
            assign[g] = "test"
        for g in ids[n_test:n_test + n_val]:
            assign[g] = "val"
        for g in ids[n_test + n_val:]:
            assign[g] = "train"
    df["split"] = df["_g"].map(assign)
    return df.drop(columns="_g")


def leakage_report(df: pd.DataFrame) -> dict:
    """Number of patients shared between splits (should be 0 for patient mode)."""
    s = {k: set(v["patient"]) for k, v in df.groupby("split")}
    tr, va, te = s.get("train", set()), s.get("val", set()), s.get("test", set())
    return {"train_test_shared_patients": len(tr & te), "train_val_shared_patients": len(tr & va)}


# --------------------------------------------------------------------------- #
# Torch dataset
# --------------------------------------------------------------------------- #
def build_transforms(img_size: int = 224, train: bool = False):
    if train:
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
            T.RandomApply([T.RandomRotation(90)], p=0.5),
            T.ColorJitter(0.2, 0.2, 0.2, 0.02),
            T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


class CellDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform, target: str = "label"):
        self.paths = df["path"].tolist()
        self.targets = df[target].astype(int).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), torch.tensor(self.targets[i])
