"""Part 1 data: Oxford-IIIT Pet, with a hierarchy (species -> breed) and honest splits.

Why this dataset
----------------
37 cat and dog breeds, ~7.4k images, and torchvision exposes BOTH labels we need:
`category` (37 fine-grained breeds) and `binary-category` (2 species: cat / dog).
That gives a real hierarchy from one single source, so the hierarchical extension
is not confounded by dataset bias (every class comes from the same collection,
the same photographers and the same capture conditions).

Splits
------
The dataset ships an official `trainval` / `test` split. We keep `test` untouched
as the held-out set, and carve a stratified validation set out of `trainval`.
The assignment requires that duplicates and related versions of the same image
stay in the same split, so splitting is done over *duplicate groups* found with a
perceptual hash, never over raw indices.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "data" / "oxford_pet"
SPLIT_FILE = ROOT / "data" / "pets_splits.json"
STATS_FILE = ROOT / "reports" / "pets_dataset_stats.json"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SPECIES_NAMES = ("cat", "dog")


# ----------------------------------------------------------------------
# Perceptual hashing, so near-duplicates cannot straddle a split
# ----------------------------------------------------------------------

def dhash(image: Image.Image, size: int = 8) -> str:
    """Difference hash: 64-bit fingerprint of the image's gradient pattern."""
    small = image.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    arr = np.asarray(small, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    return "".join("1" if b else "0" for b in bits)


def duplicate_groups(hashes: list[str], max_distance: int = 4) -> list[int]:
    """Union-find over hashes within `max_distance` Hamming bits. Returns a group id per item."""
    n = len(hashes)
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    # Bucket by hash prefix to avoid an O(n^2) scan. Buckets over 400 are skipped (below).
    packed = np.array([[int(c) for c in h] for h in hashes], dtype=np.uint8)
    buckets: dict[str, list[int]] = defaultdict(list)
    for i, h in enumerate(hashes):
        for start in (0, 16, 32, 48):  # any pair within 3 bits shares one; ~10% of 4-bit pairs share none
            buckets[f"{start}:{h[start:start + 16]}"].append(i)
    for members in buckets.values():
        if len(members) < 2 or len(members) > 400:
            continue
        block = packed[members]
        dist = (block[:, None, :] != block[None, :, :]).sum(-1)
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                if dist[a, b] <= max_distance:
                    union(members[a], members[b])
    roots = {}
    out = []
    for i in range(n):
        r = find(i)
        out.append(roots.setdefault(r, len(roots)))
    return out


# ----------------------------------------------------------------------
# Split construction
# ----------------------------------------------------------------------

@dataclass
class Splits:
    train: list[int]
    val: list[int]
    test: list[int]
    breed_names: list[str]
    meta: dict


def _raw(split: str) -> OxfordIIITPet:
    return OxfordIIITPet(
        root=str(DATA_ROOT), split=split,
        target_types=["category", "binary-category"], download=False,
    )


def build_splits(val_fraction: float = 0.2, seed: int = 1337, force: bool = False) -> Splits:
    """Stratified train/val split of the official trainval set, duplicate-group aware."""
    if SPLIT_FILE.is_file() and not force:
        data = json.loads(SPLIT_FILE.read_text())
        return Splits(data["train"], data["val"], data["test"], data["breed_names"], data["meta"])

    trainval = _raw("trainval")
    test = _raw("test")
    breed_names = list(trainval.classes)

    # `_labels` / `_bin_labels` are plain lists on the torchvision dataset, so
    # reading them avoids decoding 3680 JPEGs just to learn their classes.
    labels = list(trainval._labels)
    hashes = [dhash(Image.open(p)) for p in trainval._images]
    groups = duplicate_groups(hashes)

    # One group = one atomic unit. Its label is its majority label.
    by_group: dict[int, list[int]] = defaultdict(list)
    for idx, g in enumerate(groups):
        by_group[g].append(idx)
    multi = {g: m for g, m in by_group.items() if len(m) > 1}

    rng = np.random.default_rng(seed)
    group_label = {g: Counter(labels[i] for i in m).most_common(1)[0][0] for g, m in by_group.items()}
    per_class: dict[int, list[int]] = defaultdict(list)
    for g, lab in group_label.items():
        per_class[lab].append(g)

    train_idx: list[int] = []
    val_idx: list[int] = []
    for lab, gs in per_class.items():
        gs = sorted(gs)
        rng.shuffle(gs)
        n_val_groups = max(1, round(len(gs) * val_fraction))
        for g in gs[:n_val_groups]:
            val_idx.extend(by_group[g])
        for g in gs[n_val_groups:]:
            train_idx.extend(by_group[g])
    train_idx.sort()
    val_idx.sort()

    meta = {
        "source": "Oxford-IIIT Pet (Parkhi et al., 2012), https://www.robots.ox.ac.uk/~vgg/data/pets/",
        "licence": "Creative Commons Attribution-ShareAlike 4.0 (images), see dataset page",
        "official_split": {"trainval": len(trainval), "test": len(test)},
        "val_fraction_of_trainval": val_fraction,
        "seed": seed,
        "dedup": {
            "method": "8x8 difference hash, Hamming distance <= 4, union-find grouping",
            "groups_total": len(by_group),
            "groups_with_more_than_one_image": len(multi),
            "images_in_multi_image_groups": sum(len(m) for m in multi.values()),
            "note": "all images of a duplicate group are assigned to the same split",
        },
        "hierarchy": {"levels": ["species", "breed"], "species": list(SPECIES_NAMES),
                      "n_breeds": len(breed_names)},
    }
    splits = Splits(train_idx, val_idx, list(range(len(test))), breed_names, meta)
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_FILE.write_text(json.dumps({
        "train": splits.train, "val": splits.val, "test": splits.test,
        "breed_names": breed_names, "meta": meta,
    }))
    return splits


def breed_to_species(splits: Splits | None = None) -> torch.Tensor:
    """Tensor of length 37 mapping each breed index to its species index (0 cat, 1 dog)."""
    trainval = _raw("trainval")
    table = torch.full((len(trainval.classes),), -1, dtype=torch.long)
    for breed, species in zip(trainval._labels, trainval._bin_labels):
        table[int(breed)] = int(species)
    assert (table >= 0).all(), "some breed never appeared in trainval"
    return table


# ----------------------------------------------------------------------
# Dataset wrapper + transforms
# ----------------------------------------------------------------------

def eval_transform(size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(int(size * 1.14), antialias=True),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def train_transform(size: int = 224, strength: str = "standard") -> transforms.Compose:
    ops: list = [
        transforms.RandomResizedCrop(size, scale=(0.65, 1.0), antialias=True),
        transforms.RandomHorizontalFlip(),
    ]
    if strength == "standard":
        ops += [transforms.ColorJitter(0.25, 0.25, 0.25, 0.04),
                transforms.RandomRotation(12)]
    ops += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if strength == "standard":
        ops.append(transforms.RandomErasing(p=0.25, scale=(0.02, 0.12)))
    return transforms.Compose(ops)


class PetsSplit(Dataset):
    """One split. Yields (image_tensor, breed_idx, species_idx)."""

    def __init__(self, which: str, transform, splits: Splits | None = None):
        splits = splits or build_splits()
        self.which = which
        self.transform = transform
        source = "test" if which == "test" else "trainval"
        self.base = _raw(source)
        self.indices = {"train": splits.train, "val": splits.val, "test": splits.test}[which]
        self.breed_names = splits.breed_names

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        img, (breed, species) = self.base[self.indices[i]]
        return self.transform(img), int(breed), int(species)

    def labels(self) -> list[int]:
        """Breed label per item, read from the dataset's label list (no image decoding)."""
        return [int(self.base._labels[j]) for j in self.indices]

    def species_labels(self) -> list[int]:
        return [int(self.base._bin_labels[j]) for j in self.indices]


def loaders(batch_size: int = 32, size: int = 224, aug: str = "standard",
            workers: int = 4, splits: Splits | None = None) -> dict[str, DataLoader]:
    splits = splits or build_splits()
    out = {}
    for which in ("train", "val", "test"):
        tf = train_transform(size, aug) if which == "train" else eval_transform(size)
        ds = PetsSplit(which, tf, splits)
        out[which] = DataLoader(
            ds, batch_size=batch_size, shuffle=(which == "train"),
            num_workers=workers, pin_memory=False, drop_last=False,
            persistent_workers=workers > 0,
        )
    return out


# ----------------------------------------------------------------------
# EDA record required by the assignment
# ----------------------------------------------------------------------

def write_stats(splits: Splits | None = None) -> dict:
    """Record source, class distribution and split sizes to reports/."""
    splits = splits or build_splits()
    b2s = breed_to_species(splits)
    out = {"meta": splits.meta, "splits": {}, "class_distribution": {}}
    for which in ("train", "val", "test"):
        ds = PetsSplit(which, eval_transform(64), splits)
        labs = ds.labels()
        counts = Counter(labs)
        out["splits"][which] = {
            "n_images": len(labs),
            "n_classes": len(counts),
            "species": {SPECIES_NAMES[s]: sum(c for b, c in counts.items() if int(b2s[b]) == s)
                        for s in (0, 1)},
            "min_class": min(counts.values()), "max_class": max(counts.values()),
        }
        out["class_distribution"][which] = {
            splits.breed_names[b]: counts.get(b, 0) for b in range(len(splits.breed_names))
        }
    STATS_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATS_FILE.write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    s = build_splits(force=True)
    stats = write_stats(s)
    print(json.dumps({"meta": stats["meta"], "splits": stats["splits"]}, indent=2))
