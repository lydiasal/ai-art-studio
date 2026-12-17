"""Read-only check: near-duplicate images across all of Oxford-IIIT Pet (trainval and test).

The split code (`src/data_pets.py`) only hashes the trainval images, and to save time it
compares two images only if they share one 16-bit block of their hash (and skips blocks
shared by more than 400 images). This script checks what that shortcut could miss:

1. It hashes every image with the same fingerprint (`data_pets.dhash`, an 8x8 difference
   hash) and reruns the split code's own grouping (`data_pets.duplicate_groups`) on
   trainval, to confirm today's hashes reproduce the recorded groups
   (`reports/pets_dataset_stats.json`).
2. It compares EVERY pair of the 7,349 images (no shortcut) at Hamming distance <= 4:
   - inside trainval: are there pairs the shortcut never compared?
   - between trainval and the official test split, which the split code never compared.
3. From the saved test logits (no model is run), it recomputes each model's test accuracy
   without the test images that have a near-identical copy in trainval.

It trains nothing and changes no split. It writes only reports/duplicates_check.json.

Usage:
    python -m src.check_duplicates --data <oxford-iiit-pet folder> --weights <folder with *_test_logits.pt>
The data folder must hold images/ and annotations/{trainval,test}.txt (the official download).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data_pets import dhash, duplicate_groups

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "duplicates_check.json"
MAX_DIST = 4
MODELS = ("analyzer_baseline", "analyzer_finetune", "analyzer_final")
POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def read_split(root: Path, name: str) -> list[list[str]]:
    """Rows of annotations/<name>.txt: image name, class id (1..37), species, breed id."""
    return [line.split() for line in (root / "annotations" / f"{name}.txt").read_text().splitlines()
            if line.strip() and not line.startswith("#")]


def popcount(x: np.ndarray) -> np.ndarray:
    out = np.zeros(x.shape, dtype=np.uint8)
    for shift in range(0, 64, 8):
        out += POP8[((x >> np.uint64(shift)) & np.uint64(0xFF)).astype(np.uint8)]
    return out


def groups_summary(group_ids: list[int]) -> dict:
    sizes = defaultdict(int)
    for g in group_ids:
        sizes[g] += 1
    multi = [s for s in sizes.values() if s > 1]
    return {"groups_with_more_than_one_image": len(multi), "images_in_multi_image_groups": sum(multi)}


def union_find(n: int, pairs: list[tuple[int, int]]) -> list[int]:
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return [find(i) for i in range(n)]


def same_partition(a: list[int], b: list[int]) -> bool:
    """True if two group-id lists put exactly the same items together."""
    return len(set(zip(a, b))) == len(set(a)) == len(set(b))


def main(data: Path, weights: Path) -> dict:
    trainval_rows, test_rows = read_split(data, "trainval"), read_split(data, "test")
    names = [r[0] for r in trainval_rows] + [r[0] for r in test_rows]
    tv = len(trainval_rows)
    print(f"hashing {len(names)} images ...")
    bit_strings = [dhash(Image.open(data / "images" / f"{n}.jpg")) for n in names]
    hashes = np.array([int(h, 2) for h in bit_strings], dtype=np.uint64)

    # 1. the split code's own grouping, rerun on today's trainval hashes
    shortcut_groups = duplicate_groups(bit_strings[:tv])
    recorded = json.loads((ROOT / "reports" / "pets_dataset_stats.json").read_text())["meta"]["dedup"]
    rerun = groups_summary(shortcut_groups)

    # 2. every pair, no shortcut
    pairs = []  # (i, j, distance), i < j
    for i in range(len(names) - 1):
        d = popcount(hashes[i] ^ hashes[i + 1:])
        for k in np.nonzero(d <= MAX_DIST)[0]:
            pairs.append((i, i + 1 + int(k), int(d[k])))
    tv_pairs = [(i, j, d) for i, j, d in pairs if j < tv]
    cross = [(i, j, d) for i, j, d in pairs if i < tv <= j]

    # which trainval pairs does the shortcut compare? (same blocks and 400 cap as data_pets.py)
    buckets = defaultdict(list)
    for i in range(tv):
        for start in (0, 16, 32, 48):
            buckets[(start, bit_strings[i][start:start + 16])].append(i)
    largest = max(len(m) for m in buckets.values())
    compared = set()
    for members in buckets.values():
        if 2 <= len(members) <= 400:
            compared.update((a, b) for x, a in enumerate(members) for b in members[x + 1:])
    missed = [(i, j, d) for i, j, d in tv_pairs if (i, j) not in compared]
    all_pairs_groups = union_find(tv, [(i, j) for i, j, _ in tv_pairs])

    # test images with a near-identical copy in trainval, by their smallest distance
    nearest = {}
    for i, j, d in cross:
        nearest[j] = min(d, nearest.get(j, MAX_DIST + 1))
    dup_test = {names[j] for j in nearest}

    result = {
        "about": "Read-only near-duplicate check over all of Oxford-IIIT Pet, written by "
                 "src/check_duplicates.py. Nothing was retrained and no split was changed.",
        "fingerprint": "8x8 difference hash (src.data_pets.dhash); near-duplicate = Hamming distance <= 4",
        "images": {"trainval": tv, "test": len(test_rows), "total": len(names)},
        "trainval": {
            "recorded": {k: recorded[k] for k in ("groups_with_more_than_one_image",
                                                  "images_in_multi_image_groups")},
            "split_code_rerun_today": rerun,
            "split_code_rerun_matches_record": all(rerun[k] == recorded[k] for k in rerun),
            "all_pairs": {"pairs": len(tv_pairs), **groups_summary(all_pairs_groups)},
            "all_pairs_groups_equal_split_code_groups": same_partition(all_pairs_groups, shortcut_groups),
            "pairs_missed_by_block_shortcut": len(missed),
            "largest_hash_block_bucket": largest,
            "buckets_over_400_skipped": sum(1 for m in buckets.values() if len(m) > 400),
        },
        "trainval_test": {
            "pairs": len(cross),
            "pairs_by_distance": {str(k): sum(1 for p in cross if p[2] == k) for k in range(MAX_DIST + 1)},
            "test_images_with_copy_in_trainval": len(dup_test),
            "test_images_by_smallest_distance": {
                str(k): sum(1 for d in nearest.values() if d == k) for k in range(MAX_DIST + 1)},
            "pair_list": [[names[i], names[j], d] for i, j, d in cross],
        },
    }

    # 3. test accuracy without those images, from the saved test logits
    labels = torch.tensor([int(r[1]) - 1 for r in test_rows])
    mask = torch.tensor([r[0] in dup_test for r in test_rows])
    acc = {"n_test": len(test_rows), "n_removed": int(mask.sum())}
    for m in MODELS:
        saved = torch.load(weights / f"{m}_test_logits.pt", map_location="cpu", weights_only=True)
        assert torch.equal(saved["breed_y"], labels), f"{m}: row order does not match test.txt"
        ok = saved["breed_logits"].argmax(1) == labels
        acc[m] = {"all": float(ok.float().mean()),
                  "without_duplicates": float(ok[~mask].float().mean()),
                  "correct_on_duplicates": int(ok[mask].sum())}
    result["test_accuracy_without_duplicates"] = acc

    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "trainval_test"}, indent=2))
    print(f"trainval/test: {len(cross)} pairs, {len(dup_test)} test images -> {OUT.relative_to(ROOT)}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "oxford_pet" / "oxford-iiit-pet",
                    help="folder with images/ and annotations/ (default: where data_pets.py downloads it)")
    ap.add_argument("--weights", type=Path, default=ROOT / "student" / "checkpoints",
                    help="folder with the three *_test_logits.pt files (the real files, not LFS pointers)")
    args = ap.parse_args()
    main(args.data, args.weights)
