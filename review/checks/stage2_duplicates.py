"""Stage 2 check: near-duplicate images across ALL of Oxford-IIIT Pet (trainval and test).

Written fresh for the review (it does not reuse src/data_pets.py's grouping code).
It uses the same fingerprint definition as the report (an 8x8 difference hash,
"near-duplicate" = Hamming distance <= 4), compares EVERY pair of images, and reports:

  1. pairs that straddle trainval and the official test split (the draft never checked these)
  2. trainval pairs that the draft's bucket shortcut never compares (4 blocks of 16 bits,
     buckets over 400 skipped), so they may have been split across train and validation

Read-only. Usage:
    python review/checks/stage2_duplicates.py <oxford-iiit-pet folder> <output json>
The folder must hold images/ and annotations/{trainval,test}.txt (the official download).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

MAX_DIST = 4


def dhash_bits(path: Path) -> np.uint64:
    img = Image.open(path).convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    a = np.asarray(img, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return np.uint64(value)


def read_split(root: Path, name: str) -> list[str]:
    return [line.split()[0] for line in (root / "annotations" / f"{name}.txt").read_text().splitlines()
            if line.strip() and not line.startswith("#")]


def popcount64(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint64)
    out = np.zeros(x.shape, dtype=np.uint8)
    for shift in range(0, 64, 8):
        out += POP8[((x >> np.uint64(shift)) & np.uint64(0xFF)).astype(np.uint8)]
    return out


POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def main(root: Path, out: Path) -> None:
    trainval, test = read_split(root, "trainval"), read_split(root, "test")
    names = trainval + test
    split = np.array([0] * len(trainval) + [1] * len(test))
    hashes = np.array([dhash_bits(root / "images" / f"{n}.jpg") for n in names], dtype=np.uint64)

    pairs = []  # (i, j, distance)
    for i in range(len(names) - 1):
        d = popcount64(hashes[i] ^ hashes[i + 1:])
        for k in np.nonzero(d <= MAX_DIST)[0]:
            pairs.append((i, i + 1 + int(k), int(d[k])))

    # the draft's shortcut: a trainval pair is compared only if it shares one of 4 16-bit blocks,
    # in a bucket of at most 400 members
    tv = len(trainval)
    blocks = defaultdict(list)
    for i in range(tv):
        h = int(hashes[i])
        for start in (48, 32, 16, 0):
            blocks[(start, (h >> start) & 0xFFFF)].append(i)
    compared = set()
    for members in blocks.values():
        if 2 <= len(members) <= 400:
            for a in range(len(members)):
                for b in range(a + 1, len(members)):
                    compared.add((members[a], members[b]))

    cross = [(names[i], names[j], d) for i, j, d in pairs if split[i] != split[j]]
    tv_pairs = [(i, j, d) for i, j, d in pairs if split[i] == 0 and split[j] == 0]
    missed = [(names[i], names[j], d) for i, j, d in tv_pairs if (i, j) not in compared]
    result = {
        "images": {"trainval": len(trainval), "test": len(test)},
        "threshold": MAX_DIST,
        "pairs_total": len(pairs),
        "trainval_test_pairs": {"count": len(cross),
                                 "by_distance": {k: sum(1 for p in cross if p[2] == k) for k in range(MAX_DIST + 1)},
                                 "pairs": cross},
        "trainval_pairs": len(tv_pairs),
        "trainval_pairs_missed_by_draft_shortcut": {"count": len(missed), "pairs": missed},
        "note": "Whether a missed trainval pair actually straddles train/validation needs data/pets_splits.json.",
    }
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: (v["count"] if isinstance(v, dict) and "count" in v else v)
                      for k, v in result.items() if k != "note"}, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
