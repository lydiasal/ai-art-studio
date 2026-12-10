"""Build the Part-2 DEVELOPMENT content set from Places365 validation photographs.

The assignment requires the 20 final content images to be untouched by any
tuning, so all visual tuning of the style-transfer baseline happens on this
separate set. Places365 is used because it is a large collection of ordinary
*photographs* (not artworks) covering the same subject families as the final
evaluation photos: landscapes, water, streets, architecture and interiors.

Each chosen file is copied into data/dev_content/ and its Places365 category and
index are recorded, so the set is exactly reproducible.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from torchvision.datasets import Places365

ROOT = Path(__file__).resolve().parent.parent
PLACES = ROOT / "data" / "places365"
OUT = ROOT / "data" / "dev_content"
RESERVED = ROOT / "data" / "dev_content_reserved.json"

# Subject families that mirror the final evaluation photos, with the Places365
# category substrings used to find them.
WANTED: list[tuple[str, tuple[str, ...]]] = [
    ("vineyard", ("vineyard",)),
    ("field", ("field/cultivated", "field/wild")),
    ("river", ("river",)),
    ("waterfall", ("waterfall",)),
    ("beach", ("beach",)),
    ("ocean", ("ocean",)),
    ("mountain", ("mountain_snowy", "mountain_path", "mountain")),
    ("forest", ("forest_path", "forest/broadleaf")),
    ("alley", ("alley",)),
    ("street", ("street",)),
    ("church", ("church/outdoor",)),
    ("plaza", ("plaza",)),
    ("skyscraper", ("skyscraper",)),
    ("florist", ("florist_shop/indoor",)),
]


def main(seed: int = 1337) -> None:
    ds = Places365(root=str(PLACES), split="val", small=True, download=False)
    classes = list(ds.classes)
    rng = np.random.default_rng(seed)

    by_class: dict[int, list[int]] = {}
    for i, (_path, target) in enumerate(ds.imgs):
        by_class.setdefault(int(target), []).append(i)

    OUT.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    reserved: list[int] = []

    for name, needles in WANTED:
        match = None
        for needle in needles:
            for ci, cname in enumerate(classes):
                if needle in cname:
                    match = (ci, cname)
                    break
            if match:
                break
        if match is None:
            print(f"!! no Places365 category found for {name} ({needles})")
            continue
        ci, cname = match
        pool = by_class.get(ci, [])
        if not pool:
            print(f"!! category {cname} has no validation images")
            continue
        pick = int(rng.choice(pool))
        src = Path(ds.imgs[pick][0])
        dest = OUT / f"dev_{name}{src.suffix.lower()}"
        shutil.copy2(src, dest)
        reserved.append(pick)
        records.append({"file": dest.name, "places365_category": cname,
                        "places365_index": pick, "source_file": src.name,
                        "bytes": dest.stat().st_size})
        print(f"ok {dest.name:22s} {cname}")

    (OUT / "PROVENANCE.json").write_text(json.dumps({
        "source": "Places365-Standard validation split (small, 256px), "
                  "http://places2.csail.mit.edu/ — Zhou et al., 'Places: A 10 million Image "
                  "Database for Scene Recognition', IEEE TPAMI 2017",
        "purpose": "Part 2 development content set. Disjoint from the 20 personal "
                   "evaluation photos, which are never used for tuning.",
        "selection": f"one image per listed category, numpy default_rng(seed={seed})",
        "files": records,
    }, indent=2))
    RESERVED.write_text(json.dumps({"places365_val_indices": sorted(reserved)}))
    print(f"\n{len(records)} development content photos in {OUT}")


if __name__ == "__main__":
    main()
