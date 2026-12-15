"""Stage 2 check: how much do the trainval/test duplicates move the reported test accuracy?

Uses the saved test logits (no model is run) and the pairs found by stage2_duplicates.py.
Read-only. Usage:
    python review/checks/stage2_duplicate_impact.py <oxford-iiit-pet folder> <weights folder> <duplicates json>
"""
import json, sys
from pathlib import Path
import torch

root, wdir, dup = Path(sys.argv[1]), Path(sys.argv[2]), json.load(open(sys.argv[3]))
lines = [l.split() for l in (root / "annotations" / "test.txt").read_text().splitlines() if l.strip()]
names = [l[0] for l in lines]
labels = torch.tensor([int(l[1]) - 1 for l in lines])
test_set = set(names)
dup_test = {n for a, b, _ in dup["trainval_test_pairs"]["pairs"] for n in (a, b) if n in test_set}
mask = torch.tensor([n in dup_test for n in names])
print(f"test images with a near-identical copy in trainval: {len(dup_test)} of {len(names)}")
for m in ("analyzer_baseline", "analyzer_finetune", "analyzer_final"):
    b = torch.load(wdir / f"{m}_test_logits.pt", map_location="cpu", weights_only=True)
    assert torch.equal(b["breed_y"], labels), "row order does not match test.txt"
    ok = b["breed_logits"].argmax(1) == labels
    print(f"{m:18s} all: {ok.float().mean():.4f}  without duplicates: {ok[~mask].float().mean():.4f}  "
          f"on the {int(mask.sum())} duplicates: {int(ok[mask].sum())}/{int(mask.sum())} correct")
