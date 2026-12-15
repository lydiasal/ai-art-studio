"""Part 2 review check (read-only, no torch): what can be recovered about the style
classifier's data and its signal from saved files alone.

  1. crop counts implied by the code constants and by the accuracy fractions in
     reports/style_classifier.json (accuracy = correct / n, so n is recoverable);
  2. on the 6 DEVELOPMENT pairs (reports/enhance_tuning.json, full 300-step runs):
     does p(target painting) rise with the style-weight multiplier? This is the
     only saved test of the classifier on stylised images. Says nothing about the
     20 final photos.

Usage: python3 review/checks/part2_classifier_numbers.py "<repo root>"
"""
import json, sys
from fractions import Fraction
from pathlib import Path
from statistics import mean

root = Path(sys.argv[1])
c = json.loads((root / "reports/style_classifier.json").read_text())

def denom(x, lo=200, hi=5000):
    for n in range(lo, hi):
        k = round(x * n)
        if abs(k / n - x) < 1e-12:
            return k, n
print("== 1. crop counts ==")
print("code: 20 paintings x 160 crops = 3200 painting crops; PHOTO_CROPS 1600 // 1200 photos = 1 crop each -> 1200 photo crops")
h = c["history"]
print("val acc", h[-1]["val/acc"], "->", denom(h[-1]["val/acc"]), "(correct, n_val)")
print("train acc epoch 1", h[0]["train/acc"], "->", denom(h[0]["train/acc"], 2000, 5000), "(correct, n_train)")
ns = [denom(r["val/photo_recall"], 100, 400)[1] for r in h if r["val/photo_recall"] < 1]
from math import lcm
print("val photo recall over epochs", [round(r["val/photo_recall"], 4) for r in h], "-> n_val_photo consistent with", lcm(*ns))
print("best:", c["best"], " minutes:", round(c["minutes"], 2))
print("JSON 'negatives' text:", c["negatives"])

print("\n== 2. development pairs: p(target) by multiplier (full runs) ==")
e = json.loads((root / "reports/enhance_tuning.json").read_text())
mono = 0; total = 0
for p in e["pairs"]:
    by = {}
    for r in p["candidates"]:
        prof, mult = r["candidate"].split("x")
        by.setdefault(prof, {})[float(mult)] = r["full_target_prob"]
    line = []
    for prof, d in by.items():
        seq = [d[m] for m in sorted(d)]
        ok = all(a < b for a, b in zip(seq, seq[1:]))
        mono += ok; total += 1
        line.append(f"{prof}: " + "/".join(f"{v:.3f}" for v in seq) + (" up" if ok else " NOT monotone"))
    print(f"  {p['content']:13s} " + " | ".join(line))
print(f"profiles where p(target) rises x0.25 -> x1 -> x4: {mono}/{total}")
allp = [r["full_target_prob"] for p in e["pairs"] for r in p["candidates"]]
print(f"p(target) over all 54 dev candidates: min {min(allp):.3f}, mean {mean(allp):.3f}, max {max(allp):.3f}")
