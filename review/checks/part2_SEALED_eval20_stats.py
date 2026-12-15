"""SEALED. Do not run until you have done the blind rating (see review/blind-rating.md).
It prints results on the 20 final photos.

Recomputes from reports/eval20_results.json: every sign test, a Bonferroni
threshold for the number of tests actually run, the classifier-probability and
SSIM changes, the per-profile split, and how far the SSIM fix moved the numbers
(search-trace SSIM, computed at paint time with the frozen code, vs the
recomputed ssim_content). Also recomputes, on the 6 development pairs, which
candidate the frozen objective J = log p + 16*SSIM picks.

Usage: python3 review/checks/part2_SEALED_eval20_stats.py "<repo root>"
"""
import json, math, sys
from math import comb
from pathlib import Path
from statistics import mean

root = Path(sys.argv[1])
r = json.loads((root / "reports/eval20_results.json").read_text())
pairs = r["pairs"]

def sign_p(w, l):
    n = w + l; k = max(w, l)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n) if n else 1.0

better = {"clip_content_sim": 1, "colour_emd_style": -1, "ssim_content": 1, "edge_iou_content": 1,
          "clip_style_sim": 1, "gram_heldout_dist": -1}
tests = [k for k, v in r["summary"].items() if v.get("sign_test")]
print(f"sign tests in summary: {len(tests)} -> {tests}; Bonferroni threshold 0.05/{len(tests)} = {0.05/len(tests):.4f}")
for k, d in better.items():
    diffs = [(p["enhanced"][k] - p["baseline"][k]) * d for p in pairs]
    w = sum(x > 0 for x in diffs); l = sum(x < 0 for x in diffs)
    print(f"  {k:20s} better on {w}/20, worse on {l}, p = {sign_p(w, l):.4f}, "
          f"JSON p = {r['summary'][k]['sign_test']['p_value']:.4f}")
tp_b = mean(p["baseline"]["search_objective_target_prob"] for p in pairs)
tp_e = mean(p["enhanced"]["search_objective_target_prob"] for p in pairs)
up = sum(p["enhanced"]["search_objective_target_prob"] > p["baseline"]["search_objective_target_prob"] for p in pairs)
print(f"target prob mean: baseline {tp_b:.4f} -> enhanced {tp_e:.4f}; higher for enhanced on {up}/20")

prof = {}
for p in pairs:
    pr = p["enhanced"]["candidate"].split("x")[0]
    prof.setdefault(pr, []).append(p)
for pr, ps in prof.items():
    dc = mean(q["enhanced"]["colour_emd_style"] - q["baseline"]["colour_emd_style"] for q in ps)
    ds = mean(q["enhanced"]["ssim_content"] - q["baseline"]["ssim_content"] for q in ps)
    print(f"  profile {pr:8s} n={len(ps):2d}  mean d colour {dc:+.4f}  mean d SSIM {ds:+.4f}")
imp = sorted(p["content"] for p in pairs if p["enhanced"]["colour_emd_style"] < p["baseline"]["colour_emd_style"])
print("colour improved on:", imp, "chosen there:", [next(q["enhanced"]["candidate"] for q in pairs if q["content"] == c) for c in imp])

# SSIM fix size: trace SSIM of the chosen candidate (frozen code) vs recomputed ssim_content
old_e = [next(t["ssim_content"] for t in p["search_trace"] if t["candidate"] == p["enhanced"]["candidate"]) for p in pairs]
new_e = [p["enhanced"]["ssim_content"] for p in pairs]
print(f"enhanced SSIM: trace (frozen code) mean {mean(old_e):.4f}, recomputed mean {mean(new_e):.4f}, "
      f"shift {mean(n - o for n, o in zip(new_e, old_e)):+.4f}")
# trace objective consistency
bad = sum(abs(t["objective"] - (math.log(max(t["target_prob"], 1e-9)) + 16 * t["ssim_content"])) > 1e-6
          for p in pairs for t in p["search_trace"])
print(f"trace objectives that do not equal log p + 16*SSIM: {bad}/{sum(len(p['search_trace']) for p in pairs)}")

e = json.loads((root / "reports/enhance_tuning.json").read_text())
picks = [max(pp["candidates"], key=lambda c: math.log(max(c["full_target_prob"], 1e-9)) + 16 * c["ssim_content"])["candidate"]
         for pp in e["pairs"]]
print("dev pairs, frozen objective at mu=16 picks:", picks)
print("  of which coarse:", sum(p.startswith("coarse") for p in picks), "/ 6")
for pp, pk in zip(e["pairs"], picks):
    base = next(c for c in pp["candidates"] if c["candidate"] == "uniformx1")
    ch = next(c for c in pp["candidates"] if c["candidate"] == pk)
    print(f"  {pp['content']:13s} {pk:12s} d colour {ch['colour_emd_style']-base['colour_emd_style']:+.4f} "
          f"d CLIP content {ch['clip_content_sim']-base['clip_content_sim']:+.4f}")
