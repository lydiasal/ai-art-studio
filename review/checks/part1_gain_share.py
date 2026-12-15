"""Part 1 check: where the fine-tuning gain comes from, recomputed from the saved JSON.

- net extra correct test images per ImageNet group (the "essentially all" sentence)
- which of the top-5 per-class gains are ImageNet breeds
- how the split changes if the two debatable mappings move to "no ImageNet class"
- McNemar p-values recomputed from the saved discordant counts
- which model the per-class figure shows (flat vs hierarchical JSON)
Read-only, no torch. Usage: python3 review/checks/part1_gain_share.py <repo root>
"""
import json
import sys
from math import comb

root = sys.argv[1] if len(sys.argv) > 1 else "."
flat = json.load(open(f"{root}/reports/part1_analysis.json"))
hier = json.load(open(f"{root}/reports/part1_analysis_hierarchical.json"))


def net(rows):
    return round(sum(r["delta"] * r["n"] for r in rows))


pc = flat["per_class"]
yes = [r for r in pc if r["has_imagenet_class"]]
no = [r for r in pc if not r["has_imagenet_class"]]
n_yes, n_no = net(yes), net(no)
print("1. Net extra correct test images, flat fine-tuned minus frozen baseline")
print(f"   has ImageNet class: {n_yes:+d}   no ImageNet class: {n_no:+d}   total: {n_yes + n_no:+d}")
print(f"   share from the 12 no-ImageNet breeds = {n_no}/{n_yes + n_no} = {n_no / (n_yes + n_no):.0%}")
m = flat["mcnemar"]
print(f"   check total vs McNemar: only_finetuned - only_baseline = "
      f"{m['only_finetuned_correct']} - {m['only_baseline_correct']} = "
      f"{m['only_finetuned_correct'] - m['only_baseline_correct']}")
for g in ("has_imagenet_class", "no_imagenet_class"):
    mm = flat["imagenet_overlap"]["groups"][g]["mcnemar"]
    print(f"   {g}: only_finetuned {mm['only_finetuned_correct']}, only_baseline {mm['only_baseline_correct']}")

print("\n2. Top-5 per-class gains (flat) and their ImageNet status")
for r in flat["largest_gains"][:5]:
    print(f"   {r['breed']:28s} {r['delta'] * 100:+5.1f} pt  ImageNet class: {r['has_imagenet_class']}")

print("\n3. Sensitivity to the two debatable mappings (analysis_part1.py:43, :52)")
moved = {"American Pit Bull Terrier", "Egyptian Mau"}
yes2 = [r for r in pc if r["has_imagenet_class"] and r["breed"] not in moved]
no2 = [r for r in pc if (not r["has_imagenet_class"]) or r["breed"] in moved]
for label, rows in (("has class", yes2), ("no class", no2)):
    n = sum(r["n"] for r in rows)
    b = sum(r["baseline_acc"] * r["n"] for r in rows) / n
    f = sum(r["finetuned_acc"] * r["n"] for r in rows) / n
    print(f"   {label:9s}: {len(rows)} breeds, {n} images, baseline {b:.3f} -> fine-tuned {f:.3f} "
          f"(delta {100 * (f - b):+.1f} pt), net {net(rows):+d} images")


def exact_p(k, n):
    k = max(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n)


print("\n4. McNemar exact p recomputed from saved discordant counts")
for name, d in (("flat vs baseline", flat), ("hierarchical vs baseline", hier)):
    mm = d["mcnemar"]
    p = exact_p(mm["only_finetuned_correct"], mm["discordant_pairs"])
    print(f"   {name}: saved {mm['p_value_exact']:.4g}, recomputed {p:.4g}")
for g, row in flat["imagenet_overlap"]["groups"].items():
    mm = row["mcnemar"]
    print(f"   {g}: saved {mm['p_value_exact']:.4g}, recomputed "
          f"{exact_p(mm['only_finetuned_correct'], mm['discordant_pairs']):.4g}")

print("\n5. Which model is in reports/figures/part1_per_class_delta.png?")
print("   src/build_figures.py:130 loads analyzer_final_test_logits.pt (hierarchical).")
print("   Report table (flat, part1_analysis.json) vs hierarchical JSON, same breeds:")
hpc = {r["breed"]: r for r in hier["per_class"]}
for r in flat["largest_gains"][:5] + flat["largest_losses"][:3]:
    print(f"   {r['breed']:28s} table {r['delta'] * 100:+5.1f} pt   hierarchical {hpc[r['breed']]['delta'] * 100:+5.1f} pt")
print("   Read off the PNG: Birman bar ends at about +0.13, Beagle at about -0.05, "
      "Staffordshire at about +0.033 (matches the hierarchical column).")
