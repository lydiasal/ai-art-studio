"""Check for the report cuts of 19 December 2026 (report-cuts-plan.md).

Recomputes every number in the new short texts from the saved results, independently of
src/build_report.py, and checks that REPORT.md states it. Also checks that the cut passages are gone.

    <course python> -m src.build_report && python3 review/checks/report_cuts.py
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
J = lambda n: json.loads((ROOT / "reports" / f"{n}.json").read_text())  # noqa: E731
md = " ".join((ROOT / "reports" / "REPORT.md").read_text().split())
ok = True


def has(text, what):
    global ok
    good = text in md
    print(("PASS  " if good else "FAIL  ") + what + ("" if good else f"\n      wanted: {text}"))
    ok &= good


def gone(text):
    global ok
    good = text not in md
    print(("PASS  " if good else "FAIL  ") + f"gone: {text}")
    ok &= good


def p1(x):
    return f"{x * 100:.1f}%"


b, f, h = (J(f"analyzer_{n}_result") for n in ("baseline", "finetune", "final"))
gap = round((f["best"]["val_breed_acc"] - h["best"]["val_breed_acc"]) * 738)
has(f"preferred the flat model by {gap} of 738 photos", "1.2 validation gap")
has(f"It is {(f['test']['breed_acc'] - h['test']['breed_acc']) * 100:.2f} points less accurate", "1.2 test gap")
a = J("part1_analysis")
mc = a["mcnemar"]
p = min(1, 2 * sum(math.comb(238, k) for k in range(151, 239)) / 2**238)
has(f"only at the {mc['only_finetuned_correct'] + mc['only_baseline_correct']} photos", "1.3 discordant photos")
has(f"right on **{mc['only_finetuned_correct']}** and the baseline on **{mc['only_baseline_correct']}** "
    f"(McNemar's test, p = {p:.5f})", "1.3 McNemar, p recomputed")
g = a["imagenet_overlap"]["groups"]["has_imagenet_class"]
has(f"(p = {g['mcnemar']['p_value_exact']:.3f}). Since {g['n_images'] / a['test_set_size'] * 100:.0f}% of the test",
    "1.3 ImageNet split")
up = max(a["per_class"], key=lambda r: r["delta"])
dn = min(a["per_class"], key=lambda r: r["delta"])
has(f"largest gain is {up['breed']} (+{up['delta'] * 100:.0f} points) and the largest loss is {dn['breed']} "
    f"(−{-dn['delta'] * 100:.0f} points)", "1.3 largest gain and loss")
assert (b["config"]["aug"], f["config"]["aug"], f["config"]["label_smoothing"]) == ("standard", "light", 0)
has("with lighter augmentation and no label smoothing", "1.3 limitation")
hi = J("part1_analysis_hierarchical")["hierarchy"]
has(f"reaches {p1(h['test']['breed_acc'])} breed accuracy on the test set, against {p1(b['test']['breed_acc'])} "
    f"for the baseline and {p1(f['test']['breed_acc'])} for the flat model", "1.5 accuracies")
has(f"right on {p1(hi['species_acc_explicit_head'])} of photos, but the species implied by the predicted breed is "
    f"already right on {p1(hi['species_acc_implied_by_breed'])}", "1.5 species head")
o = J("ood_calibration")
has(f"keeps only {p1(o['heldout']['places_subset_b']['tpr'])} of pet photos", "1.5 92.4% stays")
has(f"All {sum(x['rejected'] for x in o['personal_photos'])} are rejected as not-a-pet", "1.5 own photos")
for x in (o["personal_photos"][i] for i in (5, 9, 19)):
    has(f"| {x['score']:.3f} | {o['selected']['threshold']:.3f} | rejected |", f"1.5 {x['file']}")
has("compared by mean squared error with the painting's. Our version averages over the entries", "2.1 style loss")
has("6 fixed pairs** of Places365 scenes and paintings, covering 6 of the 20 paintings", "2.2 development set")
has("4×4 grid, and 3 of its 16 tiles", "2.3 splits")
pr = json.loads((ROOT / "student/checkpoints/style_policy.json").read_text())["enhancement"]
tot = {k: sum(v.values()) for k, v in pr["layer_profiles"].items()}
has(f"add up to {tot['fine']:g} and not {tot['uniform']:g}, so they also make the style "
    f"{(tot['fine'] / tot['uniform'] - 1) * 100:.0f}% stronger", "2.3 profiles")
assert tot["fine"] == tot["coarse"]
half = J("screening_validation")["schemes"]["short_run_100steps_at_384px"]["mean_top1_agreement"]
tu = J("enhance_tuning")
one = [len({c.split("x")[1] for c in v["picks"]}) == 1 for v in tu["lambda_selection"].values()]
assert abs(half - .5) < .05 and sum(one) > len(one) / 2
has("only about half the time", f"2.4 screening ({half:.2f})")
has("At most of the settings we tried", f"2.4 one strength for every pair at {sum(one)} of {len(one)}")
picks = [max(q["candidates"], key=lambda c: math.log(max(c["full_target_prob"], 1e-9)) + pr["mu_ssim"] * c["ssim_content"])
         ["candidate"].split("x")[1] for q in tu["pairs"]]
has(f"chose {len(set(picks))} different style strengths across the {len(picks)} development pairs", "2.4 μ")
fb, an = J("feature_b_results"), J("part3_analysis")
cv, gp = fb["dev_cv"], fb["grids"]["diagonal_head_in_sample_vs_cv"]
assert max(cv[k]["ndcg_at_5"] for k in ("fusion_ranker", "diagonal_head_512")) < cv["baseline"]["ndcg_at_5"]
has("Under cross-validation, neither beat plain CLIP", "3.2 rankers")
has(f"scores {gp['in_sample_dev_ndcg_at_5']:.3f} on the 20 queries it was trained on, but only "
    f"{gp['cross_validated_dev_ndcg_at_5']:.3f} with 5-fold", "3.3 in-sample against CV")
has(f"best of {len(fb['grids']['tag_weight'])} values", "3.3 tag weights tried")
has(f"({cv['ensemble_tag_blend']['ndcg_at_5']:.3f} against {cv['prompt_ensemble']['ndcg_at_5']:.3f})", "3.3 tag lead")
tb, ti = fb["heldout"]["test"]["baseline"], fb["heldout"]["test"]["improved"]
ci = an["splits"]["test"]["metrics"]["ndcg_at_5"]["bootstrap"]
assert tb["p_at_1"] == ti["p_at_1"]
has(f"from {tb['ndcg_at_5']:.3f} to {ti['ndcg_at_5']:.3f} (95% interval −{-ci['lo']:.3f} to +{ci['hi']:.3f}), P@5 from "
    f"{tb['p_at_5']:.3f} to {ti['p_at_5']:.3f}, and P@1 did not change", "3.4 test split")
d = {s: fb["heldout"][s]["improved"]["ndcg_at_5"] - fb["heldout"][s]["baseline"]["ndcg_at_5"] for s in ("test", "final")}
has(f"rose by {d['final']:.3f} on `final` and fell by {-d['test']:.3f} on `test`", "3.4 gains")
ex = [(s, m) for s in ("test", "final") for m, v in an["splits"][s]["metrics"].items()
      if v["bootstrap"]["lo"] > 0 or v["bootstrap"]["hi"] < 0]
assert ex == [("final", "ap")]
assert all(v["bootstrap_difference"]["lo"] <= 0 for v in an["components_on_final_split"].values())
has("Only AP on `final` excludes zero, and with 10 intervals", "3.4 intervals")
for s in ("4/C²", "reference picks", "always_accept", "part1_ood.png", "part2_enhancement_failures.png",
          "Adam's own weight decay", "Do the two splits disagree", "leak between train", "invariant to adding"):
    gone(s)
print("report cuts:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
