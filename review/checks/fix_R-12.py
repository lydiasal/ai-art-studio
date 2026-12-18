"""Check for R-12: §3.5 no longer concludes that the tag blend's gain is lexical overlap.

1. reports/part3_analysis.json has the per-component partition on `final`
   (`components_by_query_group_on_final`); its numbers are recomputed here, with the standard
   library only, from the saved per-query rows in reports/feature_b_results.json (tag-word groups
   as saved in `tag_overlap.final`; difficulty split at raw CLIP's median).
2. The report, built in a temporary copy of the repo (no .git, review/, *.pt or data/), shows
   both splits' partition and the corrected §3.5 paragraph with those numbers.

    python3 -I review/checks/fix_R-12.py
"""
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ok = True


def check(cond, what):
    global ok
    print(("PASS  " if cond else "FAIL  ") + what)
    ok &= bool(cond)


def build_report() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "repo"
        shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns(".git", "review", "*.pt", "data", ".claude"))
        subprocess.run([sys.executable, "-m", "src.build_report"], cwd=dst, check=True,
                       stdout=subprocess.DEVNULL)
        return (dst / "reports" / "REPORT.md").read_text()


fb = json.loads((ROOT / "reports" / "feature_b_results.json").read_text())
p3 = json.loads((ROOT / "reports" / "part3_analysis.json").read_text())
nd = {c: {r["id"]: r["ndcg_at_5"] for r in rows}
      for c, rows in fb["heldout"]["final_per_query_by_candidate"].items()}


def steps(ids):
    m = lambda c: statistics.fmean(nd[c][i] for i in ids)  # noqa: E731
    return m("baseline"), m("prompt_ensemble") - m("baseline"), m("ensemble_tag_blend") - m("prompt_ensemble")


comp = p3.get("components_by_query_group_on_final")
check(comp is not None, "part3_analysis.json has components_by_query_group_on_final")
if comp is None:
    print("R-12: FAIL")
    sys.exit(1)
med = statistics.median(nd["baseline"].values())
groups = {**{k: v["query_ids"] for k, v in p3["tag_overlap"]["final"].items()},
          "raw_clip_below_median": [i for i in nd["baseline"] if nd["baseline"][i] < med],
          "raw_clip_at_or_above_median": [i for i in nd["baseline"] if nd["baseline"][i] >= med]}
saved = {**comp["tag_word"], **comp["difficulty"]}
for key, ids in groups.items():
    want = steps(ids)
    got = (saved[key]["raw_clip_ndcg_at_5"], saved[key]["ensembling_minus_raw_clip"],
           saved[key]["tag_blend_minus_ensembling"])
    check(saved[key]["n_queries"] == len(ids) and all(abs(a - b) < 1e-9 for a, b in zip(want, got)),
          f"{key}: n={len(ids)} raw {want[0]:.4f}, ensembling {want[1]:+.4f}, tag-blend step {want[2]:+.4f}")
check(abs(comp["raw_clip_median"] - med) < 1e-12, "median cut, not a typed threshold")

md = build_report()
sec = md.split("### 3.5")[1].split("### 3.6")[0] if "### 3.5" in md else ""
check("largely lexical overlap" not in sec and "can be defended" not in sec, "old conclusion is gone")
for sp in ("final", "test"):
    for k, v in p3["tag_overlap"][sp].items():
        check(f"| `{sp}` | {k.replace('_', ' ')} | {v['n_queries']} |" in sec, f"table row: {sp} / {k}")
ts, tn = comp["tag_word"]["shares_a_tag_word"], comp["tag_word"]["no_shared_tag_word"]
dh, de = comp["difficulty"]["raw_clip_below_median"], comp["difficulty"]["raw_clip_at_or_above_median"]
check(f"shows the same pattern on the same queries ({ts['ensembling_minus_raw_clip']:+.4f} against "
      f"{tn['ensembling_minus_raw_clip']:+.4f})" in sec, "ensembling shows the same pattern")
check(f"ensembling is {ts['tag_blend_minus_ensembling']:+.4f} on tag-word queries and "
      f"{tn['tag_blend_minus_ensembling']:+.4f} on the others, which fits the lexical-overlap concern" in sec,
      "the tag blend's own step, said to fit the overlap concern")
check(f"ensembling gains {dh['ensembling_minus_raw_clip']:+.4f} against {de['ensembling_minus_raw_clip']:+.4f}, "
      f"and the tag blend's own step {dh['tag_blend_minus_ensembling']:+.4f} against "
      f"{de['tag_blend_minus_ensembling']:+.4f}" in sec, "median difficulty split")
t = p3["tag_overlap"]["test"]
check("; ".join(f"{v['bootstrap_difference']['mean']:+.4f}, n = {v['n_queries']}" for v in t.values()) in sec,
      "test split reported")
check("the data cannot tell a lexical-overlap effect from a difficulty effect" in sec, "conclusion: cannot tell apart")
cis = [p3["components_on_final_split"][c]["bootstrap_difference"] for c in ("prompt_ensemble", "ensemble_tag_blend")]
check(not any(c["excludes_zero"] for c in cis)
      and "for neither component does the 95% interval of its overall gain exclude zero (§3.4)" in sec
      and "is resolved" not in sec, "overall gains: neither 95% interval excludes zero (from the JSON)")
check("The saved files do not record whether the gallery tags were in view when the queries were written" in sec,
      "the 'tags were visible' premise is stated neutrally (R-05, 18 December)")
print("R-12:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
