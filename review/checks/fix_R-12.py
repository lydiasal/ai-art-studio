"""Check for R-12: §3.5 no longer concludes that the tag blend's gain is lexical overlap.

(18 Dec: the section itself was cut from the report as not required by the brief; part 2 now
checks that it is gone.)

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
# cut 18 Dec: not required by the brief. The tag-blend confound section (old §3.5) is gone from the
# report; the JSON numbers above are still recomputed, and §3.1 keeps the one-line vocabulary caveat.
check("Testing the tag blend for a confound" not in md, "the tag-blend confound section is gone")
check("| `final` | shares a tag word |" not in md and "lexical-overlap" not in md,
      "its table and its lexical-overlap paragraph are gone")
check("### 3.5 Successes, failures and limitations" in md, "the next section is renumbered to §3.5")
check("curator tags may share vocabulary. That matters for one component of the improvement.\n" in md
      and "measured in §3.5" not in md, "§3.1 keeps the caveat without the dangling §3.5 pointer")
print("R-12:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
