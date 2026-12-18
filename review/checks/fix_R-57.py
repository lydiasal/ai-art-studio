"""Check for R-57: §3.4's statistics (gain difference, the AP interval, "-0.0000", the P@5 ceiling).

Reads reports/part3_analysis.json for the new cross_split.gain_difference and re-checks it with a
stdlib bootstrap (python `random`, so it agrees only to about 0.01). Renders Part 3 of the report
in memory (nothing is written) and reads §3.4. That the existing values of part3_analysis.json
did not change is checked by `review/checks/frozen_hashes.py verify` (group c).

    python3 review/checks/fix_R-57.py
"""
import json
import random
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import build_report as br  # noqa: E402

ok = True


def check(cond, what):
    global ok
    print(("PASS  " if cond else "FAIL  ") + what)
    ok &= bool(cond)


fb = json.loads((ROOT / "reports/feature_b_results.json").read_text())
p3 = json.loads((ROOT / "reports/part3_analysis.json").read_text())
Q = json.loads((ROOT / "eval/feature_b_queries.json").read_text())["queries"]

# 1. the gain difference exists and agrees with an independent bootstrap
gains = {}
for s in ("test", "final"):
    pq = fb["heldout"][s]["per_query"]
    imp = {r["id"]: r["ndcg_at_5"] for r in pq["improved"]}
    gains[s] = [imp[r["id"]] - r["ndcg_at_5"] for r in pq["baseline"]]
gd = p3.get("cross_split", {}).get("gain_difference")
check(gd is not None, "part3_analysis.json has cross_split.gain_difference")
gd = gd or {"mean": 9, "lo": 9, "hi": 9, "excludes_zero": True}
want = mean(gains["final"]) - mean(gains["test"])
check(abs(gd["mean"] - want) < 1e-12, f"gain difference mean = final - test = {want:+.4f}")
rng = random.Random(1337)
boot = sorted(mean(rng.choices(gains["final"], k=20)) - mean(rng.choices(gains["test"], k=20))
              for _ in range(20000))
lo, hi = boot[500], boot[19499]
check(abs(gd["lo"] - lo) < 0.01 and abs(gd["hi"] - hi) < 0.01,
      f"CI [{gd['lo']:+.3f}, {gd['hi']:+.3f}] ~ stdlib bootstrap [{lo:+.3f}, {hi:+.3f}]")

# 2. the report text
doc = br.Doc()
br.part3(doc)
text = "\n".join(doc.parts)
# 18 Dec: §3.4 now ends at the next heading, §3.5 Successes (the tag-blend confound section that
# followed it was cut: not required by the brief)
sec = text[text.index("3.4 Held-out results"):text.index("3.5 Successes")]
check("-0.0000" not in sec, "no '-0.0000' in §3.4")
check("overlap each other" not in sec, "the 'intervals overlap' argument is gone")
nd_incl = all(not p3["splits"][s]["metrics"]["ndcg_at_5"]["bootstrap"]["excludes_zero"] for s in ("test", "final"))
check(nd_incl and "Both nDCG@5 intervals include zero" in sec, "'include zero' stated and true")
check(f"gains ({gd['mean']:+.3f}, 95% CI [{gd['lo']:+.3f}, {gd['hi']:+.3f}]) is itself "
      f"{'resolved' if gd['excludes_zero'] else 'not resolved'}" in sec, "gain difference sentence, numbers from part3_analysis.json")
excl = [(m, s) for s in ("test", "final") for m, v in p3["splits"][s]["metrics"].items()
        if v["bootstrap"]["excludes_zero"]]
n = sum(len(p3["splits"][s]["metrics"]) for s in ("test", "final"))
check(excl == [("ap", "final")] and f"Of the {n} intervals in the two tables, only AP on the `final` split excludes zero" in sec,
      f"{n} intervals, only AP on final excludes zero, and the text says so")
check("For discussion only; nothing was selected from this table" in sec
      and sec.index("For discussion only") < sec.index("| component |"), "lead-in before the component table")
for s in ("test", "final"):
    qs = [q for q in Q if q["split"] == s]
    ceil = mean(min(sum(g > 0 for g in q["rel"].values()), 5) / 5 for q in qs)
    check(f"{ceil:.3f} on `{s}`" in sec, f"P@5 ceiling {ceil:.3f} on {s}, computed from the queries file")
mx = max(sum(g > 0 for g in q["rel"].values()) for q in Q if q["split"] in ("test", "final"))
check(f"no held-out query has more than {mx} relevant paintings" in sec, f"max relevant per held-out query = {mx}")

print("\nR-57:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
