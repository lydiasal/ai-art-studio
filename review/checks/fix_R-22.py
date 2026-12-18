"""Check for R-22: §3.6's successes and failures name real held-out queries with their saved scores.

Renders Part 3 of the report in memory (nothing is written) and reads §3.6 up to "Limitations".
Every expected number is recomputed here from reports/feature_b_results.json and
reports/part3_analysis.json, by query id.

    python3 review/checks/fix_R-22.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import build_report as br  # noqa: E402

ok = True


def check(cond, what):
    global ok
    print(("PASS  " if cond else "FAIL  ") + what)
    ok &= bool(cond)


doc = br.Doc()
br.part3(doc)
text = "\n".join(doc.parts)
# 18 Dec: renumbered from §3.6 to §3.5 after the tag-blend confound section was cut (not required by the brief)
sec = text[text.index("3.5 Successes"):text.index("**Limitations.**")]

fb = json.loads((ROOT / "reports/feature_b_results.json").read_text())
p3 = json.loads((ROOT / "reports/part3_analysis.json").read_text())
rows, diffs = {}, {}
for split in ("test", "final"):
    pq = fb["heldout"][split]["per_query"]
    imp = {r["id"]: r["ndcg_at_5"] for r in pq["improved"]}
    rows.update({r["id"]: (r["text"], r["ndcg_at_5"], imp[r["id"]]) for r in pq["baseline"]})
    diffs[split] = [imp[r["id"]] - r["ndcg_at_5"] for r in pq["baseline"]]

# removed: dev queries with no saved result, the q41 "failure" that is a success, the false claim
for word in ("nightclub", "melancholy", "impasto", "consistently", "describe a mood"):
    check(word not in sec, f"§3.6 no longer says '{word}'")

# every named example carries its own saved scores
top2 = sorted(rows, key=lambda q: rows[q][2] - rows[q][1], reverse=True)[:2]
t = [f"\"{rows[q][0]}\" ({rows[q][1]:.3f} → {rows[q][2]:.3f})" for q in top2]
check(f"largest gains are on {t[0]} and {t[1]}" in sec,
      f"the two largest held-out gains are named: {', '.join(top2)} (computed from the saved rows)")
check("helps most" not in sec, "old 'helps most … q58, q57' sentence gone")
for qid in ("q45", "q36"):
    t, raw, new = rows[qid]
    check(f"\"{t}\" ({raw:.3f} → {new:.3f})" in sec, f"{qid} '{t}' {raw:.3f} → {new:.3f}")
t, raw, new = rows["q52"]
check(f"\"{t}\" ({raw:.3f} with raw CLIP, {new:.3f} improved)" in sec, f"q52 '{t}' {raw:.3f} → {new:.3f}")
for qid in ("q04", "q42"):
    check(f"\"{rows[qid][0]}\"" in sec and rows[qid][1] >= 1 - 1e-12, f"{qid} named, raw nDCG@5 = 1")
n_perfect = sum(r[1] >= 1 - 1e-12 for r in rows.values())
check(f"{n_perfect} of the {len(rows)} held-out queries get a perfect" in sec, f"{n_perfect} of {len(rows)} perfect under raw CLIP")

# better / worse counts
for split in ("final", "test"):
    b = sum(x > 1e-12 for x in diffs[split])
    w = sum(x < -1e-12 for x in diffs[split])
    want = (f"on `final` the improved configuration is better than raw CLIP on {b} queries and worse on {w}"
            if split == "final" else f"on `test` better on {b} and worse on {w}")
    check(want in sec, f"{split}: better {b}, worse {w}")
cand = fb["heldout"]["final_per_query_by_candidate"]
base = {r["id"]: r["ndcg_at_5"] for r in cand["baseline"]}
d = [r["ndcg_at_5"] - base[r["id"]] for r in cand["prompt_ensemble"]]
b, w = sum(x > 1e-12 for x in d), sum(x < -1e-12 for x in d)
check(f"ensembling alone is better on {b} `final` queries and worse on {w}" in sec, f"ensembling: better {b}, worse {w}")
ci = p3["components_on_final_split"]["prompt_ensemble"]["bootstrap_difference"]
check(f"[{ci['lo']:.3f}, {ci['hi']:.3f}] includes zero" in sec and not ci["excludes_zero"],
      f"ensembling interval [{ci['lo']:.3f}, {ci['hi']:.3f}] from part3_analysis.json")
check("-0.019" not in sec, "lower bound is not the old -0.019")
check("a likely reason is that CLIP learned from web captions, which more often name what is shown "
      "than how it is painted" in sec.replace("A likely", "a likely"), "softened caption sentence")

print("\nR-22:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
