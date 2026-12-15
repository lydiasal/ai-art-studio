"""Check 1: recompute held-out per-query nDCG@5 / P@1 / P@5 from the saved top-5 lists and the
grades in eval/feature_b_queries.json; compare with the stored rows and aggregates; check the
cross-block identities the report relies on; compute the P@5 ceiling; look for 0.729 in JSON."""
from part3_common import FB, Q, ROOT, ndcg5, mean, rows

bad = 0; n = 0
for split in ("test", "final"):
    for which in ("baseline", "improved"):
        rs = rows(split, which)
        for qid, r in rs.items():
            rel = Q[qid]["rel"]; n += 1
            p1 = 1.0 if rel.get(r["top5"][0], 0) > 0 else 0.0
            p5 = sum(1 for f in r["top5"] if rel.get(f, 0) > 0) / 5
            if abs(ndcg5(r["top5"], rel) - r["ndcg_at_5"]) > 1e-9 or p1 != r["p_at_1"] or abs(p5 - r["p_at_5"]) > 1e-9:
                bad += 1
        for k in ("p_at_1", "p_at_5", "ndcg_at_5", "mrr", "ap"):
            if abs(mean(x[k] for x in rs.values()) - FB["heldout"][split][which][k]) > 1e-9:
                print("AGGREGATE MISMATCH", split, which, k); bad += 1
for cand in FB["heldout"]["final_per_query_by_candidate"]:
    for qid, r in rows("final", cand).items():
        n += 1
        if abs(ndcg5(r["top5"], Q[qid]["rel"]) - r["ndcg_at_5"]) > 1e-9:
            bad += 1
print(f"rows recomputed {n}, mismatches {bad}")

same = all(rows("final", "improved")[i]["top5"] == rows("final", "ensemble_tag_blend")[i]["top5"] for i in rows("final", "improved"))
print("final: 'improved' rows identical to candidate ensemble_tag_blend:", same)
same = all(rows("final", "baseline")[i]["top5"] == FB["heldout"]["final_per_query_by_candidate"]["baseline"][j]["top5"]
           for j, i in enumerate(rows("final", "baseline")))
print("final: baseline rows identical in both blocks:", same)
print("candidates scored on 'final' in the saved run:", list(FB["heldout"]["final_all_candidates"]))
print("candidates scored on 'test' in the saved run: baseline + chosen only ->",
      list(FB["heldout"]["test"]["per_query"]))

for split in ("dev", "test", "final"):
    qs = [q for q in Q.values() if q["split"] == split]
    ceil = mean(min(sum(1 for g in q["rel"].values() if g > 0), 5) / 5 for q in qs)
    nrel = [len(q["rel"]) for q in qs]
    print(f"{split}: max achievable P@5 = {ceil:.3f}; relevant paintings per query min {min(nrel)} max {max(nrel)} mean {mean(nrel):.2f}")

def walk(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from walk(v, f"{path}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from walk(v, f"{path}[{i}]")
    else:
        yield path, x
import json as _json
hits = []
for p in (ROOT / "reports").glob("*.json"):
    for path, v in walk(_json.loads(p.read_text())):
        if "ndcg" in path and isinstance(v, float) and round(v, 3) == 0.729:
            hits.append(f"{p.name}:{path}={v}")
print("nDCG values in reports/*.json that round to 0.729:", hits or "none")
src = (ROOT / "src" / "build_report.py").read_text().splitlines()
print("build_report.py lines with 0.729:", [i + 1 for i, l in enumerate(src) if "0.729" in l])
print("head on 'final' (saved, corrected run): head", round(FB["heldout"]["final_all_candidates"]["diagonal_head_512"]["ndcg_at_5"], 4),
      "baseline", round(FB["heldout"]["final_all_candidates"]["baseline"]["ndcg_at_5"], 4))
