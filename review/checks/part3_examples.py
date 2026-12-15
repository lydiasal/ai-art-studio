"""Check 4: which held-out queries are real successes and failures? Lists every test/final query
with raw-CLIP and chosen-config nDCG@5 from reports/feature_b_results.json, checks the report's
section 3.6 examples, and groups queries by a PROVISIONAL query type. The type labels below are
the reviewer's own reading of each query text, not the team's: the team must confirm them before
any number from this grouping goes into the report. Read-only."""
from part3_common import Q, mean, rows

TYPE = {  # reviewer's provisional labels: subject / colour-light / technique / mood
    "q02": "subject", "q04": "subject", "q06": "subject", "q08": "technique", "q10": "subject",
    "q12": "subject", "q14": "subject", "q16": "technique", "q18": "subject", "q20": "subject",
    "q22": "subject", "q24": "technique", "q26": "colour-light", "q28": "subject", "q30": "colour-light",
    "q32": "subject", "q34": "technique", "q36": "colour-light", "q38": "mood", "q40": "subject",
    "q41": "technique", "q42": "subject", "q43": "subject", "q44": "subject", "q45": "technique",
    "q46": "colour-light", "q47": "subject", "q48": "subject", "q49": "colour-light", "q50": "subject",
    "q51": "subject", "q52": "technique", "q53": "colour-light", "q54": "subject", "q55": "subject",
    "q56": "colour-light", "q57": "technique", "q58": "subject", "q59": "subject", "q60": "mood",
}
allrows = []
for split in ("test", "final"):
    B, I = rows(split, "baseline"), rows(split, "improved")
    for qid in B:
        allrows.append((B[qid]["ndcg_at_5"], I[qid]["ndcg_at_5"], qid, split, Q[qid]["text"]))
print("held-out queries sorted by raw-CLIP nDCG@5 (raw -> chosen):")
for b, i, qid, split, text in sorted(allrows):
    print(f"   {qid} {split:5s} {TYPE[qid]:12s} {b:.3f} -> {i:.3f}  {text}")
print("split means of raw CLIP:", {s: round(mean(r[0] for r in allrows if r[3] == s), 4) for s in ("test", "final")})
print("\nreport 3.6 examples:")
for qid in ("q41", "q04", "q14"):
    r = [x for x in allrows if x[2] == qid][0]
    print(f"   {qid} '{r[4]}' ({r[3]}): raw {r[0]:.3f} -> chosen {r[1]:.3f}")
for qid in ("q03", "q37"):
    print(f"   {qid} '{Q[qid]['text']}' is split '{Q[qid]['split']}': no per-query dev result is saved")
print("\nby provisional type (40 held-out queries):")
for t in ("subject", "colour-light", "technique", "mood"):
    rs = [x for x in allrows if TYPE[x[2]] == t]
    print(f"   {t:12s} n={len(rs):2d} raw {mean(x[0] for x in rs):.3f}  chosen {mean(x[1] for x in rs):.3f}")
