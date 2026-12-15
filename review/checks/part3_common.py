"""Shared read-only helpers for the part3_*.py checks. python3 only, no numpy, no torch."""
import json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load(rel):
    return json.loads((ROOT / rel).read_text())


FB = load("reports/feature_b_results.json")
P3 = load("reports/part3_analysis.json")
Q = {q["id"]: q for q in load("eval/feature_b_queries.json")["queries"]}
GALLERY = {g["file"]: g for g in load("materials/styles/manifest.json")}


def ndcg5(top5, rel):
    dcg = sum(rel.get(f, 0) / math.log2(i + 2) for i, f in enumerate(top5[:5]))
    ideal = sorted(rel.values(), reverse=True)[:5]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def rows(split, which):
    """which = 'baseline' | 'improved' for test/final, or a candidate name for final."""
    if which in ("baseline", "improved"):
        return {r["id"]: r for r in FB["heldout"][split]["per_query"][which]}
    return {r["id"]: r for r in FB["heldout"]["final_per_query_by_candidate"][which]}
