"""Part 3 follow-up analysis: how solid is the Feature-B improvement?

Two questions a sceptical reader asks, answered with data rather than prose.

1. **The two held-out splits disagree** — the chosen configuration is roughly
   neutral on the first held-out split (`test`) and better on the clean one
   (`final`), though its 95% interval includes zero. With twenty queries per split
   that could easily be sampling noise, so this reports bootstrap confidence
   intervals over queries for the baseline-to-improved difference on each split.
   If the intervals overlap each other and straddle zero on one split, the honest
   reading is "not resolvable at n=20", not "it works on one split only".

2. **Did the tag blend win only because the queries share words with the tags?**
   The relevance judgments were written while the gallery tags were visible, so
   the tag-blend component could be rewarded for lexical overlap rather than for
   genuine retrieval. Each held-out query is therefore partitioned by whether it
   shares a content word with any tag of its own relevant paintings, and the
   improvement is reported separately on each part. The partition does not isolate
   the tag blend by itself; see the per-component split (not in the report since 18 December).

Writes reports/part3_analysis.json.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "reports" / "feature_b_results.json"
QUERIES = ROOT / "eval" / "feature_b_queries.json"
OUT = ROOT / "reports" / "part3_analysis.json"

STOPWORDS = {
    "a", "an", "the", "of", "and", "or", "with", "in", "on", "at", "by", "for", "to",
    "from", "into", "that", "this", "it", "its", "as", "is", "are", "was", "were",
    "be", "been", "very", "more", "most", "some", "any", "no", "not", "one", "two",
    "painting", "artwork", "picture", "image", "scene", "seen", "looking", "main",
    "subject", "whole", "almost", "like", "own", "full", "single", "many", "small",
    "big", "large", "across", "over", "under", "through", "their", "them",
}
METRICS = ("p_at_1", "p_at_5", "ndcg_at_5", "mrr", "ap")


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z']+", text.lower()) if w not in STOPWORDS and len(w) > 2}


def bootstrap_ci(diffs: list[float], iterations: int = 20000, seed: int = 1337,
                 alpha: float = 0.05) -> dict:
    """Percentile bootstrap over queries for the mean paired difference."""
    arr = np.asarray(diffs, dtype=float)
    if arr.size == 0:
        return {"mean": 0.0, "lo": 0.0, "hi": 0.0, "n": 0, "excludes_zero": False}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(iterations, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(arr.mean()), "lo": float(lo), "hi": float(hi),
            "n": int(arr.size), "excludes_zero": bool(lo > 0 or hi < 0),
            "iterations": iterations, "confidence": 1 - alpha}


def bootstrap_gain_difference(test: list[float], final: list[float], iterations: int = 20000,
                              seed: int = 1337, alpha: float = 0.05) -> dict:
    """Unpaired percentile bootstrap of (mean gain on final) - (mean gain on test).

    Overlapping per-split intervals are a weak test of whether the splits disagree, so this
    resamples each split's per-query gains on its own and reports the difference directly.
    """
    a, b = np.asarray(test, dtype=float), np.asarray(final, dtype=float)
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, a.size, size=(iterations, a.size))
    ib = rng.integers(0, b.size, size=(iterations, b.size))
    lo, hi = np.quantile(b[ib].mean(axis=1) - a[ia].mean(axis=1), [alpha / 2, 1 - alpha / 2])
    return {"mean": float(b.mean() - a.mean()), "lo": float(lo), "hi": float(hi),
            "excludes_zero": bool(lo > 0 or hi < 0), "iterations": iterations,
            "confidence": 1 - alpha, "seed": seed, "metric": "ndcg_at_5",
            "difference": "final gain minus test gain"}


def main() -> None:
    data = json.loads(RESULTS.read_text())
    queries = {q["id"]: q for q in json.loads(QUERIES.read_text())["queries"]}
    gallery = {item["file"]: item for item in
               json.loads((ROOT / "materials" / "styles" / "manifest.json").read_text())}

    out: dict = {"splits": {}, "tag_overlap": {}, "cross_split": {}}
    ndcg_gains: dict[str, list[float]] = {}

    for split, block in data.get("heldout", {}).items():
        if not isinstance(block, dict) or "per_query" not in block:
            continue
        base = {r["id"]: r for r in block["per_query"]["baseline"]}
        imp = {r["id"]: r for r in block["per_query"]["improved"]}
        ids = sorted(set(base) & set(imp))
        per_metric = {}
        for metric in METRICS:
            diffs = [imp[i][metric] - base[i][metric] for i in ids]
            per_metric[metric] = {
                "baseline_mean": float(np.mean([base[i][metric] for i in ids])),
                "improved_mean": float(np.mean([imp[i][metric] for i in ids])),
                "bootstrap": bootstrap_ci(diffs),
            }
        out["splits"][split] = {"n_queries": len(ids), "metrics": per_metric}
        ndcg_gains[split] = [imp[i]["ndcg_at_5"] - base[i]["ndcg_at_5"] for i in ids]
        nd = per_metric["ndcg_at_5"]["bootstrap"]
        print(f"[{split}] nDCG@5 difference {nd['mean']:+.4f} "
              f"95% CI [{nd['lo']:+.4f}, {nd['hi']:+.4f}] "
              f"{'(excludes 0)' if nd['excludes_zero'] else '(includes 0)'}")

        # ---- tag-overlap partition ----
        groups: dict[str, list[str]] = {"shares_a_tag_word": [], "no_shared_tag_word": []}
        for qid in ids:
            q = queries[qid]
            qw = words(q["text"])
            tag_words: set[str] = set()
            for file in q["rel"]:
                for tag in gallery.get(file, {}).get("tags", []):
                    tag_words |= words(tag)
            key = "shares_a_tag_word" if qw & tag_words else "no_shared_tag_word"
            groups[key].append(qid)
        partition = {}
        for key, qids in groups.items():
            if not qids:
                continue
            diffs = [imp[i]["ndcg_at_5"] - base[i]["ndcg_at_5"] for i in qids]
            partition[key] = {
                "n_queries": len(qids), "query_ids": qids,
                "baseline_ndcg_at_5": float(np.mean([base[i]["ndcg_at_5"] for i in qids])),
                "improved_ndcg_at_5": float(np.mean([imp[i]["ndcg_at_5"] for i in qids])),
                "bootstrap_difference": bootstrap_ci(diffs),
            }
            print(f"   {key:22s} n={len(qids):2d} "
                  f"{partition[key]['baseline_ndcg_at_5']:.4f} -> "
                  f"{partition[key]['improved_ndcg_at_5']:.4f} "
                  f"(Δ {partition[key]['bootstrap_difference']['mean']:+.4f})")
        out["tag_overlap"][split] = partition

    # ---- per-component comparison on the clean split ----
    by_cand = data.get("heldout", {}).get("final_per_query_by_candidate", {})
    if "baseline" in by_cand:
        base_rows = {r["id"]: r for r in by_cand["baseline"]}
        out["components_on_final_split"] = {}
        for name, rows in by_cand.items():
            if name == "baseline":
                continue
            rows_by_id = {r["id"]: r for r in rows}
            ids = sorted(set(base_rows) & set(rows_by_id))
            diffs = [rows_by_id[i]["ndcg_at_5"] - base_rows[i]["ndcg_at_5"] for i in ids]
            ci = bootstrap_ci(diffs)
            out["components_on_final_split"][name] = {
                "baseline_ndcg_at_5": float(np.mean([base_rows[i]["ndcg_at_5"] for i in ids])),
                "candidate_ndcg_at_5": float(np.mean([rows_by_id[i]["ndcg_at_5"] for i in ids])),
                "bootstrap_difference": ci,
            }
            print(f"[final] {name:22s} Δ nDCG@5 {ci['mean']:+.4f} "
                  f"95% CI [{ci['lo']:+.4f}, {ci['hi']:+.4f}]")

        # ---- the tag-word partition, one component at a time (R-12) ----
        # Does ensembling alone (which never sees the tags) show the same pattern? And do the
        # groups simply differ in difficulty? The same steps are shown at raw CLIP's median.
        nd = {name: {r["id"]: r["ndcg_at_5"] for r in rows} for name, rows in by_cand.items()}

        def steps(qids: list[str]) -> dict:
            mean = lambda name: float(np.mean([nd[name][i] for i in qids]))  # noqa: E731
            return {"n_queries": len(qids), "raw_clip_ndcg_at_5": mean("baseline"),
                    "ensembling_minus_raw_clip": mean("prompt_ensemble") - mean("baseline"),
                    "tag_blend_minus_ensembling": mean("ensemble_tag_blend") - mean("prompt_ensemble")}

        if {"prompt_ensemble", "ensemble_tag_blend"} <= set(nd) and "final" in out["tag_overlap"]:
            median = float(np.median(list(nd["baseline"].values())))
            hard = [i for i in sorted(nd["baseline"]) if nd["baseline"][i] < median]
            easy = [i for i in sorted(nd["baseline"]) if nd["baseline"][i] >= median]
            out["components_by_query_group_on_final"] = {
                "tag_word": {k: steps(v["query_ids"]) for k, v in out["tag_overlap"]["final"].items()},
                "raw_clip_median": median,
                "difficulty": {"raw_clip_below_median": steps(hard),
                               "raw_clip_at_or_above_median": steps(easy)},
            }
            for part in ("tag_word", "difficulty"):
                for key, g in out["components_by_query_group_on_final"][part].items():
                    print(f"[final] {key:28s} n={g['n_queries']:2d} raw {g['raw_clip_ndcg_at_5']:.4f} "
                          f"ensembling {g['ensembling_minus_raw_clip']:+.4f} "
                          f"tag blend step {g['tag_blend_minus_ensembling']:+.4f}")

    # ---- do the two held-out splits really disagree? ----
    if {"test", "final"} <= set(out["splits"]):
        a = out["splits"]["test"]["metrics"]["ndcg_at_5"]["bootstrap"]
        b = out["splits"]["final"]["metrics"]["ndcg_at_5"]["bootstrap"]
        out["cross_split"] = {
            "test_difference_ci": [a["lo"], a["hi"]],
            "final_difference_ci": [b["lo"], b["hi"]],
            "intervals_overlap": not (a["hi"] < b["lo"] or b["hi"] < a["lo"]),
            "baseline_difficulty": {
                "test_baseline_ndcg_at_5":
                    out["splits"]["test"]["metrics"]["ndcg_at_5"]["baseline_mean"],
                "final_baseline_ndcg_at_5":
                    out["splits"]["final"]["metrics"]["ndcg_at_5"]["baseline_mean"],
            },
            "reading": (
                "the two splits differ in baseline difficulty and each has only twenty "
                "queries, so the per-split differences are compared only with their own "
                "baseline; overlapping bootstrap intervals mean the apparent disagreement "
                "is consistent with sampling noise rather than with the improvement "
                "working on one split and not the other"
            ),
        }
        out["cross_split"]["gain_difference"] = gd = bootstrap_gain_difference(
            ndcg_gains["test"], ndcg_gains["final"])
        print(f"intervals overlap: {out['cross_split']['intervals_overlap']}; final - test gain "
              f"{gd['mean']:+.4f} 95% CI [{gd['lo']:+.4f}, {gd['hi']:+.4f}]")

    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
