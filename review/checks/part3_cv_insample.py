"""Check 2: is the tag blend's 'cross-validated' dev score really out-of-sample?
Reads reports/feature_b_results.json and src/run_feature_b.py, src/curator.py (text only)."""
from part3_common import FB, ROOT, Q

cv, grid = FB["dev_cv"], FB["grids"]["tag_weight"]
print("tag grid weights tried:", list(grid))
print("grid['0.00'] == dev_cv['prompt_ensemble'] (weight 0 IS prompt ensembling):", grid["0.00"] == cv["prompt_ensemble"])
print("dev_cv['ensemble_tag_blend'] == grid[selected]:", cv["ensemble_tag_blend"] == grid[f"{FB['grids']['selected_tag_weight']:.2f}"])
n_dev = sum(1 for q in Q.values() if q["split"] == "dev")
folds = cv["baseline"]["cv_folds"]
print(f"dev queries {n_dev}, folds {folds}: fold sizes {[n_dev // folds + (1 if i < n_dev % folds else 0) for i in range(folds)]}"
      " -> equal folds, so mean of fold means = plain mean over all dev queries")
src = (ROOT / "src" / "run_feature_b.py").read_text()
print("no_op build used for the tag grid (fits nothing):", "cross_validate(curator, dev, no_op, cfg)" in src)
print("tag weight picked as max over the grid of these scores:", "best_tw = float(max(tag_grid" in src)
gain = cv["ensemble_tag_blend"]["ndcg_at_5"] - cv["prompt_ensemble"]["ndcg_at_5"]
print(f"dev gain of tag blend over prompt ensemble: {gain:+.4f}; fold s.d. of nDCG@5: "
      f"{cv['prompt_ensemble']['ndcg_at_5_std']:.3f} / {cv['ensemble_tag_blend']['ndcg_at_5_std']:.3f}")
print("dev CV nDCG@5 by candidate (selection = max over non-baseline):")
for k, v in sorted(cv.items(), key=lambda kv: -kv[1]["ndcg_at_5"]):
    kind = {"baseline": "no fit: plain dev mean", "prompt_ensemble": "no fit: plain dev mean",
            "ensemble_tag_blend": "best of 6 plain dev means (in-sample)",
            "fusion_ranker": "real CV (fit on 16, score 4), best of 5 decays",
            "diagonal_head_512": "real CV (fit on 16, score 4)"}[k]
    print(f"   {k:20s} {v['ndcg_at_5']:.4f}  [{kind}]")
dec = FB["grids"]["fusion_weight_decay"]
vals = [v["ndcg_at_5"] for v in dec.values()]
print(f"fusion decay grid {list(dec)}; selected {FB['grids']['selected_fusion_weight_decay']} (grid edge); "
      f"range of CV scores {min(vals):.4f}..{max(vals):.4f}")
cur = (ROOT / "src" / "curator.py").read_text().splitlines()
es = [i + 1 for i, l in enumerate(cur) if "m, _ = curator.evaluate(dev_queries, dev_cfg)" in l]
print("train_head 'early stopping' scores the queries it trains on (curator.py line):", es)
print("head in-sample vs CV:", {k: FB['grids']['diagonal_head_in_sample_vs_cv'][k] for k in ('in_sample_dev_ndcg_at_5', 'cross_validated_dev_ndcg_at_5', 'training_detail')})
