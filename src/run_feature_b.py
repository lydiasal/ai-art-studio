"""Part 3 Feature B experiment: baseline CLIP retrieval vs. an improved curator.

Protocol (corrected — see the note at the bottom of this docstring)
-------------------------------------------------------------------
Three query splits, judged from the paintings (eval/feature_b_queries.json: dev and
test before any model was run, final later, after the first run):

  dev   (20)  develop and select; trained candidates are scored by 5-fold CV inside
              this split, parameter-free ones (including each tag weight) by their dev mean
  test  (20)  first held-out split, already scored once under the flawed protocol
  final (20)  clean held-out split; each run scores it for the chosen config and,
              for the ablation, every candidate

Candidates compared by cross-validated nDCG@5 on dev:
  baseline            raw CLIP cosine on the bare query (no parameters)
  prompt ensemble     average of 6 templated query embeddings (no parameters)
  + tag blend         blend with the tag text (1 weight, picked from a grid on all dev queries)
  fusion ranker       4 learned weights over 4 similarity features
  diagonal head       512 learned weights over CLIP dimensions (kept as an ablation)

Why the protocol was corrected: a first run selected the 512-parameter diagonal
head because it scored best *on the development queries it had been trained on*.
That is a training score, not a validation score. On held-out queries that
configuration was worse than plain CLIP. The selection is now cross-validated,
which rejects the head automatically, and the `final` split gives a test set
that was never scored under the old protocol. Both are reported.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from src.curator import (
    CKPT, FEATURE_NAMES, Clip, Curator, CuratorConfig, cross_validate, load_gallery,
    load_queries, train_fusion, train_head,
)
from src.device import pick_device, seed_everything

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "feature_b_results.json"

TAG_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
DECAY_GRID = (0.01, 0.05, 0.1, 0.3, 1.0)


def main() -> None:
    seed_everything(1337)
    device = pick_device()
    clip = Clip(device)
    gallery = load_gallery()
    queries = load_queries()
    dev = [q for q in queries if q["split"] == "dev"]
    test = [q for q in queries if q["split"] == "test"]
    final = [q for q in queries if q["split"] == "final"]
    print(f"gallery={len(gallery)} · dev={len(dev)} test={len(test)} final={len(final)}")

    curator = Curator(clip, gallery)
    results: dict = {
        "setup": {
            "clip_model": "ViT-B-32-quickgelu / openai (pretrained, never fine-tuned)",
            "gallery_size": len(gallery),
            "splits": {"dev": len(dev), "test": len(test), "final": len(final)},
            "judgments": "graded 2/1/0, written by hand from the paintings before any "
                         "model was run on them",
            "selection_rule": "5-fold cross-validated nDCG@5 within the dev split",
            "features": list(FEATURE_NAMES),
        },
        "dev_cv": {}, "grids": {}, "heldout": {},
    }

    def no_op(_train_queries):
        return None

    # ---------------- candidates without trained parameters ----------------
    base_cfg = CuratorConfig(ensemble=False, tag_weight=0.0, name="baseline_raw_clip")
    ens_cfg = CuratorConfig(ensemble=True, tag_weight=0.0, name="prompt_ensemble")
    for label, cfg in (("baseline", base_cfg), ("prompt_ensemble", ens_cfg)):
        m = cross_validate(curator, dev, no_op, cfg)
        results["dev_cv"][label] = m
        print(f"{label:18s} cv nDCG@5={m['ndcg_at_5']:.4f} (±{m['ndcg_at_5_std']:.4f}) "
              f"P@1={m['p_at_1']:.3f}")

    # ---------------- tag blend weight, chosen by CV ----------------
    tag_grid = {}
    for tw in TAG_GRID:
        cfg = CuratorConfig(ensemble=True, tag_weight=tw, name=f"tag_{tw}")
        tag_grid[f"{tw:.2f}"] = cross_validate(curator, dev, no_op, cfg)
        print(f"  tag_weight={tw:.2f} cv nDCG@5={tag_grid[f'{tw:.2f}']['ndcg_at_5']:.4f}")
    results["grids"]["tag_weight"] = tag_grid
    best_tw = float(max(tag_grid, key=lambda k: tag_grid[k]["ndcg_at_5"]))
    results["grids"]["selected_tag_weight"] = best_tw
    tag_cfg = CuratorConfig(ensemble=True, tag_weight=best_tw, name="ensemble_tag_blend")
    results["dev_cv"]["ensemble_tag_blend"] = tag_grid[f"{best_tw:.2f}"]
    print(f"selected tag_weight={best_tw} by CV")

    # ---------------- fusion ranker: weight decay chosen by CV ----------------
    fusion_cfg = CuratorConfig(ensemble=True, tag_weight=0.0, use_fusion=True,
                               name="fusion_ranker")
    decay_grid = {}
    for decay in DECAY_GRID:
        def build(train_q, decay=decay):
            curator.fusion = train_fusion(curator, train_q, weight_decay=decay)
            return lambda: None
        decay_grid[f"{decay}"] = cross_validate(curator, dev, build, fusion_cfg)
        print(f"  fusion weight_decay={decay:<5} cv nDCG@5={decay_grid[f'{decay}']['ndcg_at_5']:.4f}")
    results["grids"]["fusion_weight_decay"] = decay_grid
    best_decay = float(max(decay_grid, key=lambda k: decay_grid[k]["ndcg_at_5"]))
    results["grids"]["selected_fusion_weight_decay"] = best_decay
    results["dev_cv"]["fusion_ranker"] = decay_grid[f"{best_decay}"]
    print(f"selected fusion weight_decay={best_decay} by CV")

    # ---------------- diagonal head: the overfitting ablation ----------------
    head_cfg = CuratorConfig(ensemble=True, tag_weight=0.0, use_head=True,
                             name="diagonal_head_512")

    def build_head(train_q):
        head, _ = train_head(clip, curator, train_q,
                             CuratorConfig(ensemble=True, tag_weight=0.0))
        curator.head = head
        return lambda: None

    head_cv = cross_validate(curator, dev, build_head, head_cfg)
    results["dev_cv"]["diagonal_head_512"] = head_cv
    print(f"diagonal_head_512 cv nDCG@5={head_cv['ndcg_at_5']:.4f} "
          f"(±{head_cv['ndcg_at_5_std']:.4f})")

    # Its in-sample fit, to show the gap that made the first protocol fail.
    head_full, head_info = train_head(clip, curator, dev,
                                      CuratorConfig(ensemble=True, tag_weight=0.0))
    curator.head = head_full
    head_insample, _ = curator.evaluate(dev, head_cfg)
    results["grids"]["diagonal_head_in_sample_vs_cv"] = {
        "in_sample_dev_ndcg_at_5": head_insample["ndcg_at_5"],
        "cross_validated_dev_ndcg_at_5": head_cv["ndcg_at_5"],
        "n_parameters": int(curator.image_emb.shape[1]),
        "n_training_queries": len(dev),
        "note": "the in-sample number is what the first, flawed protocol selected on",
        "training_detail": head_info["best"],
    }
    print(f"  diagonal head in-sample dev nDCG@5={head_insample['ndcg_at_5']:.4f} "
          f"vs cross-validated {head_cv['ndcg_at_5']:.4f}  <-- the overfitting gap")

    # ---------------- freeze the winner ----------------
    candidates = {
        "baseline": base_cfg, "prompt_ensemble": ens_cfg, "ensemble_tag_blend": tag_cfg,
        "fusion_ranker": fusion_cfg, "diagonal_head_512": head_cfg,
    }
    improvements = {k: v for k, v in results["dev_cv"].items() if k != "baseline"}
    chosen_name = max(improvements, key=lambda k: improvements[k]["ndcg_at_5"])
    chosen = candidates[chosen_name]
    results["chosen"] = {"name": chosen_name, **chosen.as_dict(),
                         "dev_cv_ndcg_at_5": improvements[chosen_name]["ndcg_at_5"]}
    print(f"\nFROZEN improvement selected by CV: {chosen_name}")

    # Refit on the whole dev split with the selected hyperparameters.
    curator.head = None
    # The fusion ranker is always refitted on the full dev split, even when it was
    # not selected, so the held-out ablation table can include it.
    curator.fusion = train_fusion(curator, dev, weight_decay=best_decay)
    results["grids"]["fusion_weights_refit_on_dev"] = dict(
        zip(FEATURE_NAMES, [round(float(v), 4) for v in curator.fusion])
    )
    print(f"  fusion weights (refit on all dev): "
          f"{results['grids']['fusion_weights_refit_on_dev']}")
    if chosen.use_fusion:
        results["chosen"]["fusion_weights"] = results["grids"]["fusion_weights_refit_on_dev"]
    if chosen.use_head:
        curator.head = head_full

    # ---------------- held-out evaluations ----------------
    for split_name, split_queries in (("test", test), ("final", final)):
        if not split_queries:
            continue
        b_metrics, b_rows = curator.evaluate(split_queries, base_cfg)
        i_metrics, i_rows = curator.evaluate(split_queries, chosen)
        results["heldout"][split_name] = {
            "baseline": b_metrics, "improved": i_metrics,
            "delta": {k: i_metrics[k] - b_metrics[k] for k in b_metrics},
            "per_query": {"baseline": b_rows, "improved": i_rows},
        }
        print(f"\n=== held-out split '{split_name}' ({len(split_queries)} queries) ===")
        for k in ("p_at_1", "p_at_5", "ndcg_at_5", "mrr", "ap"):
            print(f"  {k:10s} baseline {b_metrics[k]:.4f} -> improved {i_metrics[k]:.4f} "
                  f"({i_metrics[k] - b_metrics[k]:+.4f})")

    # Also report every candidate on the clean split, for the discussion only.
    if final:
        results["heldout"]["final_all_candidates"] = {}
        for name, cfg in candidates.items():
            if cfg.use_fusion and curator.fusion is None:
                continue
            if cfg.use_head:
                curator.head = head_full
            m, rows = curator.evaluate(final, cfg)
            results["heldout"]["final_all_candidates"][name] = m
            results["heldout"].setdefault("final_per_query_by_candidate", {})[name] = rows
            print(f"  [final] {name:20s} nDCG@5={m['ndcg_at_5']:.4f} P@1={m['p_at_1']:.3f}")
        if not chosen.use_head:
            curator.head = None

    CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "head": head_full.detach().cpu(),
        "fusion": curator.fusion.detach().cpu() if curator.fusion is not None else None,
        "config": chosen.as_dict(),
        "clip_model": "ViT-B-32-quickgelu",
        "clip_pretrained": "openai",
        "files": curator.files,
        "feature_names": list(FEATURE_NAMES),
        "dev_cv_metrics": improvements[chosen_name],
        "test_metrics": results["heldout"].get("final", {}).get("improved")
        or results["heldout"].get("test", {}).get("improved"),
        "baseline_test_metrics": results["heldout"].get("final", {}).get("baseline")
        or results["heldout"].get("test", {}).get("baseline"),
    }, CKPT)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))
    print(f"\nsaved {CKPT} and {OUT}")


if __name__ == "__main__":
    main()
