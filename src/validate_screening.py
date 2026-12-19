"""Part 2 — find a candidate-screening scheme that actually predicts the full run.

The first attempt screened candidates with a short run (100 of 300 steps) at the
full resolution. Measured on the development set, that scheme picked the same
winner as the full run only about half the time (52% on average over the seven
penalty weights tried): a high style weight
converges more slowly, so an early snapshot systematically flatters the weaker
candidates. Screening like that would have made the search's choices close to
arbitrary.

This script measures the alternative: run every candidate to **full
convergence** but at a **reduced resolution**, and ask whether that ranking
transfers to full resolution. Gram matrices are normalised per spatial position,
so the style term is meant to be resolution-independent; whether it is in
practice is an empirical question, and this answers it.

Reference: the full-resolution results already in reports/enhance_tuning.json.

Writes reports/screening_validation.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.device import pick_device, seed_everything
from src.enhance import EnhancementPolicy, content_distance
from src.nst import StyleConfig, StyleTransfer, load_tensor, to_pil
from src.style_classifier import StyleScorer
from src.tune_enhance import DEV_PAIRS, LAMBDA_GRID, _dev_path, spearman

ROOT = Path(__file__).resolve().parent.parent
STYLES = ROOT / "materials" / "styles"
TUNING = ROOT / "reports" / "enhance_tuning.json"
OUT = ROOT / "reports" / "screening_validation.json"


def objective(target_prob: float, content_norm: float, lam: float) -> float:
    return float(np.log(max(target_prob, 1e-9)) - lam * content_norm)


def main(screen_sizes: list[int], steps: int, full_size: int, style_weight: float) -> None:
    seed_everything(1337)
    device = pick_device()
    transfer = StyleTransfer(device)
    scorer = StyleScorer(device)
    reference = json.loads(TUNING.read_text())

    baseline_cfg = StyleConfig(steps=steps, size=full_size, content_weight=1.0,
                              style_weight=style_weight, optimizer="adam")
    candidates = EnhancementPolicy().candidates(baseline_cfg)
    names = [n for n, _ in candidates]

    results: dict = {
        "setup": {
            "screen_sizes": screen_sizes, "screen_steps": steps, "full_size": full_size,
            "reference": "the full-resolution runs in reports/enhance_tuning.json",
            "question": "does a full-convergence run at a smaller resolution rank the "
                        "candidates the way the full-resolution run does?",
        },
        "schemes": {},
    }

    # The scheme already measured: a short run at full resolution.
    short = {}
    for lam in LAMBDA_GRID:
        rhos, agree = [], 0
        for pair in reference["pairs"]:
            s = [objective(r["screen_target_prob"], r["screen_content_norm"], lam)
                 for r in pair["candidates"]]
            f = [objective(r["full_target_prob"], r["full_content_norm"], lam)
                 for r in pair["candidates"]]
            rhos.append(spearman(s, f))
            agree += int(int(np.argmax(s)) == int(np.argmax(f)))
        short[f"{lam}"] = {"mean_spearman": float(np.mean(rhos)),
                           "top1_agreement": agree / len(reference["pairs"])}
    results["schemes"][f"short_run_{reference['setup']['screen_steps']}steps_at_{full_size}px"] = short

    # The alternative: full convergence at a smaller resolution.
    for size in screen_sizes:
        per_pair = []
        for stem, style_file in DEV_PAIRS:
            content = Image.open(_dev_path(stem)).convert("RGB")
            style = Image.open(STYLES / style_file).convert("RGB")
            content_t = load_tensor(content, size, device)
            style_t = load_tensor(style, size, device)
            ref = transfer.run(content_t, style_t, baseline_cfg.replace(steps=steps, size=size))
            ref_content = max(content_distance(transfer, ref["image"], content_t,
                                               baseline_cfg.content_layer), 1e-8)
            rows = []
            for name, cand in candidates:
                res = transfer.run(content_t, style_t, cand.replace(size=size, steps=steps))
                prob = scorer.score(to_pil(res["image"]), style_file)["target_prob"]
                cd = content_distance(transfer, res["image"], content_t,
                                      baseline_cfg.content_layer) / ref_content
                rows.append({"candidate": name, "target_prob": prob, "content_norm": cd})
            per_pair.append({"content": stem, "style": style_file, "candidates": rows})
            print(f"  {size}px {stem:14s} done")

        scheme = {}
        for lam in LAMBDA_GRID:
            rhos, agree = [], 0
            for small, full in zip(per_pair, reference["pairs"]):
                order = {r["candidate"]: r for r in small["candidates"]}
                s = [objective(order[n]["target_prob"], order[n]["content_norm"], lam)
                     for n in names]
                full_by_name = {r["candidate"]: r for r in full["candidates"]}
                f = [objective(full_by_name[n]["full_target_prob"],
                               full_by_name[n]["full_content_norm"], lam) for n in names]
                rhos.append(spearman(s, f))
                agree += int(int(np.argmax(s)) == int(np.argmax(f)))
            scheme[f"{lam}"] = {"mean_spearman": float(np.mean(rhos)),
                                "top1_agreement": agree / len(per_pair)}
        results["schemes"][f"full_run_{steps}steps_at_{size}px"] = scheme
        results.setdefault("raw", {})[f"{size}px"] = per_pair

    print()
    for scheme, rows in results["schemes"].items():
        best = max(rows.values(), key=lambda r: r["top1_agreement"])
        mean_agree = float(np.mean([r["top1_agreement"] for r in rows.values()]))
        mean_rho = float(np.mean([r["mean_spearman"] for r in rows.values()]))
        print(f"{scheme:34s} mean top-1 agreement {mean_agree:.0%} "
              f"(best {best['top1_agreement']:.0%}), mean rho {mean_rho:+.3f}")
        results["schemes"][scheme] = {"per_lambda": rows,
                                      "mean_top1_agreement": mean_agree,
                                      "mean_spearman": mean_rho}

    OUT.write_text(json.dumps(results, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen-sizes", type=int, nargs="+", default=[192, 256])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--full-size", type=int, default=384)
    ap.add_argument("--style-weight", type=float, default=1e6)
    args = ap.parse_args()
    main(args.screen_sizes, args.steps, args.full_size, args.style_weight)
