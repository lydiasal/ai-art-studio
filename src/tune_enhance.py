"""Part 2 — fix the first design's two free choices on the DEVELOPMENT set.

This script belongs to the first design (λ, screening). The final objective's μ was
not chosen here. Neither choice below was made on the 20 personal evaluation photos:

1. **lambda** in the search objective
       J = log p(target painting) - lambda * (content_distance / baseline_content_distance)
   Choosing lambda by the value of J itself would be circular, so it is chosen by
   what the resulting pick *does* on measures that are not in the objective at
   all: CLIP image-image similarity to the content photo and to the painting.
   The rule, fixed in advance: among the lambdas whose mean CLIP content
   similarity is no more than 0.01 below the baseline's, take the one with the
   largest mean CLIP style similarity. That encodes "take as much extra style as
   you can get without measurably damaging the photo".

2. **the screening budget.** The procedure screens candidates with a short run
   and repaints only the winner at full length, which is only sound if the short
   run ranks candidates roughly the way the full run does. This script measures
   that directly: every candidate is painted at both budgets on every
   development pair, and the rank correlation between the two is reported.

Writes reports/enhance_tuning.json and prints the chosen lambda. Nothing passes it
on: `src.tune_style freeze` has no lambda option.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.device import pick_device, seed_everything
from src.enhance import EnhancementPolicy, content_distance
from src.metrics_style import StyleMetrics
from src.nst import StyleConfig, StyleTransfer, load_tensor, to_pil
from src.style_classifier import StyleScorer

ROOT = Path(__file__).resolve().parent.parent
DEV_CONTENT = ROOT / "data" / "dev_content"
STYLES = ROOT / "materials" / "styles"
OUT = ROOT / "reports" / "enhance_tuning.json"

# Development pairs, the same ones used for the visual baseline tuning.
DEV_PAIRS: list[tuple[str, str]] = [
    ("dev_vineyard", "vangogh-poets-garden.jpg"),
    ("dev_river", "vangogh-fishing-in-spring.jpg"),
    ("dev_beach", "cross-beach-at-cabasson.jpg"),
    ("dev_church", "cezanne-bay-of-marseille.jpg"),
    ("dev_alley", "vangogh-bedroom.jpg"),
    ("dev_florist", "redon-still-life-with-flowers.jpg"),
]
LAMBDA_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
CONTENT_TOLERANCE = 0.01
SHEETS = ROOT / "reports" / "figures" / "candidate_sheets"
REFERENCE_PICKS = ROOT / "reports" / "human_candidate_picks.json"


def _refuse_to_overwrite(force: bool) -> None:
    """reports/enhance_tuning.json is in every FREEZE record: never overwrite it by accident."""
    if OUT.is_file() and not force:
        raise SystemExit(f"{OUT.relative_to(ROOT)} exists and is frozen evidence; "
                         "pass --force to overwrite it")


def _dev_path(stem: str) -> Path:
    for ext in (".jpg", ".jpeg", ".png"):
        p = DEV_CONTENT / f"{stem}{ext}"
        if p.is_file():
            return p
    raise FileNotFoundError(stem)


def spearman(a: list[float], b: list[float]) -> float:
    """Rank correlation without scipy (ties get average ranks)."""
    def ranks(v: list[float]) -> np.ndarray:
        arr = np.asarray(v, dtype=float)
        order = arr.argsort()
        r = np.empty(len(arr), dtype=float)
        r[order] = np.arange(1, len(arr) + 1)
        uniq, inv, counts = np.unique(arr, return_inverse=True, return_counts=True)
        sums = np.zeros(len(uniq))
        np.add.at(sums, inv, r)
        return (sums / counts)[inv]

    ra, rb = ranks(a), ranks(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denom = float(np.sqrt((ra**2).sum() * (rb**2).sum()))
    return float((ra * rb).sum() / denom) if denom > 0 else 0.0


def _candidate_sheet(stem: str, style_file: str, content: Image.Image,
                     style: Image.Image, images: dict[str, Image.Image],
                     order: list[str]) -> None:
    """One labelled sheet per development pair, for the reference pick used to choose lambda."""
    from PIL import ImageDraw

    SHEETS.mkdir(parents=True, exist_ok=True)
    cell = 300
    cols = len(order) + 2
    sheet = Image.new("RGB", (cell * cols, cell + 26), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    panels = [("content", content), ("style", style)] + \
             [(name, images[name]) for name in order]
    for i, (label, img) in enumerate(panels):
        thumb = img.copy()
        thumb.thumbnail((cell - 8, cell - 8))
        sheet.paste(thumb, (i * cell + (cell - thumb.width) // 2,
                            (cell - thumb.height) // 2))
        draw.text((i * cell + 6, cell + 7), label, fill=(0, 0, 0))
    sheet.save(SHEETS / f"{stem}__{Path(style_file).stem}.jpg", quality=90)


def select_lambda(data: dict) -> dict:
    """Choose lambda from already-rendered results. No rendering happens here.

    Two criteria, both outside the search objective:
      * metric criterion — the largest mean CLIP style similarity among lambdas whose
        mean CLIP content similarity stays within CONTENT_TOLERANCE of the baseline's;
      * reference criterion — agreement between the automatic pick and a reference pick of the
        best of the nine candidates per development pair, when those picks exist in
        reports/human_candidate_picks.json. The assignment explicitly sanctions tuning
        by visual inspection on the development set, so this is the cleanest
        non-circular target available.
    """
    pairs = data["pairs"]
    baseline_name = "uniformx1"
    reference = json.loads(REFERENCE_PICKS.read_text()) if REFERENCE_PICKS.is_file() else {}
    reference_picks = reference.get("picks", {})

    rows = {}
    for lam in LAMBDA_GRID:
        picks, clip_c, clip_s, ssims, edges, base_c, base_s = [], [], [], [], [], [], []
        agree = 0
        judged = 0
        for pair in pairs:
            objective = [np.log(max(r["screen_target_prob"], 1e-9)) - lam * r["screen_content_norm"]
                         for r in pair["candidates"]]
            pick = pair["candidates"][int(np.argmax(objective))]
            base = next(r for r in pair["candidates"] if r["candidate"] == baseline_name)
            picks.append(pick["candidate"])
            clip_c.append(pick["clip_content_sim"])
            clip_s.append(pick["clip_style_sim"])
            ssims.append(pick["ssim_content"])
            edges.append(pick["edge_iou_content"])
            base_c.append(base["clip_content_sim"])
            base_s.append(base["clip_style_sim"])
            key = f"{pair['content']}__{Path(pair['style']).stem}"
            if key in reference_picks:
                judged += 1
                agree += int(reference_picks[key] == pick["candidate"])
        rows[f"{lam}"] = {
            "picks": picks,
            "mean_clip_content_sim": float(np.mean(clip_c)),
            "mean_clip_style_sim": float(np.mean(clip_s)),
            "mean_ssim_content": float(np.mean(ssims)),
            "mean_edge_iou": float(np.mean(edges)),
            "delta_clip_content_vs_baseline": float(np.mean(clip_c) - np.mean(base_c)),
            "delta_clip_style_vs_baseline": float(np.mean(clip_s) - np.mean(base_s)),
            "non_baseline_picks": int(sum(1 for p in picks if p != baseline_name)),
            "reference_agreement": (agree / judged) if judged else None,
            "reference_judged_pairs": judged,
        }

    eligible = {k: v for k, v in rows.items()
                if v["delta_clip_content_vs_baseline"] >= -CONTENT_TOLERANCE}
    if not eligible:
        chosen = max(rows, key=lambda k: rows[k]["delta_clip_content_vs_baseline"])
        rule = ("no lambda stayed within the content tolerance, so the one preserving "
                "content best was taken")
    elif reference_picks:
        best_agreement = max(v["reference_agreement"] or 0.0 for v in eligible.values())
        tied = [k for k, v in eligible.items()
                if (v["reference_agreement"] or 0.0) >= best_agreement - 1e-9]
        # Among lambdas tied on reference agreement, prefer the middle of the tied range,
        # so the choice is not perched on the edge of a cliff.
        tied_sorted = sorted(tied, key=float)
        chosen = tied_sorted[len(tied_sorted) // 2]
        rule = (f"highest agreement with the reference pick of the best candidate "
                f"({best_agreement:.0%} on {eligible[chosen]['reference_judged_pairs']} dev pairs) "
                f"among lambdas whose mean CLIP content similarity stays within "
                f"{CONTENT_TOLERANCE} of the baseline's; ties broken by taking the middle "
                f"of the tied range")
    else:
        chosen = max(eligible, key=lambda k: eligible[k]["delta_clip_style_vs_baseline"])
        rule = (f"largest mean CLIP style similarity among lambdas whose mean CLIP content "
                f"similarity is within {CONTENT_TOLERANCE} of the baseline's "
                f"(no reference picks were available)")
    return {"lambda_selection": rows, "chosen_lambda": float(chosen),
            "selection_rule": rule,
            "reference_picks_used": bool(reference_picks)}


def main(steps: int, size: int, screen_steps: int, style_weight: float,
         content_weight: float, optimizer: str, force: bool = False) -> None:
    _refuse_to_overwrite(force)
    seed_everything(1337)
    device = pick_device()
    transfer = StyleTransfer(device)
    scorer = StyleScorer(device)
    metrics = StyleMetrics(device, size=size)

    baseline_cfg = StyleConfig(steps=steps, size=size, content_weight=content_weight,
                               style_weight=style_weight, optimizer=optimizer)
    policy = EnhancementPolicy()
    candidates = policy.candidates(baseline_cfg)
    print(f"{len(candidates)} candidates x {len(DEV_PAIRS)} dev pairs, "
          f"screen={screen_steps} full={steps} at {size}px")

    pairs_out = []
    for stem, style_file in DEV_PAIRS:
        content = Image.open(_dev_path(stem)).convert("RGB")
        style = Image.open(STYLES / style_file).convert("RGB")
        content_t = load_tensor(content, size, device)
        style_t = load_tensor(style, size, device)

        ref = transfer.run(content_t, style_t, baseline_cfg.replace(steps=screen_steps))
        ref_content = max(content_distance(transfer, ref["image"], content_t,
                                           baseline_cfg.content_layer), 1e-8)

        rows = []
        full_images: dict[str, Image.Image] = {}
        for name, cand in candidates:
            screen = transfer.run(content_t, style_t, cand.replace(steps=screen_steps))
            screen_img = to_pil(screen["image"])
            screen_prob = scorer.score(screen_img, style_file)["target_prob"]
            screen_cd = content_distance(transfer, screen["image"], content_t,
                                         baseline_cfg.content_layer) / ref_content

            full = transfer.run(content_t, style_t, cand)
            full_img = to_pil(full["image"])
            full_prob = scorer.score(full_img, style_file)["target_prob"]
            full_cd = content_distance(transfer, full["image"], content_t,
                                       baseline_cfg.content_layer) / ref_content
            m = metrics.evaluate(full_img, content, style)
            full_images[name] = full_img

            rows.append({"candidate": name, "style_weight": cand.style_weight,
                         "screen_target_prob": screen_prob, "screen_content_norm": screen_cd,
                         "full_target_prob": full_prob, "full_content_norm": full_cd,
                         **m})
            print(f"  {stem:14s} {name:12s} screen p={screen_prob:.4f} cd={screen_cd:.3f} | "
                  f"full p={full_prob:.4f} cd={full_cd:.3f} "
                  f"clip_c={m['clip_content_sim']:.3f} clip_s={m['clip_style_sim']:.3f}")
        _candidate_sheet(stem, style_file, content, style, full_images,
                         [n for n, _ in candidates])
        pairs_out.append({"content": stem, "style": style_file, "candidates": rows})

    # ---------------- 2. does screening predict the full run? ----------------
    screening = {}
    for lam in LAMBDA_GRID:
        rhos = []
        agree = 0
        for pair in pairs_out:
            s = [np.log(max(r["screen_target_prob"], 1e-9)) - lam * r["screen_content_norm"]
                 for r in pair["candidates"]]
            f = [np.log(max(r["full_target_prob"], 1e-9)) - lam * r["full_content_norm"]
                 for r in pair["candidates"]]
            rhos.append(spearman(s, f))
            agree += int(int(np.argmax(s)) == int(np.argmax(f)))
        screening[f"{lam}"] = {
            "mean_spearman_screen_vs_full": float(np.mean(rhos)),
            "min_spearman": float(np.min(rhos)),
            "top1_agreement": agree / len(pairs_out),
        }
        print(f"lambda={lam:<5} screen/full rank rho={np.mean(rhos):+.3f} "
              f"top-1 agreement {agree}/{len(pairs_out)}")

    # ---------------- 1. choose lambda on criteria outside the objective ----------------
    data = {
        "setup": {
            "dev_pairs": DEV_PAIRS, "size": size, "full_steps": steps,
            "screen_steps": screen_steps, "optimizer": optimizer,
            "baseline_style_weight": style_weight, "baseline_content_weight": content_weight,
            "candidates": [n for n, _ in candidates],
            "lambda_grid": list(LAMBDA_GRID),
            "note": "lambda is selected with CLIP similarities and a reference pick of the best "
                    "candidate, neither of which is part of the search objective, so the "
                    "choice is not circular",
            "candidate_sheets": str(SHEETS.relative_to(ROOT)),
        },
        "screening_validity": screening,
        "pairs": pairs_out,
    }
    data.update(select_lambda(data))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=2))
    _report(data)


def _report(data: dict) -> None:
    print()
    for lam, v in data["lambda_selection"].items():
        agree = v["reference_agreement"]
        print(f"lambda={lam:<5} Δclip_content={v['delta_clip_content_vs_baseline']:+.4f} "
              f"Δclip_style={v['delta_clip_style_vs_baseline']:+.4f} "
              f"non-baseline picks {v['non_baseline_picks']}/{len(v['picks'])}"
              + (f" reference agreement {agree:.0%}" if agree is not None else ""))
    chosen = str(data["chosen_lambda"])
    print(f"\nCHOSEN lambda = {data['chosen_lambda']:g}")
    print(f"  rule: {data['selection_rule']}")
    if chosen in data["screening_validity"]:
        s = data["screening_validity"][chosen]
        print(f"  screening validity: rank rho "
              f"{s['mean_spearman_screen_vs_full']:+.3f}, top-1 agreement "
              f"{s['top1_agreement']:.0%}")
    print(f"  candidate sheets for the reference pick: {SHEETS}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="render", choices=["render", "select"],
                    help="'render' paints every candidate; 'select' only redoes the "
                         "lambda choice from the saved results, e.g. after adding "
                         "reports/human_candidate_picks.json")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--screen-steps", type=int, default=100)
    ap.add_argument("--style-weight", type=float)
    ap.add_argument("--content-weight", type=float, default=1.0)
    ap.add_argument("--optimizer", default="adam")
    ap.add_argument("--force", action="store_true",
                    help="overwrite reports/enhance_tuning.json (a frozen file) if it exists")
    args = ap.parse_args()
    if args.mode == "select":
        _refuse_to_overwrite(args.force)
        blob = json.loads(OUT.read_text())
        blob.update(select_lambda(blob))
        OUT.write_text(json.dumps(blob, indent=2))
        _report(blob)
    else:
        if args.style_weight is None:
            ap.error("--style-weight is required for 'render'")
        main(steps=args.steps, size=args.size, screen_steps=args.screen_steps,
             style_weight=args.style_weight, content_weight=args.content_weight,
             optimizer=args.optimizer, force=args.force)
