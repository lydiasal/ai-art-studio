"""Part 2 final evaluation — the 20 personal content photos, run exactly once.

Everything is frozen before this script runs: the manually tuned baseline, the
style classifier, and the enhancement procedure. The only thing that varies per
image is what the enhancement decides automatically, which was defined during
development on data/dev_content.

Both methods are run on the same content/style pairs at the same resolution and
the same step count, and the extra computation of the enhancement is recorded.
Quality is reported with metrics that sit outside the search objective (see
src/metrics_style.py), never with the classifier score, which is logged only as
"the search objective".

Outputs
  reports/eval20_results.json              per-pair metrics, timings, search traces
  reports/figures/eval20/pair_XX.jpg       content | style | baseline | enhanced
  reports/figures/eval20/appendix_*.jpg    the visual appendix sheets
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.device import describe, pick_device, seed_everything
from src.enhance import Enhancer, StylePolicy
from src.metrics_style import METRIC_BETTER, METRIC_DIRECTION, StyleMetrics
from src.nst import StyleTransfer
from src.style_classifier import StyleScorer

ROOT = Path(__file__).resolve().parent.parent
EVAL20 = ROOT / "eval" / "content20"
STYLES = ROOT / "materials" / "styles"
FIG = ROOT / "reports" / "figures" / "eval20"
RESULT = ROOT / "reports" / "eval20_results.json"
PAIRS_DIR = ROOT / "reports" / "eval20_pairs"

# The content -> painting assignment, fixed before the run. 18 different
# paintings are used, which satisfies "at least 5 different style paintings",
# and each subject family is paired with paintings of a related subject so the
# comparison is not dominated by absurd pairings.
ASSIGNMENT: dict[str, str] = {
    "content_01": "vangogh-moulin-de-blute-fin.jpg",             # car on a street
    "content_02": "cross-beach-at-cabasson.jpg",                 # sunset
    "content_03": "redon-still-life-with-flowers.jpg",           # flowers in bottles
    "content_04": "seurat-grande-jatte.jpg",                     # person at a vineyard
    "content_05": "vangogh-la-berceuse.jpg",                     # parrot on an arm
    "content_06": "vangogh-self-portrait-1887.jpg",              # dog close up
    "content_07": "vangogh-fishing-in-spring.jpg",               # rocky stream
    "content_08": "lautrec-at-the-moulin-rouge.jpg",             # cafe at night
    "content_09": "signac-les-andelys.jpg",                      # Paris street
    "content_10": "vangogh-self-portrait-1887.jpg",              # cat close up
    "content_11": "cezanne-basket-of-apples.jpg",                # melon on a board
    "content_12": "cezanne-vase-of-tulips.jpg",                  # cookies
    "content_13": "vuillard-window-overlooking-the-woods.jpg",   # forest
    "content_14": "lautrec-moulin-de-la-galette.jpg",            # grill chef
    "content_15": "vangogh-bedroom.jpg",                         # museum interior
    "content_16": "vangogh-drinkers.jpg",                        # tour group
    "content_17": "seurat-bathers-study.jpg",                    # people in the sea
    "content_18": "vangogh-moulin-de-blute-fin.jpg",             # van on a street
    "content_19": "cezanne-bay-of-marseille.jpg",                # clouds
    "content_20": "vangogh-poets-garden.jpg",                    # dog on a bench
}


def _content_paths() -> list[Path]:
    return sorted(p for p in EVAL20.glob("content_*")
                  if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


def _label_strip(items: list[tuple[str, Image.Image]], cell: int = 360) -> Image.Image:
    sheet = Image.new("RGB", (cell * len(items), cell + 26), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for i, (label, img) in enumerate(items):
        thumb = img.copy()
        thumb.thumbnail((cell - 8, cell - 8))
        sheet.paste(thumb, (i * cell + (cell - thumb.width) // 2, (cell - thumb.height) // 2))
        draw.text((i * cell + 6, cell + 7), label, fill=(0, 0, 0))
    return sheet


def _sign_test(diffs: list[float]) -> dict[str, float]:
    """Two-sided sign test on paired differences; ties dropped."""
    pos = sum(1 for d in diffs if d > 0)
    neg = sum(1 for d in diffs if d < 0)
    n = pos + neg
    if n == 0:
        return {"n": 0, "wins": 0, "losses": 0, "p_value": 1.0}
    try:
        from scipy.stats import binomtest

        p = float(binomtest(max(pos, neg), n=n, p=0.5, alternative="two-sided").pvalue)
    except Exception:  # noqa: BLE001
        from math import comb

        k = max(pos, neg)
        p = float(min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2**n))
    return {"n": n, "wins": pos, "losses": neg, "p_value": p}


def main(limit: int | None = None, force: bool = False,
         remetrics: bool = False) -> None:
    seed_everything(1337)
    device = pick_device()
    policy = StylePolicy.load()
    transfer = StyleTransfer(device, avg_pool=policy.baseline.avg_pool)
    scorer = StyleScorer(device)
    enhancer = Enhancer(transfer, scorer, policy)
    metrics = StyleMetrics(device, size=policy.baseline.size)

    paths = _content_paths()
    if limit:
        paths = paths[:limit]
    assert len(set(ASSIGNMENT.values())) >= 5, "need at least 5 different style paintings"

    FIG.mkdir(parents=True, exist_ok=True)
    PAIRS_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    n_cached = 0
    t_all = time.time()

    for path in paths:
        stem = path.stem
        style_file = ASSIGNMENT[stem]

        # Each pair is written as soon as it is computed, so a failure in the
        # aggregation below cannot discard an hour and a half of painting.
        cached = PAIRS_DIR / f"{stem}.json"
        if cached.is_file() and remetrics:
            # Recompute only the metrics, from the images already on disk. Used when a
            # metric implementation is corrected: the paintings are the expensive part
            # and the frozen procedure that produced them has not changed.
            row = json.loads(cached.read_text())
            content = Image.open(path).convert("RGB")
            style = Image.open(STYLES / style_file).convert("RGB")
            for which in ("baseline", "enhanced"):
                img = Image.open(FIG / f"{stem}_{which}.png").convert("RGB")
                row[which].update(metrics.evaluate(img, content, style))
            cached.write_text(json.dumps(row, indent=2))
            rows.append(row)
            n_cached += 1
            print(f"{stem} × {Path(style_file).stem:28s} metrics recomputed from disk")
            continue
        if cached.is_file() and not force:
            row = json.loads(cached.read_text())
            if row.get("style") == style_file:
                rows.append(row)
                n_cached += 1
                print(f"{stem} × {Path(style_file).stem:28s} reusing cached result")
                continue
        content = Image.open(path).convert("RGB")
        style = Image.open(STYLES / style_file).convert("RGB")

        t0 = time.time()
        base = enhancer.baseline_paint(content, style)
        base_seconds = time.time() - t0

        t0 = time.time()
        enh = enhancer.enhance(content, style, style_file)
        enh_seconds = time.time() - t0

        base_metrics = metrics.evaluate(base["image"], content, style)
        enh_metrics = metrics.evaluate(enh["image"], content, style)
        base_scores = scorer.score(base["image"], style_file)

        base["image"].save(FIG / f"{stem}_baseline.png")
        enh["image"].save(FIG / f"{stem}_enhanced.png")
        _label_strip([
            ("content", content), (f"style: {Path(style_file).stem}", style),
            ("baseline", base["image"]), (f"enhanced ({enh['candidate']})", enh["image"]),
        ]).save(FIG / f"pair_{stem.split('_')[1]}.jpg", quality=92)

        row = {
            "content": stem, "style": style_file,
            "size": policy.baseline.size, "steps": policy.baseline.steps,
            "baseline": {**base_metrics, "seconds": base_seconds,
                         "content_loss": base["content_loss"], "style_loss": base["style_loss"],
                         "search_objective_target_prob": base_scores["target_prob"]},
            "enhanced": {**enh_metrics, "seconds": enh_seconds,
                         "content_loss": enh["content_loss"], "style_loss": enh["style_loss"],
                         "search_objective_target_prob": enh["target_prob"],
                         "candidate": enh["candidate"], "trials": enh["trials"],
                         "style_weight": enh["style_weight"]},
            "search_trace": enh["trace"],
        }
        cached.write_text(json.dumps(row, indent=2))
        rows.append(row)
        print(f"{stem} × {Path(style_file).stem:28s} cand={enh['candidate']:12s} "
              f"base {base_seconds:5.1f}s enh {enh_seconds:6.1f}s "
              f"clip_c {base_metrics['clip_content_sim']:.3f}->{enh_metrics['clip_content_sim']:.3f} "
              f"clip_s {base_metrics['clip_style_sim']:.3f}->{enh_metrics['clip_style_sim']:.3f}")

    # ---------------- aggregate ----------------
    metric_names = [k for k in rows[0]["baseline"] if isinstance(rows[0]["baseline"][k], float)]
    summary = {}
    for name in metric_names:
        b = [r["baseline"][name] for r in rows]
        e = [r["enhanced"][name] for r in rows]
        diffs = [ei - bi for bi, ei in zip(b, e)]
        # A raw difference is not a win: half of these metrics are lower-is-better.
        better = METRIC_BETTER.get(name, 0)
        signed = [d * better for d in diffs] if better else []
        summary[name] = {
            "baseline_mean": float(np.mean(b)), "baseline_std": float(np.std(b, ddof=1)),
            "enhanced_mean": float(np.mean(e)), "enhanced_std": float(np.std(e, ddof=1)),
            "mean_difference": float(np.mean(diffs)),
            "better_when": {1: "higher", -1: "lower", 0: "not a quality metric"}[better],
            "direction": METRIC_DIRECTION.get(name, ""),
            "sign_test": _sign_test(signed) if better else None,
            "improved_on_n_images": (sum(1 for s in signed if s > 0) if better else None),
        }

    candidates = {}
    for r in rows:
        candidates[r["enhanced"]["candidate"]] = candidates.get(r["enhanced"]["candidate"], 0) + 1

    compute = {
        "baseline_seconds_total": sum(r["baseline"]["seconds"] for r in rows),
        "enhanced_seconds_total": sum(r["enhanced"]["seconds"] for r in rows),
        "baseline_seconds_mean": float(np.mean([r["baseline"]["seconds"] for r in rows])),
        "enhanced_seconds_mean": float(np.mean([r["enhanced"]["seconds"] for r in rows])),
        "extra_cost_factor": float(np.mean([r["enhanced"]["seconds"] for r in rows])
                                   / max(1e-9, np.mean([r["baseline"]["seconds"] for r in rows]))),
        "screening": "none; every candidate is painted at the full settings",
        "candidates_per_image": len(policy.enhancement.candidates(policy.baseline)),
        "final_steps": policy.baseline.steps,
        "device": describe(device),
        "machine": f"{platform.system()} {platform.machine()}",
        # The painting cost summed over all pairs. This is the honest total even when
        # the run resumed from cached pairs, which the wall clock of this process is
        # not — an earlier version reported the wall clock and printed "0 minutes"
        # after a resumed run.
        "total_compute_minutes": sum(r["baseline"]["seconds"] + r["enhanced"]["seconds"]
                                     for r in rows) / 60,
        "this_process_wall_clock_minutes": (time.time() - t_all) / 60,
        "pairs_reused_from_cache": n_cached,
    }

    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps({
        "protocol": {
            "content_images": [p.name for p in paths],
            "n_content": len(paths),
            "distinct_paintings": sorted(set(ASSIGNMENT[p.stem] for p in paths)),
            "n_distinct_paintings": len(set(ASSIGNMENT[p.stem] for p in paths)),
            "same_resolution_both_methods": True,
            "frozen_policy": json.loads((ROOT / "student" / "checkpoints" / "style_policy.json").read_text()),
            "note": "the classifier probability is the search objective and is NOT used as "
                    "evidence of quality; see summary metrics for the independent measures",
        },
        "compute": compute,
        "summary": summary,
        "chosen_candidate_counts": candidates,
        "pairs": rows,
    }, indent=2))

    # ---------------- visual appendix ----------------
    per_sheet = 5
    for start in range(0, len(rows), per_sheet):
        chunk = rows[start:start + per_sheet]
        strips = [Image.open(FIG / f"pair_{r['content'].split('_')[1]}.jpg") for r in chunk]
        width = max(s.width for s in strips)
        sheet = Image.new("RGB", (width, sum(s.height for s in strips)), (255, 255, 255))
        y = 0
        for s in strips:
            sheet.paste(s, (0, y))
            y += s.height
        sheet.save(FIG / f"appendix_{start // per_sheet + 1}.jpg", quality=90)

    print(f"\n=== summary ({len(rows)} pairs, paired sign test on the metric's own "
          f"direction) ===")
    for name, row in summary.items():
        st = row["sign_test"]
        tail = (f"better-on {row['improved_on_n_images']}/{len(rows)} "
                f"(sign test {st['wins']}/{st['n']}, p={st['p_value']:.4f})"
                if st else f"[{row['better_when']}]")
        print(f"  {name:28s} {row['baseline_mean']:+.4f} -> {row['enhanced_mean']:+.4f} "
              f"(Δ {row['mean_difference']:+.4f}) {tail}")
    print(f"\ncompute: baseline {compute['baseline_seconds_mean']:.1f}s/image, "
          f"enhanced {compute['enhanced_seconds_mean']:.1f}s/image "
          f"({compute['extra_cost_factor']:.1f}x)")
    print(f"chosen candidates: {candidates}")
    print(f"wrote {RESULT} and figures in {FIG}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only for smoke tests; the real run uses all 20")
    ap.add_argument("--force", action="store_true", help="repaint pairs even if cached")
    ap.add_argument("--remetrics", action="store_true",
                    help="recompute metrics from the saved images without repainting")
    main(**vars(ap.parse_args()))
