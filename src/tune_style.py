"""Part 2 step 3 — tune the style-transfer baseline by visual inspection.

The assignment is explicit that the baseline is chosen by *looking* at the
generated images, not by optimising a number. This script therefore does only
two things:

  1. `grid`   paints a fixed development set of content/style pairs across a
              range of style weights (and optionally optimisers / content
              layers), saves every image plus a per-pair comparison strip, and
              records the losses and the outside-objective metrics next to each
              image so the written discussion can refer to numbers;
  2. `freeze` writes the chosen configuration to
              student/checkpoints/style_policy.json as the single shared baseline.

The development content photos come from data/dev_content (Places365), never
from the 20 personal evaluation photos.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from src.device import pick_device, seed_everything
from src.nst import DEFAULT_STYLE_LAYERS, StyleConfig, StyleTransfer

ROOT = Path(__file__).resolve().parent.parent
DEV_CONTENT = ROOT / "data" / "dev_content"
STYLES = ROOT / "materials" / "styles"
FIG = ROOT / "reports" / "figures" / "style_grid"
RESULT = ROOT / "reports" / "style_baseline_grid.json"

# Fixed development pairs: different subjects crossed with different paintings.
DEV_PAIRS: list[tuple[str, str]] = [
    ("dev_vineyard", "vangogh-poets-garden.jpg"),
    ("dev_river", "vangogh-fishing-in-spring.jpg"),
    ("dev_beach", "cross-beach-at-cabasson.jpg"),
    ("dev_church", "cezanne-bay-of-marseille.jpg"),
    ("dev_alley", "vangogh-bedroom.jpg"),
    ("dev_florist", "redon-still-life-with-flowers.jpg"),
]

STYLE_WEIGHTS: tuple[float, ...] = (1e4, 1e5, 1e6, 1e7, 1e8)


def _dev_path(stem: str) -> Path:
    for ext in (".jpg", ".jpeg", ".png"):
        p = DEV_CONTENT / f"{stem}{ext}"
        if p.is_file():
            return p
    raise FileNotFoundError(f"development content photo {stem} not found in {DEV_CONTENT}; "
                            f"run `python -m src.build_dev_content` first")


def _strip(images: list[tuple[str, Image.Image]], out: Path, cell: int = 300) -> None:
    """One labelled comparison strip per pair, which is what gets inspected."""
    sheet = Image.new("RGB", (cell * len(images), cell + 24), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for i, (label, img) in enumerate(images):
        thumb = img.copy()
        thumb.thumbnail((cell - 8, cell - 8))
        sheet.paste(thumb, (i * cell + (cell - thumb.width) // 2,
                            (cell - thumb.height) // 2))
        draw.text((i * cell + 6, cell + 6), label, fill=(0, 0, 0))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=92)


def grid(size: int, steps: int, optimizer: str, with_metrics: bool) -> None:
    seed_everything(1337)
    device = pick_device()
    transfer = StyleTransfer(device)
    metrics = None
    if with_metrics:
        from src.metrics_style import StyleMetrics

        metrics = StyleMetrics(device, size=size)

    FIG.mkdir(parents=True, exist_ok=True)
    records = []
    for stem, style_file in DEV_PAIRS:
        content = Image.open(_dev_path(stem)).convert("RGB")
        style = Image.open(STYLES / style_file).convert("RGB")
        strip: list[tuple[str, Image.Image]] = [("content", content), ("style", style)]
        for sw in STYLE_WEIGHTS:
            cfg = StyleConfig(steps=steps, size=size, content_weight=1.0, style_weight=sw,
                              optimizer=optimizer,
                              style_layer_weights={n: 1.0 for n in DEFAULT_STYLE_LAYERS})
            out = transfer.paint(content, style, cfg)
            name = f"{stem}__{Path(style_file).stem}__sw{sw:g}_{optimizer}"
            out["image"].save(FIG / f"{name}.png")
            row = {"content": stem, "style": style_file, "style_weight": sw,
                   "optimizer": optimizer, "steps": steps, "size": size,
                   "content_loss": out["content_loss"], "style_loss": out["style_loss"],
                   "seconds": out["seconds"], "image": f"{name}.png"}
            if metrics is not None:
                row.update(metrics.evaluate(out["image"], content, style))
            records.append(row)
            strip.append((f"sw={sw:g}", out["image"]))
            print(f"{stem:16s} {Path(style_file).stem:28s} sw={sw:<8g} "
                  f"c={out['content_loss']:.4g} s={out['style_loss']:.4g} "
                  f"{out['seconds']:.1f}s"
                  + (f" clip_c={row['clip_content_sim']:.3f} clip_s={row['clip_style_sim']:.3f}"
                     if metrics is not None else ""))
        _strip(strip, FIG / f"strip_{stem}__{Path(style_file).stem}_{optimizer}.jpg")

    RESULT.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(RESULT.read_text()) if RESULT.is_file() else {"runs": []}
    existing["runs"].extend(records)
    existing["dev_pairs"] = DEV_PAIRS
    existing["style_weights"] = list(STYLE_WEIGHTS)
    RESULT.write_text(json.dumps(existing, indent=2))
    print(f"\nwrote {len(records)} renders to {FIG} and appended to {RESULT}")


def remetrics(size: int) -> None:
    """Recompute the outside-objective metrics for images already rendered.

    Useful when the metric code changes: the renders are the expensive part, so
    they are reused instead of being painted again.
    """
    from src.metrics_style import StyleMetrics

    if not RESULT.is_file():
        raise SystemExit(f"no grid results at {RESULT}; run `grid` first")
    data = json.loads(RESULT.read_text())
    device = pick_device()
    metrics = StyleMetrics(device, size=size)
    cache: dict[str, Image.Image] = {}
    for row in data["runs"]:
        path = FIG / row["image"]
        if not path.is_file():
            continue
        content = cache.setdefault(row["content"],
                                   Image.open(_dev_path(row["content"])).convert("RGB"))
        style = cache.setdefault(row["style"],
                                 Image.open(STYLES / row["style"]).convert("RGB"))
        with Image.open(path) as out:
            row.update(metrics.evaluate(out.convert("RGB"), content, style))
        print(f"  {row['image']:58s} clip_c={row['clip_content_sim']:.3f} "
              f"ssim={row['ssim_content']:.3f} clip_s={row['clip_style_sim']:.3f}")
    data["metrics_recomputed"] = True
    RESULT.write_text(json.dumps(data, indent=2))
    print(f"updated metrics for {len(data['runs'])} renders in {RESULT}")


def freeze(args: argparse.Namespace) -> None:
    from src.enhance import EnhancementPolicy, StylePolicy

    baseline = StyleConfig(
        steps=args.steps, size=args.size,
        content_weight=args.content_weight, style_weight=args.style_weight,
        content_layer=args.content_layer,
        style_layer_weights={n: 1.0 for n in DEFAULT_STYLE_LAYERS},
        optimizer=args.optimizer, lr=args.lr, init=args.init, avg_pool=True, seed=1337,
    )
    policy = StylePolicy(
        baseline=baseline,
        enhancement=EnhancementPolicy(mu_ssim=args.mu_ssim),
        notes={
            "baseline_selection": "chosen by visual inspection of the development-set "
                                  "comparison strips in reports/figures/style_grid/",
            "development_content": "data/dev_content (Places365 validation photographs)",
            "frozen_before_evaluation": True,
            "evaluation_content": "eval/content20 — the 20 personal photos, never used for "
                                  "tuning, classifier training or method development",
        },
    )
    policy.save()
    print(json.dumps(json.loads((ROOT / 'student' / 'checkpoints' / 'style_policy.json').read_text()),
                     indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("remetrics", help="recompute metrics for renders already on disk")
    r.add_argument("--size", type=int, default=384)

    g = sub.add_parser("grid", help="render the visual-inspection grid")
    g.add_argument("--size", type=int, default=384)
    g.add_argument("--steps", type=int, default=300)
    g.add_argument("--optimizer", default="adam", choices=["lbfgs", "adam"])
    g.add_argument("--metrics", action="store_true")

    f = sub.add_parser("freeze", help="write the chosen baseline to style_policy.json")
    f.add_argument("--steps", type=int, required=True)
    f.add_argument("--size", type=int, required=True)
    f.add_argument("--content-weight", type=float, default=1.0)
    f.add_argument("--style-weight", type=float, required=True)
    f.add_argument("--content-layer", default="conv4_2")
    f.add_argument("--optimizer", default="adam")
    f.add_argument("--lr", type=float, default=None)
    f.add_argument("--init", default="content")
    f.add_argument("--mu-ssim", type=float, default=16.0)

    args = ap.parse_args()
    if args.cmd == "grid":
        grid(args.size, args.steps, args.optimizer, args.metrics)
    elif args.cmd == "remetrics":
        remetrics(args.size)
    else:
        freeze(args)


if __name__ == "__main__":
    main()
