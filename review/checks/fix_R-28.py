"""Check for R-28: the engine's display lines match ood.json and the checkpoints.

Run with the course Python (it needs torch and the real weights):

    python review/checks/fix_R-28.py [--weights DIR]

DIR holds the real .pt files. Default: $ART_STUDIO_WEIGHTS, else `inputs/weights`
next to the main checkout. The repo is copied to a temporary folder (no .git,
review/, data/ or .pt files) and the weights are linked in there, so nothing is
written to the repo. Only `model_card()`, `analyze_subject` on the repo's
development photo `materials/content/dev_church.jpg`, and `match_style`'s text
(with a stub ranker and the real curator.pt metadata) run with the weights.
`generate` is called only in a second copy with NO weights, with the painting
code replaced by a stub, to check which time `packed()` reports. Nothing is painted.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
FAILS: list[str] = []


def check(ok: bool, what: str, got: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {what}" + (f"\n      got: {got}" if not ok and got else ""))
    if not ok:
        FAILS.append(what)


def default_weights() -> Path | None:
    if os.environ.get("ART_STUDIO_WEIGHTS"):
        return Path(os.environ["ART_STUDIO_WEIGHTS"])
    try:
        common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
        return Path(common).parent.parent / "inputs" / "weights"
    except Exception:  # noqa: BLE001
        return None


def copy_repo(dest: Path) -> Path:
    ignore = shutil.ignore_patterns(".git", "review", "data", "*.pt", "__pycache__", "outputs")
    shutil.copytree(REPO, dest, ignore=ignore)
    return dest


def load_engine(root: Path):
    for name in list(sys.modules):
        if name == "engine" or name == "src" or name.startswith("src."):
            del sys.modules[name]
    sys.path.insert(0, str(root / "student"))
    sys.path.insert(0, str(root))
    from engine import ArtEngine  # noqa: E402

    eng = ArtEngine()
    sys.path.remove(str(root / "student"))
    sys.path.remove(str(root))
    return eng


def static_smoke_test() -> None:
    src = (REPO / "tests" / "smoke_mps.py").read_text()
    check('"ViT-B-32"' not in src and "from src.curator import CLIP_MODEL, CLIP_PRETRAINED" in src,
          "smoke_mps.py builds the curator's CLIP model (CLIP_MODEL, CLIP_PRETRAINED)")


def with_weights(weights: Path, tmp: Path) -> None:
    import torch
    from PIL import Image

    root = copy_repo(tmp / "with_weights")
    for pt in sorted(weights.glob("*.pt")):
        (root / "student" / "checkpoints" / pt.name).symlink_to(pt)
    eng = load_engine(root)
    ood = json.loads((root / "student" / "checkpoints" / "ood.json").read_text())

    card = eng.model_card()
    subj, style, feat = card["subject"], card["style"], card["features"].get("B", "")
    check("MSP" not in subj and f"max breed logit < {ood['threshold']:.3f} ({ood['score_name']})" in subj,
          "Models tab names the max-logit score, not MSP", subj)
    trials = eng.style_policy["enhancement"]["trials"]
    base = eng.style_policy["baseline"]
    check(f"frozen procedure: {base['steps']} steps, {base['size']} px, {trials} trials; "
          "other sidebar values run an unevaluated variant" in style,
          "style line states the frozen procedure", style)
    check("on a split that overlaps the training crops, see report §2.3" in style and "val acc" in style,
          "style line's val acc carries the R-14 caveat (:241)", style)
    check("CLIP ViT-B-32-quickgelu (OpenAI weights)" in feat and "nDCG@5 on the held-out 'final' split" in feat
          and "nan" not in feat, "Feature B line names the CLIP model and the 'final' split", feat)

    res = eng.analyze_subject(Image.open(root / "materials" / "content" / "dev_church.jpg"))
    detail = res.get("detail", "")
    tpr = f"TPR {ood['tpr_at_threshold_on_validation']:.0%} on validation pets"
    fpr = f"FPR {ood['fpr_at_threshold_on_calibration_ood']:.0%} on the calibration non-pets (Places365 subset A)"
    check(res.get("rejected") is True, "dev_church.jpg is refused (so the detail line is shown)", str(res))
    check("nan" not in detail and tpr in detail and fpr in detail,
          "refused photo shows the real TPR and FPR from ood.json", detail)

    blob = torch.load(root / "student" / "checkpoints" / "curator.pt", map_location="cpu", weights_only=False)
    stub = SimpleNamespace(rank=lambda prompt, cfg, k=5: [])
    eng._curator = (stub, SimpleNamespace(name=blob["config"]["name"]))
    eng._curator_blob = blob
    method = eng.match_style("a dark gloomy nightclub")["method"]
    check("CLIP ViT-B-32-quickgelu (OpenAI weights)" in method and "nDCG@5 on the held-out 'final' split" in method
          and "nan" not in method, "match_style method line names the CLIP model and the 'final' split", method)


def without_weights(tmp: Path) -> None:
    """`packed()` timing, with every painting call replaced by a stub."""
    root = copy_repo(tmp / "no_weights")
    eng = load_engine(root)
    item = eng.styles[0]

    def one_paint(*_a, **_k):
        return {"image": "stub", "seconds": 36.0, "content_loss": 0.0, "style_loss": 0.0,
                "candidate": "baseline"}

    def search(*_a, **_k):
        return {"image": "stub", "seconds": 36.0, "search_seconds": 325.0, "content_loss": 0.0,
                "style_loss": 0.0, "candidate": "fine x1", "trials": 9, "target_prob": 0.5}

    eng._transfer = SimpleNamespace(paint=one_paint)
    eng._enhancer = SimpleNamespace(baseline_paint=one_paint, enhance=search)
    enh = eng.generate("content", "style", mode="enhanced", style_name=item["title"])
    check(enh["mode"] == "enhanced" and enh["seconds"] == 325.0 and enh.get("paint_seconds") == 36.0,
          "enhanced result: seconds = whole search, paint_seconds = one paint",
          str({k: enh.get(k) for k in ("mode", "seconds", "paint_seconds", "fallback_reason")}))
    bas = eng.generate("content", "style", mode="baseline", style_name=item["title"])
    check(bas["seconds"] == 36.0 and bas.get("paint_seconds") == 36.0,
          "baseline result: seconds = paint_seconds = the one paint",
          str({k: bas.get(k) for k in ("mode", "seconds", "paint_seconds")}))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=None)
    args = ap.parse_args()
    weights = args.weights or default_weights()
    static_smoke_test()
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        without_weights(tmp)
        if weights is None or not (weights / "analyzer_final.pt").is_file():
            check(False, "real weights found (pass --weights DIR)", str(weights))
        else:
            with_weights(weights, tmp)
    print(f"\n{'FAIL' if FAILS else 'PASS'}: R-28 ({len(FAILS)} failing)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
