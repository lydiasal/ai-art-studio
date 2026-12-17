"""Check for R-43: the baseline and the fallback paint without the style classifier.

Run with the course Python (it needs torch and torchvision's VGG-19 weights):

    python review/checks/fix_R-43.py

The repo is copied to a temporary folder WITHOUT any .pt file (so there is no
style classifier and no other project weight), and `generate` runs there with a
tiny budget (4 steps, 64 px) on the development photo
`materials/content/dev_vineyard.jpg`. The report is built in another temporary
copy and the Part 4 table is searched for the new text. Nothing is written to the repo.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FAILS: list[str] = []


def check(ok: bool, what: str, got: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {what}" + (f"\n      got: {got}" if not ok and got else ""))
    if not ok:
        FAILS.append(what)


def copy_repo(dest: Path) -> Path:
    ignore = shutil.ignore_patterns(".git", "review", "data", "*.pt", "__pycache__", "outputs")
    shutil.copytree(REPO, dest, ignore=ignore)
    return dest


def engine_part(root: Path) -> None:
    from PIL import Image

    sys.path.insert(0, str(root / "student"))
    sys.path.insert(0, str(root))
    from engine import ArtEngine  # noqa: E402

    eng = ArtEngine()
    check(not (root / "student" / "checkpoints" / "style_classifier.pt").exists(),
          "the copy has no style classifier")
    content = Image.open(root / "materials" / "content" / "dev_vineyard.jpg")
    item = eng.style_by_file["vangogh-bedroom.jpg"]
    style = Image.open(item["path"])
    tiny = dict(steps=4, size=64)

    cases = [("baseline", dict(mode="baseline", style_name=item["title"]), "baseline"),
             ("enhanced, gallery painting (classifier missing)",
              dict(mode="enhanced", style_name=item["title"]), "baseline_fallback"),
             ("enhanced, unknown painting", dict(mode="enhanced", style_name="Not A Real Painting"),
              "baseline_fallback")]
    for label, kw, want in cases:
        try:
            out = eng.generate(content, style, **tiny, **kw)
        except Exception as exc:  # noqa: BLE001
            check(False, f"{label}: returns a picture", f"{type(exc).__name__}: {exc}")
            continue
        ok = out["mode"] == want and isinstance(out["image"], Image.Image) and out["candidate"] == "baseline"
        if want == "baseline_fallback":
            ok = ok and bool(out["fallback_reason"])
        check(ok, f"{label}: returns a picture, mode {want}",
              str({k: out.get(k) for k in ("mode", "candidate", "fallback_reason")}))
    check(eng._scorer is None, "the style classifier was never loaded")


def report_part(root: Path) -> None:
    proc = subprocess.run([sys.executable, "-m", "src.build_report"], cwd=root,
                          capture_output=True, text=True)
    md = root / "reports" / "REPORT.md"
    if proc.returncode != 0 or not md.is_file():
        check(False, "report builds", proc.stderr[-800:])
        return
    text = md.read_text()
    check("the screen always gets a picture" not in text and "always gets a picture" not in text,
          "report no longer says the screen always gets a picture")
    check("if the search fails (for example, the painting is not one the classifier knows, or the "
          "classifier cannot be loaded) it paints the frozen baseline instead and sets "
          "`fallback_reason`; only if that also fails does the app show the error" in text,
          "Part 4 table has the new fallback text")


def main() -> int:
    with tempfile.TemporaryDirectory() as t:
        engine_part(copy_repo(Path(t) / "engine_copy"))
        report_part(copy_repo(Path(t) / "report_copy"))
    print(f"\n{'FAIL' if FAILS else 'PASS'}: R-43 ({len(FAILS)} failing)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
