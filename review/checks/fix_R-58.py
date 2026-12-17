"""Check for R-58: the engine passes curator.pt's fusion weights to `Curator`.

Run with the course Python (it needs torch):

    python review/checks/fix_R-58.py

The repo is copied to a temporary folder without any .pt file, and a MADE-UP
curator.pt is written there whose configuration uses the fusion ranker (the
submitted curator.pt does not). CLIP is replaced by a stub that returns fixed
random vectors, so nothing is downloaded and no real weight is read. Then
`match_style` must rank with the saved fusion weights instead of raising
"fusion weights were never fitted". A made-up file without fusion weights must
still load as before. Nothing is written to the repo.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
FAILS: list[str] = []


def check(ok: bool, what: str, got: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {what}" + (f"\n      got: {got}" if not ok and got else ""))
    if not ok:
        FAILS.append(what)


class StubClip:
    """Stands in for src.curator.Clip: deterministic random unit vectors, no model."""

    def __init__(self, device=None):
        self.gen = torch.Generator().manual_seed(0)

    def _vec(self, n: int) -> torch.Tensor:
        return torch.nn.functional.normalize(torch.randn(n, 8, generator=self.gen), dim=-1)

    def embed_images(self, paths):
        return self._vec(len(paths))

    def embed_texts(self, texts):
        return self._vec(len(texts))

    def embed_query(self, query, ensemble):
        return self._vec(1)


def engine_with(root: Path, blob: dict):
    ckpt = root / "student" / "checkpoints" / "curator.pt"
    torch.save(blob, ckpt)
    for name in list(sys.modules):
        if name == "engine" or name == "src" or name.startswith("src."):
            del sys.modules[name]
    sys.path.insert(0, str(root / "student"))
    sys.path.insert(0, str(root))
    from engine import ArtEngine  # noqa: E402
    import src.curator  # noqa: E402

    src.curator.Clip = StubClip
    eng = ArtEngine()
    sys.path.remove(str(root / "student"))
    sys.path.remove(str(root))
    return eng


def main() -> int:
    fusion = torch.tensor([0.1, 0.2, 0.3, 1.0])
    base_cfg = {"ensemble": True, "tag_weight": 0.0, "use_head": False, "name": "made_up"}
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / "copy"
        shutil.copytree(REPO, root, ignore=shutil.ignore_patterns(
            ".git", "review", "data", "*.pt", "__pycache__", "outputs"))

        eng = engine_with(root, {"head": None, "fusion": fusion,
                                 "config": {**base_cfg, "use_fusion": True}})
        try:
            out = eng.match_style("a dark gloomy nightclub", k=5)
            curator, cfg = eng.curator
            expected = curator.feature_matrix("a dark gloomy nightclub") @ fusion
            top = [curator.files[i] for i in torch.argsort(expected, descending=True)[:5].tolist()]
            check([r["file"] for r in out["ranked"]] == top,
                  "use_fusion config: match_style ranks with the saved fusion weights",
                  str([r["file"] for r in out["ranked"]]))
            check(curator.fusion is not None and torch.equal(curator.fusion.cpu(), fusion),
                  "the Curator holds the saved fusion weights")
        except Exception as exc:  # noqa: BLE001
            check(False, "use_fusion config: match_style ranks with the saved fusion weights",
                  f"{type(exc).__name__}: {exc}")

        for label, blob in (("fusion = None", {"head": None, "fusion": None}),
                            ("no fusion key", {"head": None})):
            eng = engine_with(root, {**blob, "config": {**base_cfg, "use_fusion": False}})
            try:
                out = eng.match_style("a dark gloomy nightclub", k=5)
                check(len(out["ranked"]) == 5 and eng.curator[0].fusion is None,
                      f"curator.pt with {label} still loads and ranks")
            except Exception as exc:  # noqa: BLE001
                check(False, f"curator.pt with {label} still loads and ranks", f"{type(exc).__name__}: {exc}")
    print(f"\n{'FAIL' if FAILS else 'PASS'}: R-58 ({len(FAILS)} failing)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
