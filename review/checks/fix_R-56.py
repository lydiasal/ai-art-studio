"""Check for R-56: a unit test asserts that the VGG used for style transfer is in eval mode.

Run with the course Python (it needs torch and torchvision's VGG-19 weights):

    python review/checks/fix_R-56.py

Runs `backbone_is_frozen_but_pixels_receive_gradient` from tests/run_tests.py
twice, in a subprocess with the repo on sys.path (nothing is written):
  1. as it is: it must pass (src/nst.py calls .eval());
  2. with VGGFeatures patched IN MEMORY to switch its layers back to training
     mode after building: the test must now FAIL on the eval-mode assertion.
src/nst.py itself is never edited.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NAME = "backbone_is_frozen_but_pixels_receive_gradient"
RUNNER = r"""
import importlib.util, sys
root, patch = sys.argv[1], sys.argv[2] == "patch"
spec = importlib.util.spec_from_file_location("run_tests", root + "/tests/run_tests.py")
rt = importlib.util.module_from_spec(spec); spec.loader.exec_module(rt)
if patch:
    import src.nst as nst
    orig = nst.VGGFeatures.__init__
    def init(self, *a, **k):
        orig(self, *a, **k)
        self.features.train()
    nst.VGGFeatures.__init__ = init
fn = {n: f for _, n, f in rt.TESTS}[sys.argv[3]]
try:
    fn(); print("RESULT ok")
except AssertionError as exc:
    print(f"RESULT FAIL {exc}")
"""
FAILS: list[str] = []


def check(ok: bool, what: str, got: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {what}" + (f"\n      got: {got}" if not ok and got else ""))
    if not ok:
        FAILS.append(what)


def run(patch: bool) -> str:
    proc = subprocess.run([sys.executable, "-B", "-c", RUNNER, str(REPO), "patch" if patch else "plain", NAME],
                          cwd=REPO, capture_output=True, text=True)
    lines = [l for l in proc.stdout.splitlines() if l.startswith("RESULT")]
    return lines[-1][7:] if lines else "no result: " + proc.stderr[-400:]


def main() -> int:
    plain = run(False)
    check(plain == "ok", "the test passes with the real VGGFeatures (eval mode)", plain)
    patched = run(True)
    check(patched == "FAIL VGG must be in eval mode",
          "the test FAILs when VGG is left in training mode", patched)
    print(f"\n{'FAIL' if FAILS else 'PASS'}: R-56 ({len(FAILS)} failing)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
