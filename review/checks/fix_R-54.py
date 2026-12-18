"""Check for R-54: the five unsourced Part 2 sentences in §2.1–2.5 are reworded to what we can support.

Renders Part 2 of the report in memory (nothing is written, nothing is printed but PASS/FAIL) and
reads §2.1–2.5 only. The two §2.8 items of the entry (border colours, 'costs nothing') are not
part of this fix.

    python3 review/checks/fix_R-54.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import build_report as br  # noqa: E402

ok = True


def check(cond, what):
    global ok
    print(("PASS  " if cond else "FAIL  ") + what)
    ok &= bool(cond)


doc = br.Doc()
br.part2(doc)
text = "\n".join(doc.parts)
sec = " ".join(text[text.index("2.1 Implementation"):text.index("2.5 Final evaluation")].split())

items = [  # (old unsourced wording, new wording)
    ("which gives slightly smoother results", "which Gatys et al. report gives slightly more pleasing results"),
    ("found by a unit test after the policy was frozen",
     "noticed after the policy was frozen and recorded in `tests/run_tests.py`"),
]
# cut 18 Dec: not required by the brief (May): three of the five sentences went when the "two things
# that did not work" section was shortened; neither the old nor the new wording is in the report
gone = [
    ("The reason is mechanical: a larger style weight converges more slowly",
     "A likely reason is that a larger style weight converges more slowly"),
    ("which costs about the same", "which costs a similar number of pixel-steps (we did not time it)"),
    ("because SSIM is comparable across images", "We expected SSIM to be comparable across images"),
]
for old, new in items:
    check(old not in sec and new in sec, f"'{old}' -> '{new}'")
for old, new in gone:
    check(old not in sec and new not in sec, f"cut: '{new}'")
check("no per-step loss curves were saved" not in sec, "cut: the per-step curves remark")
check("profiles differ in total weight" in (ROOT / "tests/run_tests.py").read_text(),
      "tests/run_tests.py does record the profile-total confound")

print("\nR-54:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
