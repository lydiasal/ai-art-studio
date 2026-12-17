"""Check for R-55: §2.5 says the screening tests used the first objective, not the final SSIM one.

Renders Part 2 of the report in memory (nothing is written, nothing is printed but PASS/FAIL)
and reads §2.5 only. Also confirms from the code that screening ranks with the first objective.

    python3 review/checks/fix_R-55.py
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


vs = (ROOT / "src/validate_screening.py").read_text()
check("ssim" not in vs.lower(), "validate_screening.py has no SSIM term (it ranks with the first objective)")

doc = br.Doc()
br.part2(doc)
text = "\n".join(doc.parts)
sec = text[text.index("2.5 Two things that did not work"):text.index("2.6 Final evaluation")]
check("None of the three cheap schemes picks the full run's winner reliably (measured with the first "
      "objective; we did not repeat it for the final SSIM objective)" in sec,
      "§2.5 says the screening result was measured with the first objective only")

print("\nR-55:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
