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
# 18 Dec: section renumbered to §2.4 and shortened (May); the caveat stays, in its shorter form
sec = text[text.index("2.4 Two things that did not work"):text.index("2.5 Final evaluation")]
check("This was measured with the first objective; we did not repeat it for the final SSIM objective." in sec,
      "§2.4 says the screening result was measured with the first objective only")

import json
sv = json.loads((ROOT / "reports/screening_validation.json").read_text())["schemes"]
a = [f"{sv[k]['mean_top1_agreement'] * 100:.0f}%" for k in
     ("short_run_100steps_at_384px", "full_run_300steps_at_192px", "full_run_300steps_at_256px")]
n_lam = len(sv["short_run_100steps_at_384px"]["per_lambda"])
check(f"the full run's winner only {a[0]} of the time (mean over {n_lam} values of λ" in sec
      and f"{a[1]} at 192 px and {a[2]} at 256 px" in sec, f"winner agreement {', '.join(a)}, from the JSON")
check(sec.count("| --- |") == 0 and sec.count("![") == 1, "shortened: no table, one figure")

print("\nR-55:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
