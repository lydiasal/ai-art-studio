"""Check for R-41: §2.6's description of the metrics protocol matches the saved results' structure.

BLINDING: this check reads only the key names of reports/eval20_results.json and whether each
metric has a sign test, never a value. It renders Part 2 in memory (nothing is written) and
reads only two protocol paragraphs of §2.6 (the "Metrics." paragraph and the one after the
table). It prints nothing but PASS/FAIL lines.

    python3 review/checks/fix_R-41.py
"""
import json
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


summary = json.loads((ROOT / "reports/eval20_results.json").read_text())["summary"]
tested = [k for k, v in summary.items() if v.get("sign_test")]
untested = [k for k in summary if k not in tested and k != "seconds"]
words = "zero one two three four five six seven eight nine ten".split()

doc = br.Doc()
br.part2(doc)
parts = [" ".join(p.split()) for p in doc.parts]
metrics_par = next((p for p in parts if p.startswith("**Metrics.** The two quantities")), "")
after_table = next((p for p in parts if p.startswith('"Better on" counts')), "")

check(f"seven metrics and {words[len(tested)]} significance tests" in metrics_par and len(tested) == 6,
      "'seven metrics and six significance tests' (six sign_test entries)")
check("seven significance tests" not in metrics_par, "old 'seven significance tests' gone")
check("nominated in advance" not in metrics_par and "Two are treated as primary" in metrics_par,
      "'nominated in advance' left out (needs the team, T9)")
check(untested[-4:] == ["tv_ratio", "content_loss", "style_loss", "search_objective_target_prob"],
      "the last four table rows are tv_ratio, the two losses and the target probability, none with a sign test")
check("The last four rows are the artefact ratio, the style-transfer loop's own two losses, and the classifier "
      "probability the search maximises" in after_table, "skeptic's wording for the last four rows")
check("objective terms and the cost" not in after_table, "old 'objective terms and the cost' gone")
check("ssim_content" in tested and "SSIM, the search's other term, has a sign test" in after_table,
      "text explains why the SSIM row still has a win count")

print("\nR-41:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
