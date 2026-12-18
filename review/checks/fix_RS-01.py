"""Check for RS-01: the introduction and §2.8 no longer say the enhancement "significantly
improves structural fidelity".

Recomputes the edge, content and colour sign tests and the corrected threshold (0.05 divided by
the number of sign tests) from reports/eval20_results.json, then builds the report in a
temporary copy of the repo (no .git, review/, *.pt or data/) and reads the introduction and §2.8.

    python3 -I review/checks/fix_RS-01.py
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ok = True


def check(cond, what):
    global ok
    print(("PASS  " if cond else "FAIL  ") + what)
    ok &= bool(cond)


def build_report() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "repo"
        shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns(".git", "review", "*.pt", "data", ".claude"))
        subprocess.run([sys.executable, "-m", "src.build_report"], cwd=dst, check=True,
                       stdout=subprocess.DEVNULL)
        return (dst / "reports" / "REPORT.md").read_text()


def section(md: str, start: str, end: str) -> str:
    i = md.find(start)
    j = md.find(end, i + 1)
    return md[i:j] if i >= 0 and j > i else ""


ev = json.loads((ROOT / "reports" / "eval20_results.json").read_text())
s, n = ev["summary"], len(ev["pairs"])
n_tests = sum(bool(v.get("sign_test")) for v in s.values())
alpha = 0.05 / n_tests
edge, content, colour = (s[k] for k in ("edge_iou_content", "clip_content_sim", "colour_emd_style"))
check(edge["sign_test"]["p_value"] >= alpha, f"edge p = {edge['sign_test']['p_value']:.4f} is not below {alpha:.4f}")
check(colour["sign_test"]["p_value"] < alpha, f"colour p = {colour['sign_test']['p_value']:.4f} is below {alpha:.4f}")

md = build_report()
intro = section(md, "## What was built", "\n## ")
disc = section(md, "### 2.8 ", "\n### ")
check(bool(intro) and bool(disc), "found the introduction and §2.8")
check("significantly improves structural fidelity" not in md, "intro: 'significantly improves structural fidelity' is gone")
check("identifies the cause" not in md and "§2.8 proposes a cause" in intro, "intro: 'identifies the cause' -> 'proposes a cause'")
check(f"keeps slightly more of the photograph's edges (a secondary measure: better on "
      f"{edge['improved_on_n_images']} of {n}, p = {edge['sign_test']['p_value']:.2f}, not significant "
      f"after correcting for six tests)" in intro and n_tests == 6, "intro: edges, with count, p and correction")
check(f"no change on the primary content measure (better on {content['improved_on_n_images']} of {n})" in intro,
      "intro: no change on the primary content measure")
check(f"significantly less like the painting's (better on only {colour['improved_on_n_images']} of {n}, "
      f"p = {colour['sign_test']['p_value']:.4f})" in intro, "intro: colours significantly less like the painting's")
words = "zero one two three four five six seven eight nine ten eleven twelve".split()
check(f"at {words[round(ev['compute']['extra_cost_factor'])]} times the computation" in intro,
      "intro: cost factor read from the JSON")
check("significantly more faithful to the photograph's structure" not in disc, "§2.8: structure claim is gone")
check("keeps slightly more of the photograph's edges (not significant after correction)" in disc
      and "significantly less faithful to the painting" in disc, "§2.8: new opening sentence")
check(f"0.05 / {n_tests} = {alpha:.4f}, so this is not significant after correction" in disc,
      "§2.8: corrected threshold stated for the edge measure")
check("turns out to drive" not in md and "This is our explanation for this project's Part-2 result" in md,
      "§2.1: 'turns out to drive' -> 'our explanation for'")
src = (ROOT / "src" / "build_report.py").read_text()
check("better on 15 of" not in src and "0.0083" not in src and "p = 0.04," not in src,
      "no count, p-value or threshold typed into build_report.py")
print("RS-01:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
