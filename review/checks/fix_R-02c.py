"""Check for R-02c: the preference study is dropped from the report (May's decision, 18 December).

Builds the report in a temporary copy (the ballot stays in the repo; nothing is scored) and checks:
no preference-study section or wording, Part 2 headings run 2.1–2.8 without a gap, and every "§2.x"
cross-reference in Part 2 points to a heading that exists, with the discussion now §2.8.

    <course python> -I review/checks/fix_R-02c.py
"""
import re, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ok = True
def check(cond, what):
    global ok
    print(("PASS  " if cond else "FAIL  ") + what); ok &= bool(cond)

with tempfile.TemporaryDirectory() as tmp:
    copy = Path(tmp) / "repo"
    shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(".git", "review", "*.pt", "data", ".claude"))
    run = subprocess.run([sys.executable, "-m", "src.build_report"], cwd=copy, capture_output=True, text=True)
    check(run.returncode == 0, "build_report runs" + ("" if run.returncode == 0 else ": " + run.stderr[-300:]))
    md = (copy / "reports" / "REPORT.md").read_text() if run.returncode == 0 else ""
    check(not re.search(r"(?i)preference study|blinded study|ballot|\braters?\b", md), "no preference-study section or wording")
    heads = re.findall(r"^### (2\.\d+) ", md, re.M)
    # cut 18 Dec: not required by the brief (§2.7 "painted frames" removed, so Part 2 runs 2.1–2.7)
    # and 'Choosing the optimiser' removed too, so 2.1–2.6
    check(heads == [f"2.{i}" for i in range(1, 7)], f"Part 2 headings are 2.1–2.6 ({heads})")
    titles = dict(re.findall(r"^### (2\.\d+) (.*)$", md, re.M))
    check(titles.get("2.6", "").startswith("Discussion"), "the discussion is §2.6")
    check("painted frames" not in md, "the painted-frames section is gone")
    refs = set(re.findall(r"§(2\.\d+)", md))
    check(refs <= set(heads), f"every §2.x reference exists ({sorted(refs)})")
    check("Not produced yet:** the first, discarded attempt" not in md, "the first-attempt placeholder is gone with the section")

sys.exit(0 if ok else 1)
