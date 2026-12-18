"""Check for R-09: the report has a cover (university, course, team names and IDs, Moodle group, date).

Builds the report three times in temporary copies:
  1. without cover.json: the build still runs, the cover has the university line and a
     "Not produced yet" line naming cover.json (so the rebuild check flags it);
  2. with cover.example.json copied to cover.json: placeholders count as missing, same as 1;
  3. with a made-up filled cover.json: the team line and the "Submitted" line are printed.
Also checks that cover.json is git-ignored and cover.example.json holds only placeholders.

    <course python> -I review/checks/fix_R-09.py
"""
import json, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ok = True
def check(cond, what):
    global ok
    print(("PASS  " if cond else "FAIL  ") + what); ok &= bool(cond)

def cover_of(copy, cover):
    (copy / "cover.json").unlink(missing_ok=True)
    if cover is not None:
        (copy / "cover.json").write_text(json.dumps(cover))
    run = subprocess.run([sys.executable, "-m", "src.build_report"], cwd=copy, capture_output=True, text=True)
    md = (copy / "reports" / "REPORT.md").read_text() if run.returncode == 0 else ""
    return run.returncode, md[:md.find("## What was built")]

UNI = "Tel Aviv University · Introduction to Deep Learning, 2026–27 · Final project"
MISSING = "Not produced yet:** the team's names and IDs (cover.json)"
example = ROOT / "cover.example.json"
check(example.is_file(), "cover.example.json is committed")
ex = json.loads(example.read_text()) if example.is_file() else {}
check(ex and all("<" in str(v) for m in ex.get("members", []) for v in m.values())
      and "<" in str(ex.get("group")) and "<" in str(ex.get("submitted")), "cover.example.json holds only placeholders")
ign = subprocess.run(["git", "check-ignore", "-q", "cover.json"], cwd=ROOT).returncode == 0 if (ROOT / ".git").exists() \
      else "/cover.json" in (ROOT / ".gitignore").read_text().splitlines()
check(ign, "cover.json is git-ignored")

with tempfile.TemporaryDirectory() as tmp:
    copy = Path(tmp) / "repo"
    shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(".git", "review", "*.pt", "data", ".claude", "cover.json"))
    rc, head = cover_of(copy, None)
    check(rc == 0, "without cover.json the build still runs")
    check(UNI in head and MISSING in head, "without cover.json: university line + 'Not produced yet' for cover.json")
    check("Built from the code on" in head and "Report generated" not in head, "date line says 'Built from the code on'")
    rc, head = cover_of(copy, ex)
    check(rc == 0 and MISSING in head and "<name>" not in head, "a cover.json with placeholders counts as missing")
    fake = {"group": "999", "submitted": "1 January 2000",
            "members": [{"name": "Alice Example", "id": "000000001"}, {"name": "Bob Example", "id": "000000002"}]}
    rc, head = cover_of(copy, fake)
    check(rc == 0 and "Team (Moodle group 999): Alice Example (000000001), Bob Example (000000002)" in head
          and "Submitted 1 January 2000" in head and MISSING not in head, "a filled cover.json prints the team and date")
sys.exit(0 if ok else 1)
