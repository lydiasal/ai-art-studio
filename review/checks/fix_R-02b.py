"""Check for R-02b: the printed study protocol states no rater count (May's decision, 18 December).

Scores one made-up ballot in a temporary folder (the real key is never read), builds the report in a
temporary copy with those fake results, and checks that §2.7 prints no number of raters and no
plural "raters" from the protocol, while keeping the "small sample … indicative, not conclusive" caveat.

    <course python> -I review/checks/fix_R-02b.py
"""
import csv, json, re, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import preference_study as ps  # noqa: E402

ok = True
def check(cond, what):
    global ok
    print(("PASS  " if cond else "FAIL  ") + what); ok &= bool(cond)

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp); ballots = tmp / "ballots"; ballots.mkdir()
    key = {f"item_0{i}": {"left": l, "right": r} for i, (l, r) in
           enumerate([("baseline", "enhanced"), ("enhanced", "baseline")] * 2, 1)}
    (tmp / "key.json").write_text(json.dumps(key))
    with open(ballots / "rater1.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["item", "content", "style", "overall"])
        for i, a in enumerate(["A", "B", "tie", "A"], 1):
            w.writerow([f"item_0{i}", a, a, a])
    with open(ballots / "rater2.csv", "w", newline="") as fh:  # a blank ballot, as in the real folder
        w = csv.writer(fh); w.writerow(["item", "content", "style", "overall"])
        for i in range(1, 5):
            w.writerow([f"item_0{i}", "", "", ""])
    ps.KEY_FILE, ps.BALLOT, ps.RESULT = tmp / "key.json", ballots, tmp / "results.json"
    ps.score()
    res = json.loads((tmp / "results.json").read_text())
    proto = json.dumps(res["protocol"])
    check(res["protocol"]["caveat"] == "a small sample; these results are indicative, not conclusive",
          "caveat has no rater count")
    check(not re.search(r"\b\d+\s+raters?\b", proto) and "raters" not in proto, "protocol states no rater count and no plural 'raters'")
    check("inter_rater_agreement" not in res, "no agreement table with a single filled ballot")

    copy = tmp / "repo"
    shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(".git", "review", "*.pt", "data", ".claude"))
    shutil.copy(tmp / "results.json", copy / "reports" / "preference_study_results.json")
    run = subprocess.run([sys.executable, "-m", "src.build_report"], cwd=copy, capture_output=True, text=True)
    check(run.returncode == 0, "build_report runs")
    md = (copy / "reports" / "REPORT.md").read_text() if run.returncode == 0 else ""
    sec = md[md.find("2.7 Blinded preference study"):md.find("### 2.8")]
    check("a small sample; these results are indicative, not conclusive" in sec, "§2.7 keeps the small-sample caveat")
    check(not re.search(r"\b(one|two|three|\d+)\s+raters?\b", sec, re.I), "§2.7 states no number of raters")
    check("agreement between raters" not in sec, "§2.7 prints no agreement table")

sys.exit(0 if ok else 1)
