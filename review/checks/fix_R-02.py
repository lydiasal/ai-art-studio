"""Check for R-02: the preference-study scoring counts each item once and compares every pair of raters.

Builds a made-up study in a temporary folder (a fake key, three fake ballots) and runs the real
score() on it, then builds the report in a temporary copy of the repo with those fake results.
Nothing in the repo is touched, and the real key is never read.

    <course python> -I review/checks/fix_R-02.py
"""
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import preference_study as ps  # noqa: E402

ok = True


def check(cond, what):
    global ok
    print(("PASS  " if cond else "FAIL  ") + what)
    ok &= bool(cond)


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    study, ballots = tmp / "study", tmp / "study" / "ballots"
    ballots.mkdir(parents=True)
    # 4 items; the baseline is on the left in items 1 and 3
    key = {f"item_0{i}": {"left": l, "right": r} for i, (l, r) in
           enumerate([("baseline", "enhanced"), ("enhanced", "baseline")] * 2, 1)}
    (study / "key.json").write_text(json.dumps(key))
    # overall answers (content and style left blank-equal to 'tie'):
    #   item_01: A,A,B -> baseline, baseline, enhanced -> baseline wins
    #   item_02: A,A,A -> enhanced x3                  -> enhanced wins (counts ONCE)
    #   item_03: A,B,tie -> baseline, enhanced          -> equal -> no majority
    #   item_04: tie x3                                  -> no majority
    # rater3 saves "CSV UTF-8" from a spreadsheet app (a byte-order mark first) in mixed case
    answers = {"rater1": ["A", "A", "A", "tie"], "rater2": ["A", "A", "B", "tie"], "rater3": ["b", "a", "Tie", "TIE"]}
    for r, col in answers.items():
        with open(ballots / f"{r}.csv", "w", newline="", encoding="utf-8-sig" if r == "rater3" else "utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["item", "content", "style", "overall"])
            for i, a in enumerate(col, 1):
                w.writerow([f"item_0{i}", "tie", "tie", a])
    ps.KEY_FILE, ps.BALLOT, ps.RESULT = study / "key.json", ballots, tmp / "results.json"
    ps.score()
    res = json.loads((tmp / "results.json").read_text())
    o = res["pooled"]["overall"]
    check((o["baseline_preferred"], o["enhanced_preferred"], o["no_majority"]) == (1, 1, 2),
          f"pooled by item: baseline 1, enhanced 1, no majority 2 (got {o})")
    check(o["enhanced_preferred"] + o["baseline_preferred"] + o["no_majority"] == len(key),
          "each item counted exactly once with three raters")
    pairs = res["inter_rater_agreement"]["overall"]["pairs"]
    check(sorted(pairs) == ["rater1-rater2", "rater1-rater3", "rater2-rater3"], f"agreement for all 3 pairs ({sorted(pairs)})")
    check(pairs["rater1-rater2"]["agreed"] == 3, "rater1-rater2 agree on 3 of 4 overall answers")
    mean = res["inter_rater_agreement"]["overall"]["raw_agreement"]
    check(abs(mean - (3 + 2 + 2) / 12) < 1e-9, f"mean agreement is the mean over pairs ({mean:.3f})")
    check("coin flip" not in json.dumps(res["protocol"]), "protocol no longer says 'coin flip'")
    check(res["raters"]["rater1"]["per_question"]["overall"]["baseline_preferred"] == 2,
          "per-rater counts are kept")

    # the report builds with these results, in a temporary copy of the repo
    copy = tmp / "repo"
    shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(".git", "review", "*.pt", "data"))
    shutil.copy(tmp / "results.json", copy / "reports" / "preference_study_results.json")
    run = subprocess.run([sys.executable, "-m", "src.build_report"], cwd=copy, capture_output=True, text=True)
    check(run.returncode == 0, "build_report runs with the new results format" + ("" if run.returncode == 0 else ": " + run.stderr[-400:]))
    md = (copy / "reports" / "REPORT.md").read_text() if run.returncode == 0 else ""
    check("items with no majority" in md and "mean over pairs" in md, "the report shows the by-item table and the mean agreement")
    check("three forced choices" not in md, "the report no longer says 'three forced choices'")
    check("Not produced yet:** the first, discarded attempt" in md, "a missing first-attempt folder is flagged, not dropped")

sys.exit(0 if ok else 1)
