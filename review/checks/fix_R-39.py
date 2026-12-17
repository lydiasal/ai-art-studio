"""Check for R-39: §2.2 no longer says L-BFGS "stalls near its initialisation".

Renders Part 2 of the report in memory (nothing is written, nothing is printed but PASS/FAIL)
and reads §2.2 only. Expected numbers are recomputed from reports/optimizer_comparison.json,
which this fix does not change.

    python3 review/checks/fix_R-39.py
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


oc = json.loads((ROOT / "reports/optimizer_comparison.json").read_text())
doc = br.Doc()
br.part2(doc)
text = "\n".join(doc.parts)
sec = " ".join(text[text.index("2.2 Choosing the optimiser"):text.index("2.3 Tuning the baseline")].split())

check("stall" not in sec.replace("do not show a stall", ""), "no 'stalls' explanation left")
check(oc["conclusion"] not in sec, "the hard-coded JSON 'conclusion' is no longer printed")
check("first one tried" not in sec, "'the first one tried' left out (needs the team, T7)")
check("We did not log the line search, so we cannot say exactly why" in sec, "says the line search was not logged")
top = max(r["style_weight"] for r in oc["runs"])
mean = {o: [r["content_loss"] for r in oc["runs"] if r["optimizer"] == o and r["style_weight"] == top]
        for o in ("lbfgs", "adam")}
mean = {o: sum(v) / len(v) for o, v in mean.items()}
cl = {(r["optimizer"], r["content"]): r["content_loss"] for r in oc["runs"] if r["style_weight"] == top}
pairs = {c for _, c in cl}
n_more = sum(cl["lbfgs", c] > cl["adam", c] for c in pairs)
check(mean["lbfgs"] > mean["adam"] and
      f"The logged losses do not show a stall: at the largest weight L-BFGS's logged content loss is on average "
      f"larger than Adam's ({mean['lbfgs']:.3f} against {mean['adam']:.3f}; larger on {n_more} of the "
      f"{len(pairs)} pairs)" in sec,
      f"approved wording: on average {mean['lbfgs']:.3f} vs {mean['adam']:.3f}, larger on {n_more} of {len(pairs)} pairs")
check("as large as Adam's or larger" not in sec, "old 'as large as Adam's or larger' gone")
check("one L-BFGS iteration per step and clamp the pixels" in sec and "line-search trial point" in sec,
      "the two set-up features are named")
v = oc["verdict"]
check(v["adam"]["monotonic_in_style_weight"] and not v["lbfgs"]["monotonic_in_style_weight"]
      and f"({v['lbfgs']['mean_seconds_per_image']:.0f} s against {v['adam']['mean_seconds_per_image']:.0f} s)" in sec
      and "its achieved style loss falls as the style weight rises, while L-BFGS's does not" in sec,
      "new conclusion built from the verdict")

print("\nR-39:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
