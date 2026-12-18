"""Check for R-36: §3.2 describes the tag sentence and the two rankers' training as the code does.

Renders Part 3 of the report in memory (nothing is written) and reads §3.2. The expected settings
are read here from src/curator.py (regular expressions on the source, independent of the report's
own parser) and from reports/feature_b_results.json.

    python3 review/checks/fix_R-36.py
"""
import json
import re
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
br.part3(doc)
text = "\n".join(doc.parts)
sec = text[text.index("3.2 Baseline"):text.index("| configuration |")]
code = (ROOT / "src/curator.py").read_text()
fb = json.loads((ROOT / "reports/feature_b_results.json").read_text())


def default(func, arg):
    sig = re.search(rf"def {func}\((.*?)\)\s*->", code, re.S).group(1)
    return re.search(rf"\b{arg}: \w+ = ([0-9.]+)", sig).group(1)


# P3-X1: the tag sentence holds title, artist and tags
check("f\"{item['title']} by {item['artist']}: \"" in code, "curator.py builds '<title> by <artist>: tags'")
check("title, artist and curator tags" in sec and "<title> by <artist>: <tag>" in sec,
      "§3.2 says title, artist and tags are joined into one sentence")
check("also carries curator tags" not in sec, "old 'curator tags' sentence gone")

# P3-16: the rephrasing claim is softened
check("we did not test rephrasings directly" in sec and "reduces sensitivity" not in sec,
      "prompt ensembling: 'meant to', not tested")

# P3-09 with the second-pass penalty wording
check("penalty of the weight decay times the sum of squared weights" in sec, "fusion penalty: decay x SUM")
check(f"penalty of {float(default('train_head', 'weight_decay')):g} times the mean squared log-weight" in sec
      and "Adam's own weight decay is off" in sec, "head penalty: 0.02 x MEAN, Adam decay off")
check("weight_decay * w.pow(2).sum()" in code and "weight_decay * head.pow(2).mean()" in code
      and "weight_decay=0.0)" in code, "curator.py: sum for fusion, mean for head, Adam decay 0")
check("any grade above 0 counts as relevant" in sec and 'q["rel"].get(f, 0) > 0' in code, "grade > 0 = relevant")
for func, label in (("train_fusion", "Fusion ranker"), ("train_head", "Diagonal head")):
    part = sec[sec.index(label + ":"):] if label + ":" in sec else ""
    e, lr, m = (float(default(func, a)) for a in ("epochs", "lr", "margin"))
    want = f"{e:g} steps, learning rate {lr:g}, margin {m:g}"
    check(want in part, f"{label}: {want}")
grid = fb["grids"]["fusion_weight_decay"]
picked = fb["grids"]["selected_fusion_weight_decay"]
spread = max(v["ndcg_at_5"] for v in grid.values()) - min(v["ndcg_at_5"] for v in grid.values())
check("{" + ", ".join(grid) + "}" in sec and f"({picked}, the largest value tried" in sec
      and picked == max(map(float, grid)), f"decay grid {list(grid)}, picked {picked} (edge)")
check(f"span only {spread:.3f}" in sec, f"CV scores span {spread:.3f}")
check("best nDCG@5 on its own training queries, so this is not early stopping on validation data" in sec,
      "snapshot rule stated")

print("\nR-36:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
