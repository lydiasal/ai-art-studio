"""Check for R-05 (18 December, neutral wording, no team input): §3.1 says only what
eval/feature_b_queries.json records about when the queries were written, and nothing about who wrote them.

Renders Part 3 in memory; also reads README.md and the src/run_feature_b.py docstring.

    <course python> -I review/checks/fix_R-05.py
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import build_report as br  # noqa: E402

ok = True
def check(cond, what):
    global ok
    print(("PASS  " if cond else "FAIL  ") + what); ok &= bool(cond)

doc = br.Doc()
br.part3(doc)
text = " ".join("\n".join(doc.parts).split())
sec = text[text.index("3.1 What it does"):text.index("3.2 Baseline")]
check("According to `eval/feature_b_queries.json`, the judgments were written from the paintings themselves" in sec,
      "§3.1 attributes the account to the query file")
check("the `dev` and `test` queries before any retrieval model was run, and the 20 `final` queries later, after "
      "the first run" in sec, "§3.1: dev/test before any model, final after the first run")
check("could be pulled towards it" in sec and "tends to agree with it" not in sec, "§3.1: 'could be pulled towards it'")
check(not re.search(r"by hand|hand-written|\bagent\b|\bhuman\b|a team member", sec, re.I), "§3.1 says nothing about who wrote them")
check("tags were visible while the queries were written" not in sec
      and "the queries and the paintings' curator tags may share vocabulary" in sec, "§3.1 caveat claims nothing about what was in view")
check("The relevance judgments were written while the gallery tags were visible" not in text, "§3.5 premise stated neutrally")
readme = (ROOT / "README.md").read_text()
check("60 hand-written queries" not in readme and "60 queries with graded relevance" in readme, "README: no 'hand-written'")
doc0 = (ROOT / "src" / "run_feature_b.py").read_text().split('"""')[1]
check("by hand" not in doc0 and "final later, after the first run" in doc0, "run_feature_b.py docstring follows the file")
sys.exit(0 if ok else 1)
