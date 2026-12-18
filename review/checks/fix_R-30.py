"""Check for R-30 (18 December): the W&B paragraph is neutral, with no run count and no claim that the
runs were synced, and the report no longer reads wandb/.

    <course python> -I review/checks/fix_R-30.py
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
br.part1(doc)
text = " ".join("\n".join(doc.parts).split())
i = text.index("**Weights & Biases.**")
para = text[i:text.index("\n", i) if "\n" in text[i:] else len(text)][:900]
check("runs in total" not in text and not re.search(r"\b\d+ runs\b", para), "no run count")
check("synced to the dashboard" not in text and "wandb sync" not in para, "no sync claim")
check("so no credential was ever handled" not in text, "no unverifiable offline claim")
check("re-plotted from the per-epoch history saved in each model's result file" in para, "curves' source stated")
check('ROOT / "wandb"' not in (ROOT / "src" / "build_report.py").read_text(), "build_report no longer reads wandb/")
sys.exit(0 if ok else 1)
