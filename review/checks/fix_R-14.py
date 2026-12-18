"""Check for R-14 (18 December): §2.4 describes the classifier's data and training from its code,
names no Places365 source, and states the leaky validation split as a limitation.

Renders Part 2 in memory; the settings are re-read here from src/style_classifier.py.

    <course python> -I review/checks/fix_R-14.py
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

src = (ROOT / "src" / "style_classifier.py").read_text()
per = re.search(r"^CROPS_PER_PAINTING = (\d+)", src, re.M).group(1)
smooth = re.search(r"label_smoothing=([0-9.]+)", src).group(1)
doc = br.Doc()
br.part2(doc)
text = " ".join("\n".join(doc.parts).split())
# cut 18 Dec: not required by the brief (May): §2.2 'Choosing the optimiser' is gone, so §2.3–2.7 are now §2.2–2.6
sec = text[text.index("2.3 The classifier"):text.index("**Role in the pipeline.**")]
check("Part-2 development photos" not in sec and "Places365" not in sec, "no 'development photos' source and no Places365 clause")
check(f"Random crops of the 20 paintings ({per} per painting)" in sec and "Oxford-IIIT Pet training images" in sec,
      "training data from the code constants")
check("**Model and training.**" in sec and f"label smoothing {float(smooth):g}" in sec and "`layer4`" in sec,
      "Model and training paragraph")
check("so no validation crop region was ever trained on" not in sec and "This does not fully separate the splits" in sec
      and "therefore optimistic" in sec, "split overlap stated as a limitation")
check("reliably distinguishes" not in sec, "'reliably' dropped")
sys.exit(0 if ok else 1)
