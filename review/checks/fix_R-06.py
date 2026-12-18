"""Check for R-06 part A: §2.3 describes the development set as it really is.

Renders Part 2 of the report in memory (nothing is written, nothing is printed but PASS/FAIL)
and reads §2.3 only. The expected values are recomputed here from style_baseline_grid.json,
src/build_dev_content.py, the gallery manifest and eval/content20_manifest.json (sizes only).
Parts B and C (18 December, neutral wording, no team input): §2.3 no longer cites
data/dev_content/PROVENANCE.json or says no parameter was chosen by looking at the photos; it
states the three choices the photos influenced (the 5-of-6 painting overlap recomputed here from
src/run_eval20.py's ASSIGNMENT); the first design's timing and §2.6's "Content" line claim nothing
about when the photos arrived.

    python3 review/checks/fix_R-06.py
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import build_report as br  # noqa: E402

ok = True


def check(cond, what):
    global ok
    print(("PASS  " if cond else "FAIL  ") + what)
    ok &= bool(cond)


grid = json.loads((ROOT / "reports/style_baseline_grid.json").read_text())
pairs = grid["dev_pairs"]
wanted = re.search(r"WANTED.*?=\s*\[(.*?)\n\]", (ROOT / "src/build_dev_content.py").read_text(), re.S).group(1)
built = len(re.findall(r'^\s*\("', wanted, re.M))
gallery = len(json.loads((ROOT / "materials/styles/manifest.json").read_text()))
sizes = [(m["width"], m["height"]) for m in json.loads((ROOT / "eval/content20_manifest.json").read_text())]
short = [min(s) for s in sizes]
(cw, ch), nc = Counter(sizes).most_common(1)[0]
runs_opt = {r.get("optimizer") for r in grid["runs"]} if isinstance(grid["runs"], list) else None

doc = br.Doc()
br.part2(doc)
text = "\n".join(doc.parts)
# cut 18 Dec: not required by the brief (May): §2.2 'Choosing the optimiser' is gone, so §2.3–2.7 are now §2.2–2.6
sec = " ".join(text[text.index("2.2 Tuning the baseline"):text.index("2.3 The classifier")].split())

check(f"The development set is **{len(pairs)} fixed (photo, painting) pairs**" in sec, f"{len(pairs)} fixed pairs")
scenes = ", ".join(p[0].removeprefix("dev_") for p in pairs)
check(f"({scenes})" in sec, f"scenes listed: {scenes}")
check(f"which builds {built} such photos; the other {built - len(pairs)} were never used" in sec,
      f"{built} built, {built - len(pairs)} never used")
check(f"They cover {len({p[1] for p in pairs})} of the {gallery} paintings" in sec, "paintings covered")
check("people or animals" not in sec, "unsupported 'no people or animals' sentence dropped")
check("14 Places365 validation photographs" not in sec and "crossed with six paintings" not in sec,
      "old '14 photos x six paintings' description gone")
# cut 18 Dec: not required by the brief (the Places365 resolution limitation paragraph)
check(f"are {min(short)} to {max(short)} px on the short side" not in sec
      and "One limitation of using Places365" not in sec, "the Places365 resolution paragraph is gone")
check("several thousand" not in sec, "'several thousand pixels wide' gone")
check("both optimisers" not in sec, "'across both optimisers' gone")
check("worked for all of them" not in sec and "stable across" not in sec,
      "unsupported 'same style weight worked for all pairs' / 'stable across' sentence dropped")
# cut 18 Dec: not required by the brief
check("high-frequency detail than the evaluation ones" not in "\n".join(doc.parts),
      "the limitation paragraph is gone")
if runs_opt is not None:
    check(runs_opt <= {"adam", None}, f"the style-weight grid used only {runs_opt} (so 'both optimisers' had no evidence)")

# parts B and C
import ast
tree = ast.parse((ROOT / "src/run_eval20.py").read_text())
assign = next(ast.literal_eval(n.value) for n in tree.body
              if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "ASSIGNMENT")
shared = sum(p[1] in set(assign.values()) for p in pairs)
full = " ".join(text.split())
check("PROVENANCE" not in full, "C: no PROVENANCE.json citation")
check("chosen by looking at them" not in sec and "stay untouched" not in sec, "B: the over-strong 'untouched' claim is gone")
check("no script in this repository trains or tunes a model or setting on them" in sec, "B: neutral 'no script … trains or tunes' sentence")
check(f"{shared} of the {len(pairs)} development pairs use the same painting as a final photo" in sec,
      f"B: {shared} of {len(pairs)} development paintings shared with the final pairing (recomputed)")
check("aspect-ratio cap in `load_tensor`" in sec and f"{cw}×{ch} phone format" in sec, "B: aspect cap stated")
check("before the evaluation photographs were touched" not in full
      and "before the final evaluation was run" in full, "B: first-design timing claims only 'before the final evaluation was run'")
check("never used for training, tuning or development" not in full
      and "not used to train or tune any model or setting (see §2.2" in full, "B: §2.5 Content line points to §2.2")

print("\nR-06 (parts A, B, C):", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
