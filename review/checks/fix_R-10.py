"""Check for R-10: what we reused and what we built, inline citations, a reference list, and the
AI-use sentence (May's default text, 18 December).

Builds the report in a temporary copy and checks:
  - a "What we reused and what we built" section before Part 1, with one row per part and the app;
    the Part 2 row says nothing about the style classifier's photo sources (that clause waits for R-14 / T6);
  - the single neutral AI-use line, word for word, and no other mention of AI tools or who did the work;
  - §2.1 and §3.1 open with a pointer to that table; §3.1 describes the gallery with artist counts
    and years recomputed here from materials/styles/manifest.json;
  - inline citations where first used (ResNet/ImageNet §1.2; MSP, max-logit, energy, Places365,
    Flowers102 §1.5; Gatys and VGG §2.1; CLIP and OpenCLIP §3.1), and the energy sentence is no
    longer "proportional to the log …";
  - a "References" section after the visual appendix, and every inline "(Author …, year)"
    citation in the report has an entry there.

    <course python> -I review/checks/fix_R-10.py
"""
import json, re, shutil, subprocess, sys, tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ok = True
def check(cond, what):
    global ok
    print(("PASS  " if cond else "FAIL  ") + what); ok &= bool(cond)

AI = ("AI tools were used during the project, as the course allows; all numbers in this report "
      "come from the code and saved results in this repository.")
man = json.loads((ROOT / "materials" / "styles" / "manifest.json").read_text())
cnt = Counter(("van Gogh" if "van Gogh" in p["artist"] else p["artist"].split()[-1]) for p in man)
years = [int(y) for p in man for y in re.findall(r"\d{4}", p["date"])]

with tempfile.TemporaryDirectory() as tmp:
    copy = Path(tmp) / "repo"
    shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(".git", "review", "*.pt", "data", ".claude"))
    run = subprocess.run([sys.executable, "-m", "src.build_report"], cwd=copy, capture_output=True, text=True)
    check(run.returncode == 0, "build_report runs")
    md = (copy / "reports" / "REPORT.md").read_text() if run.returncode == 0 else ""
    flat = re.sub(r"\s+", " ", md)
    i_reuse, i_p1 = md.find("## What we reused and what we built"), md.find("## Part 1")
    check(0 <= i_reuse < i_p1, "reuse section comes before Part 1")
    rows = re.findall(r"^\| (1|2|3|App) \| (.*?) \| (.*?) \|$", md[i_reuse:i_p1], re.M)
    check([r[0] for r in rows] == ["1", "2", "3", "App"], "one row per part and the app")
    row2 = next((r[1] for r in rows if r[0] == "2"), "")
    check(row2 and "Pet" not in row2 and "classifier's photo" not in row2, "Part 2 row leaves out the classifier's photo sources (R-14 / T6)")
    check(flat.count(AI) == 1, "the neutral AI-use line, word for word, once")
    check(not re.search(r"\bClaude\b|AI assistant|\bagents?\b", flat), "no other mention of Claude, AI assistants or agents")
    s21 = md[md.find("### 2.1 "):md.find("### 2.2 ")]
    s31 = md[md.find("### 3.1 "):md.find("### 3.2 ")]
    check(s21.split("\n\n")[1].startswith("What Part 2 reused and what it built is listed in"), "§2.1 opens with the pointer")
    check(s31.split("\n\n")[1].startswith("What Part 3 reused and what it built is listed in"), "§3.1 opens with the pointer")
    check(f"{len(man)} Post-Impressionist and Neo-Impressionist paintings" in s31
          and f"van Gogh ({cnt['van Gogh']})" in s31 and f"{min(years)}–{max(years)}" in s31
          and "Art Institute of Chicago open access, CC0" in s31, "§3.1 gallery sentence, counts and years recomputed")
    s12 = md[md.find("### 1.2 "):md.find("### 1.3 ")]
    s15 = md[md.find("### 1.5 "):md.find("## Part 2")]
    check("He et al., 2016" in s12 and "Deng et al., 2009" in s12, "§1.2 cites ResNet and ImageNet")
    for c in ("Hendrycks & Gimpel, 2017", "Hendrycks et al., 2022", "Liu et al., 2020", "Zhou et al., 2018", "Nilsback & Zisserman, 2008"):
        check(c in s15, f"§1.5 cites {c}")
    check("proportional to the log" not in s15 and "up to a constant (the log normaliser)" in s15, "energy sentence corrected (P1-18 skeptic wording)")
    check("Gatys, Ecker & Bethge, 2016" in s21 and "Simonyan & Zisserman, 2015" in s21, "§2.1 cites Gatys and VGG")
    check("Radford et al., 2021" in s31 and "Ilharco et al., 2021" in s31, "§3.1 cites CLIP and OpenCLIP")
    i_app, i_ref = md.find("## Visual appendix"), md.find("## References")
    check(0 <= i_app < i_ref, "References come after the visual appendix")
    refs = md[i_ref:]
    cites = set(re.findall(r"([A-Z][A-Za-z-]+)(?: et al\.| & [A-Z][A-Za-z-]+| & Bethge|, Ecker & Bethge)?, (\d{4})\b", md[:i_ref]))
    cites = {(a, y) for a, y in cites if a not in {"Introduction", "Learning"} and 1990 < int(y) < 2030 and not a.startswith("Part")}
    missing = sorted(f"{a} {y}" for a, y in cites if not re.search(rf"^\* {a}\b.*\({y}\)", refs, re.M))
    check(not missing and len(cites) >= 12, f"every inline citation ({len(cites)}) has a reference entry" + (f"; missing: {missing}" if missing else ""))
sys.exit(0 if ok else 1)
