"""Check for R-04: §2.2/§2.3 say who chose the baseline weight neutrally, describe the strips in
plain words, and show one style-weight strip (May's defaults, 18 December).

Builds the report in a temporary copy and checks:
  - §2.3 says the chosen weight (read from style_policy.json) "was chosen by visual inspection of
    the development sweep", names no person, and does not say each team member confirmed it;
  - the old "judged by eye" and "What the images show: below about 10⁵ …" wording is gone;
  - §2.3 embeds one strip from reports/figures/style_grid/ with a caption naming the chosen weight;
  - §2.2's "looked **less** stylised" sentence is replaced by one naming the pair (the one with the
    most L-BFGS violations in optimizer_comparison.json);
  - README's tune_style freeze line no longer says "chosen by eye".

    <course python> -I review/checks/fix_R-04.py
"""
import json, re, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ok = True
def check(cond, what):
    global ok
    print(("PASS  " if cond else "FAIL  ") + what); ok &= bool(cond)

sw = json.loads((ROOT / "student" / "checkpoints" / "style_policy.json").read_text())["baseline"]["style_weight"]
want_w = "10" + str(len(str(int(sw))) - 1).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
viol = json.loads((ROOT / "reports" / "optimizer_comparison.json").read_text())["verdict"]["lbfgs"]["violations"]
worst = max({v["content"] for v in viol}, key=lambda c: sum(v["content"] == c for v in viol)).removeprefix("dev_")

with tempfile.TemporaryDirectory() as tmp:
    copy = Path(tmp) / "repo"
    shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(".git", "review", "*.pt", "data", ".claude"))
    run = subprocess.run([sys.executable, "-m", "src.build_report"], cwd=copy, capture_output=True, text=True)
    check(run.returncode == 0, "build_report runs")
    md = (copy / "reports" / "REPORT.md").read_text() if run.returncode == 0 else ""
    # cut 18 Dec: not required by the brief (May): §2.2 'Choosing the optimiser' is gone, so §2.3–2.7 are now §2.2–2.6
    s23 = md[md.find("### 2.2 "):md.find("### 2.3 ")]  # the tuning section
    check(f"{want_w} was chosen by visual inspection of the development sweep" in s23, f"§2.3: '{want_w} was chosen by visual inspection of the development sweep'")
    check("judged by eye" not in s23 and "What the images show" not in s23, "old 'judged by eye' / 'What the images show' wording gone")
    check(not re.search(r"confirmed by|each (of us|team member)|team member|\bwe chose\b|\bby (one of us|a team member)\b", s23, re.I),
          "§2.3 names no person and claims no confirmation")
    figs = re.findall(r"!\[([^\]]*)\]\(figures/style_grid/(strip_[^)]+_adam\.jpg)\)", s23)
    check(len(figs) == 1 and (ROOT / "reports" / "figures" / "style_grid" / figs[0][1]).is_file(), "§2.3 embeds exactly one existing style-weight strip")
    check(bool(figs) and f"The chosen weight is {want_w}." in figs[0][0], "the strip's caption names the chosen weight")
    check("looked **less** stylised" not in md and f"On the {worst} photo this is easy to see" not in md
          and "L-BFGS" not in md and "optimizer_comparison" not in md, "the optimiser comparison is gone")
    nst = (ROOT / "src" / "nst.py").read_text()
    base = json.loads((ROOT / "student" / "checkpoints" / "style_policy.json").read_text())["baseline"]
    lr = base["lr"] or float(re.search(r"optim\.Adam\(\[canvas\], lr=([0-9.]+) if cfg\.lr is None", nst).group(1))
    check(base["optimizer"] == "adam" and f"| optimiser | Adam, learning rate {lr:g} |" in s23
          and f"| optimisation steps | {base['steps']} |" in s23 and f"| resolution | {base['size']} px" in s23,
          f"the settings table states Adam, learning rate {lr:g}, {base['steps']} steps, {base['size']} px")
    html = (copy / "reports" / "REPORT.html").read_text() if run.returncode == 0 else ""
    check(html.count('src="data:image/jpeg;base64,') >= 1 and "style weights" in html, "the strip is embedded in the HTML")
readme = (ROOT / "README.md").read_text()
check("# chosen by eye" not in readme and "chosen by visual inspection of the development sweep" in readme, "README: neutral wording")
sys.exit(0 if ok else 1)
