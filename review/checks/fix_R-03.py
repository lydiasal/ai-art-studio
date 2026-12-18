"""Check for R-03: §2.5's λ and μ sentences (May's defaults, 18 December).

Builds the report in a temporary copy and checks §2.5 against numbers this check recomputes on its
own from reports/enhance_tuning.json, reports/human_candidate_picks.json and style_policy.json:
  - the false "At every λ … one multiplier" sentence is gone; the λ count is stated correctly;
  - no "human" pick is claimed: §2.5 says "human" only inside the file name, calls them "the
    reference picks in `reports/human_candidate_picks.json`", and does not quote the file's
    disclosure field or say who made the picks;
  - the μ text gives multiplier agreement, exact-candidate agreement, the chance tail (about 1 in 10),
    says the saved files do not record how μ was chosen, and gives the μ range with the same picks;
  - the old "middle of the range 8–24" claim is gone; the figure caption is corrected;
  - README and build_figures.py no longer call the picks a human's, and README says nothing about
    who made them.

    <course python> -I review/checks/fix_R-03.py
"""
import json, math, re, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ok = True
def check(cond, what):
    global ok
    print(("PASS  " if cond else "FAIL  ") + what); ok &= bool(cond)

tun = json.loads((ROOT / "reports" / "enhance_tuning.json").read_text())
hp = json.loads((ROOT / "reports" / "human_candidate_picks.json").read_text())
mu = json.loads((ROOT / "student" / "checkpoints" / "style_policy.json").read_text())["enhancement"]["mu_ssim"]
mult = lambda c: c.split("x")[1]
sel = tun["lambda_selection"]
n_one = sum(len({mult(c) for c in v["picks"]}) == 1 for v in sel.values())
keys = [p["content"] + "__" + p["style"][:-4] for p in tun["pairs"]]
def picks(m):
    return [max(p["candidates"], key=lambda r: math.log(max(r["full_target_prob"], 1e-9)) + m * r["ssim_content"])["candidate"]
            for p in tun["pairs"]]
pk = picks(mu)
a_mult = sum(mult(c) == mult(hp["picks"][k]) for c, k in zip(pk, keys))
a_exact = sum(c == hp["picks"][k] for c, k in zip(pk, keys))
n = len(keys)
tail = sum(math.comb(n, k) * (1 / 3) ** k * (2 / 3) ** (n - k) for k in range(a_mult, n + 1))
same = [m for m in range(0, 33) if picks(m) == pk]

with tempfile.TemporaryDirectory() as tmp:
    copy = Path(tmp) / "repo"
    shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(".git", "review", "*.pt", "data", ".claude"))
    run = subprocess.run([sys.executable, "-m", "src.build_report"], cwd=copy, capture_output=True, text=True)
    check(run.returncode == 0, "build_report runs")
    md = (copy / "reports" / "REPORT.md").read_text() if run.returncode == 0 else ""
    # cut 18 Dec: not required by the brief (May): §2.2 'Choosing the optimiser' is gone, so §2.3–2.7 are now §2.2–2.6
    sec = md[md.find("### 2.4 "):md.find("### 2.5 ")]
    sec1 = re.sub(r"\s+", " ", sec)
    check("At every λ" not in sec and "degenerated into a global style-weight setting with extra" not in sec,
          "the false 'At every λ … one multiplier' sentence is gone")
    check(f"At {n_one} of the {len(sel)} λ values the search chose one style-weight multiplier" in sec1,
          f"λ sentence states {n_one} of {len(sel)} (recomputed)")
    check(not re.search(r"human", sec.replace("human_candidate_picks.json", ""), re.I),
          "§2.5 says 'human' only inside the file name")
    check("the reference picks in `reports/human_candidate_picks.json`" in sec1, "§2.5 calls them the reference picks in the file")
    check("disclosure" not in sec and not re.search(r"\bagent\b|implement", sec, re.I),
          "§2.5 does not quote the disclosure or say who made the picks")
    check(f"on the style-weight multiplier on {a_mult} of {n} development pairs" in sec1, f"multiplier agreement {a_mult} of {n} (recomputed)")
    check(f"exact candidate ({a_exact} of {n})" in sec1 or f"exact candidate on only {a_exact} of {n}" in sec1,
          f"exact-candidate agreement {a_exact} of {n} (recomputed)")
    check(f"about 1 in {round(1 / tail)} by luck" in sec1, f"chance tail about 1 in {round(1 / tail)} (73/729)")
    check(f"The saved files do not record how μ = {mu:g} was chosen" in sec1, "says the saved files do not record how μ was chosen")
    check(f"exactly the same picks for μ = {min(same)} to {max(same)}" in sec1, f"same picks for μ = {min(same)} to {max(same)}")
    check("8–24" not in sec and "middle of the range" not in sec, "the unsupported '8–24' range is gone")
    check("chooses one style-weight multiplier for every image at every λ" not in md
          and "the search chooses at most 2 style-weight multipliers" in md, "figure caption corrected")
readme = (ROOT / "README.md").read_text()
tl = next((l for l in readme.splitlines() if "src.tune_enhance select" in l), "")
check("reference picks in reports/human_candidate_picks.json" in tl and "disclosure" not in tl and "by hand" not in tl,
      "README's select line names the reference picks file, nothing about who made them")
check("what a human picks" not in (ROOT / "src" / "build_figures.py").read_text(), "figure label no longer says 'what a human picks'")
sys.exit(0 if ok else 1)
