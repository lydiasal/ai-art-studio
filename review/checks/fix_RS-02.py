"""Check for RS-02: §2.8 states its cause as our explanation, says the development data already
showed the colour problem, and describes the search's own numbers correctly.

Recomputes, from the submitted JSON only, the frozen objective's picks on the development pairs
(reports/enhance_tuning.json, μ from student/checkpoints/style_policy.json), the classifier
probability figures and the profile counts (reports/eval20_results.json). Then builds the report
in a temporary copy of the repo (no .git, review/, *.pt or data/) and reads §2.4, §2.6 and §2.8.

    python3 -I review/checks/fix_RS-02.py
"""
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ok = True


def check(cond, what):
    global ok
    print(("PASS  " if cond else "FAIL  ") + what)
    ok &= bool(cond)


def build_report() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "repo"
        shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns(".git", "review", "*.pt", "data", ".claude"))
        subprocess.run([sys.executable, "-m", "src.build_report"], cwd=dst, check=True,
                       stdout=subprocess.DEVNULL)
        return (dst / "reports" / "REPORT.md").read_text()


def section(md: str, start: str, end: str) -> str:
    i = md.find(start)
    j = md.find(end, i + 1)
    return md[i:j] if i >= 0 and j > i else ""


ev = json.loads((ROOT / "reports" / "eval20_results.json").read_text())
tuning = json.loads((ROOT / "reports" / "enhance_tuning.json").read_text())
policy = json.loads((ROOT / "student" / "checkpoints" / "style_policy.json").read_text())
mu = policy["enhancement"]["mu_ssim"]
n = len(ev["pairs"])
profiles = [r["enhanced"]["candidate"].split("x")[0] for r in ev["pairs"]]
top = max(set(profiles), key=profiles.count)
dev = []
for p in tuning["pairs"]:
    pick = max(p["candidates"], key=lambda c: math.log(max(c["full_target_prob"], 1e-9)) + mu * c["ssim_content"])
    base = next(c for c in p["candidates"] if c["candidate"] == "uniformx1")
    dev.append((pick["candidate"].split("x")[0], pick["colour_emd_style"] - base["colour_emd_style"]))
top_dev = [d for prof, d in dev if prof == top]
check(len(top_dev) == 5 and all(d > 0 for d in top_dev), f"dev picks: {top} on {len(top_dev)} of {len(dev)}, colour worse on all")
tp = ev["summary"]["search_objective_target_prob"]
tp_up = sum(r["enhanced"]["search_objective_target_prob"] > r["baseline"]["search_objective_target_prob"] for r in ev["pairs"])

md = build_report()
# 18 Dec: the discussion is now §2.6 (the painted-frames and optimiser sections before it were cut: not required by the brief)
disc = section(md, "### 2.6 ", "\n## ")
check(bool(disc), "found §2.6")
for gone in ("settles the mechanism", "is the cause of it", "not simply that μ is too large",
             "invariant to colour", "without needing the palette", "much kinder",
             "did not surface", "diagnosed rather than merely regretted", "cannot account for",
             "whole story", "seventeen", "identified cause"):
    check(gone not in md, f"gone: '{gone}'")
check("**Why: our explanation.**" in disc, "'Why: our explanation.'")
check("One observation fits this explanation." in disc, "'One observation fits this explanation.'")
check("With only two such photos this is consistent with the profile being the cause, not proof of it; "
      "the direct test (repainting the same photos with the profile forced) was not run, because the "
      "method was frozen." in disc, "two photos: consistent with, not proof")
check("We assumed the style classifier relies mainly on texture and brush shape, but we did not test "
      "this; if it does use colour, this explanation is incomplete." in disc, "classifier assumption stated as untested")
check("luminance only" in disc, "SSIM 'luminance only' kept")
check("a classifier whose sensitivity to colour we did not test" in disc, "lesson: classifier not tested for colour")
check(f"saved full runs of the {len(dev)} development pairs shows it picks the `{top}` profile on "
      f"{len(top_dev)} of them, and all {len(top_dev)} of those picks increase the colour distance to the "
      f"painting (our primary style measure) compared with the baseline settings, by between "
      f"{min(top_dev):+.4f} and {max(top_dev):+.4f}." in disc, "development warning sign, computed")
check("before freezing, is the real lesson of this part." in disc, "the real lesson")
check(f"SSIM, one of the two terms, does rise (better on {ev['summary']['ssim_content']['improved_on_n_images']} of {n})" in disc
      and f"its mean falls slightly ({tp['baseline_mean']:.3f} to {tp['enhanced_mean']:.3f}) and it is higher "
      f"for the enhanced output on only {tp_up} of {n} photos" in disc
      and "The objective improved because SSIM rose, not because the classifier became more confident." in disc,
      "search's own numbers described correctly")
check("SSIM term dominates" not in md, "no 'SSIM term dominates' claim")
check(f"It picked the one profile that suppresses the colour-carrying layers on {profiles.count(top)} of {n} images." in disc,
      "§2.6 profile count computed")
check(f"On {profiles.count(top)} of the {n} it picked the same layer profile (`{top}`), and that concentration "
      f"is our main explanation for the result (§2.6)." in md, "§2.5 profile count computed, 'our main explanation'")
check("and we did not test whether it contributes to the differences reported below" in md, "§2.4 confound not claimed harmless")
src = (ROOT / "src" / "build_report.py").read_text()
check("17 of 20" not in src and "seventeen" not in src and "five of them" not in src
      and "0.166" not in src and "0.0011" not in src, "no count typed into build_report.py")
print("RS-02:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
