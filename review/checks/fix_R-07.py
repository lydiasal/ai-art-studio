"""Check for R-07: §3.3 has no invented 0.729, says how the tag weight was really chosen, and
drops the wrong held-out history terms.

Numbers are recomputed from reports/feature_b_results.json. The report is built in a temporary
copy of the repo (no .git, review/, *.pt or data/) and only Part 3 is read. Also checks the
figure code's labels and the README Part 3 bullet.

    python3 -I review/checks/fix_R-07.py
"""
import json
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


fb = json.loads((ROOT / "reports" / "feature_b_results.json").read_text())
gap = fb["grids"]["diagonal_head_in_sample_vs_cv"]
fin = fb["heldout"]["final_all_candidates"]
cv = fb["dev_cv"]
n_tw, n_dec = len(fb["grids"]["tag_weight"]), len(fb["grids"]["fusion_weight_decay"])
f4 = lambda v: f"{v:.4f}"  # noqa: E731  (the report's num())

check("0.729" not in (ROOT / "src" / "build_report.py").read_text(), "build_report.py no longer types 0.729")
md = build_report()
p3 = md.split("## Part 3")[1].split("## Part 4")[0] if "## Part 3" in md else ""
check("0.729" not in p3 and "against the baseline's 0.791" not in p3, "the invented 0.729 sentence is gone")
check(f"The first version's results were not saved. In the saved run, a head of the same design refitted on all "
      f"{gap['n_training_queries']} development queries scores nDCG@5 {f4(gap['in_sample_dev_ndcg_at_5'])} on "
      f"those queries, but {f4(gap['cross_validated_dev_ndcg_at_5'])} under 5-fold cross-validation." in p3,
      "0.9752 labelled as the saved run's in-sample refit, with its CV score")
check(f"Under cross-validation it also scores below raw CLIP ({f4(gap['cross_validated_dev_ndcg_at_5'])} against "
      f"{f4(cv['baseline']['ndcg_at_5'])}), and on the `final` split, where it was scored for the ablation only, "
      f"it scores {f4(fin['diagonal_head_512']['ndcg_at_5'])} against {f4(fin['baseline']['ndcg_at_5'])} (§3.4)."
      in p3 and "split either" not in p3, "head vs raw CLIP under CV (dev_cv.baseline) and on `final`")
check("which scores every *trained* configuration (the fusion ranker and the head)" in p3
      and "are simply averaged over all 20 development queries" in p3, "trained vs untrained selection stated")
check(f"the tag weight (best of {n_tw}) and the fusion ranker's weight decay (best of {n_dec}), so those two "
      f"scores are optimistic." in p3 and "slightly optimistic" not in p3, "best-of-6 and best-of-5 picks marked optimistic")
check("That picked the 512-parameter diagonal head." in p3, "the draft's first-run account is kept (open question T12)")
check("A third split of 20 new queries was added as a further test set." in p3
      and "already been used once to *detect*" not in p3, "third split stated without the T12 history")
q = json.loads((ROOT / "eval" / "feature_b_queries.json").read_text())
check("flawed protocol" in q["splits"]["test"]
      and "`eval/feature_b_queries.json` records that it was first scored under the earlier protocol, so it is not "
          "a clean estimate." in p3, "test split: not clean, citing the queries file")
check("(reported for transparency; first scored under the earlier protocol)" in p3
      and "already used once" not in p3, "§3.4 test role")
for phrase in ("negative control", "never been scored under any protocol", "every decision is made here",
               "scored once", "freshly written", "the evidence that the cross-validation fix was necessary",
               "selected by cross-validated"):
    check(phrase not in p3, f"gone: '{phrase}'")
check("| configuration | parameters fitted | dev nDCG@5 (5-fold CV if trained, else dev mean) | "
      "s.d. across 5 folds |" in p3 and f"1 (picked from {n_tw} values)" in p3, "dev table labels")
check("selected by the highest development nDCG@5 (see §3.3)" in p3, "§3.4 selection wording")
check("against held-out `final` scores" in p3 and "in the saved run" in p3, "figure caption")
lim = f"Its development advantage over ensembling is small ({f4(cv['ensemble_tag_blend']['ndcg_at_5'])} " \
      f"against {f4(cv['prompt_ensemble']['ndcg_at_5'])}) and comes from a best-of-{n_tw} pick"
check("**How the tag weight was chosen.**" in p3 and lim in p3, "§3.6 limitation with the dev numbers")
check("spread across folds" not in p3 and "s.d. about" not in p3, "no fold-spread comparison")
figs = (ROOT / "src" / "build_figures.py").read_text()
check("what the flawed protocol saw" not in figs and "in-sample dev fit (saved run)" in figs
      and "CV if trained, else dev mean" in figs and "bbox_to_anchor" in figs, "figure labels and legend outside")
readme = " ".join((ROOT / "README.md").read_text().split())
check("The single tag weight has nothing to train and is picked on all 20 dev queries." in readme
      and "report §3.3 describes the three splits and why `test` is not a clean estimate." in readme
      and "explains why a third split" not in readme and "the `about` note" not in readme,
      "README Part 3 bullet points to §3.3 only")
print("R-07:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
