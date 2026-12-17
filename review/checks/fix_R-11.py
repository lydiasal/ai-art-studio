"""Check for R-11 (wording only): the species head is not presented as a "second rejection
signal", and the flat-vs-hierarchical sentences give their real sizes.

Builds the report in a temporary copy of the repo (no .git, review/, *.pt or data/) and compares
§1.2 and §1.5 with numbers recomputed here from reports/analyzer_{finetune,final}_result.json,
pets_dataset_stats.json, part1_analysis_hierarchical.json and ood_calibration.json.
(The team's real reason for shipping the hierarchical model, T1, is not checked: it is not written.)

    <course python> -I review/checks/fix_R-11.py
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "reports"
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


load = lambda n: json.loads((R / n).read_text())  # noqa: E731
fine, final = load("analyzer_finetune_result.json"), load("analyzer_final_result.json")
n_val = load("pets_dataset_stats.json")["splits"]["val"]["n_images"]
hier, ood = load("part1_analysis_hierarchical.json"), load("ood_calibration.json")
sel = {k: v["auroc_val_vs_calib"] for k, v in ood["selection"].items()}

md = build_report()
part1 = md.split("## Part 1")[1].split("## Part 2")[0]
for bad in ("second rejection signal", "second confidence signal for rejection",
            "It earns it as a second opinion for rejection", "about 99% of test images"):
    check(bad not in part1, f"gone: '{bad}'")

vb, vh = fine["best"]["val_breed_acc"], final["best"]["val_breed_acc"]
gap = fine["test"]["breed_acc"] - final["test"]["breed_acc"]
check(f"by {round((vb - vh) * n_val)} of {n_val} images ({vb * 100:.1f}% vs {vh * 100:.1f}%); "
      f"we followed the rule" in part1, f"§1.2: validation prefers flat by {round((vb - vh) * n_val)} "
      f"of {n_val} images")
check("reported in §1.5. The app loads it; it adds the species level to the app's answer."
      in part1, "§1.2: neutral wording, 'The app loads it; it adds the species level…'")
sec12 = part1.split("**Which model is")[1].split("\n")[0]
check("because" not in sec12 and "worth the" not in sec12,
      "§1.2 'Which model' paragraph gives no reason for shipping the hierarchical model (T1)")
check("it adds the species level to the app's answer. It costs "
      f"{gap * 100:.2f} points of test breed accuracy against the flat model." in part1,
      f"§1.2: the {gap * 100:.2f}-point test gap is a cost, not the reason")
check(f"already correct on {fine['best']['val_species_acc_from_breed'] * 100:.1f}% of validation "
      f"images" in part1, "§1.5 motivates the design with the validation number, not test")
n_test = hier["test_set_size"]
check(f"({gap * 100:.2f} points, about {round(gap * n_test)} test images; one run of each, so we "
      f"cannot say whether the species loss causes the gap). What it adds is the species level "
      f"in the app's answer. The rejection rule does not use it" in part1,
      f"§1.5: gap = {round(gap * n_test)} test images, no causal claim, not used for rejection")
n_wrong = round((1 - hier["hierarchy"]["species_acc_explicit_head"]) * n_test)
check(f"species head is wrong ({n_wrong} images)" in part1, f"species table: ({n_wrong} images)")
between = all(sel["msp_breed"] < sel[k] < sel["maxlogit_breed"] for k in ("msp_species", "hierarchy_prod"))
check(between and ood["selected"]["score"] == "maxlogit_breed", "JSON: species scores beat softmax, "
      f"lose to max-logit ({sel}); shipped score = {ood['selected']['score']}")
check("The two scores that use it beat the softmax score but not max-logit, so the shipped rule "
      "uses the breed head only." in part1, "§1.5: second-opinion sentence matches the JSON")
print("R-11:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
