"""Check for R-23: the duplicate check covers all pairs and the test split, from a submitted script.

1. `src/check_duplicates.py` exists and its output `reports/duplicates_check.json` is committed,
   self-consistent, and free of absolute paths.
2. Builds the report in a temporary copy of the repo (no .git, review/, *.pt or data/) and
   checks that §1.1 states the block shortcut and its 400 cap, the all-pairs result and the
   trainval/test duplicates with the accuracy change, every number taken from that JSON.

    python3 -I review/checks/fix_R-23.py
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


script = ROOT / "src" / "check_duplicates.py"
out = ROOT / "reports" / "duplicates_check.json"
check(script.is_file(), "src/check_duplicates.py exists")
check(out.is_file(), "reports/duplicates_check.json is committed")
if not (script.is_file() and out.is_file()):
    print("R-23: FAIL")
    sys.exit(1)

raw = out.read_text()
check("/Users/" not in raw and "/private/" not in raw and "\\\\" not in raw, "no absolute paths in the JSON")
d = json.loads(raw)
tv, tt, acc = d["trainval"], d["trainval_test"], d["test_accuracy_without_duplicates"]
stats = json.loads((ROOT / "reports" / "pets_dataset_stats.json").read_text())["meta"]["dedup"]
check(d["images"]["total"] == d["images"]["trainval"] + d["images"]["test"] == 7349, "all 7,349 images hashed")
check(tv["split_code_rerun_matches_record"] and tv["split_code_rerun_today"]["groups_with_more_than_one_image"]
      == stats["groups_with_more_than_one_image"], "today's hashes reproduce the recorded groups")
check(tv["all_pairs_groups_equal_split_code_groups"], "all-pairs groups equal the split code's groups")
check(tt["pairs"] == len(tt["pair_list"]) == sum(tt["pairs_by_distance"].values()), "pair counts agree")
check(tt["test_images_with_copy_in_trainval"] == sum(tt["test_images_by_smallest_distance"].values())
      == acc["n_removed"], "duplicated test images counted the same way everywhere")

md = build_report()
check("images within a Hamming distance of 4 were merged" not in md, "old overclaim about the grouping is gone")
check("(blocks shared by more than 400 images are skipped" in md, "states the 400-image block cap")
check(f"An all-pairs check over all {d['images']['total']:,} images" in md
      and f"missed {tv['pairs_missed_by_block_shortcut'] or 'none'} of the {tv['all_pairs']['pairs']} "
          f"near-duplicate pairs inside trainval" in md, "all-pairs trainval result from the JSON")
check(f"**{tt['test_images_with_copy_in_trainval']} test images with a near-identical copy in trainval**" in md,
      "trainval/test duplicate count from the JSON")
for m, label in (("analyzer_baseline", "baseline"), ("analyzer_finetune", "fine-tuned"),
                 ("analyzer_final", "hierarchical")):
    want = f"{acc[m]['all'] * 100:.2f}% to {acc[m]['without_duplicates'] * 100:.2f}% ({label})"
    check(want in md, f"accuracy change stated: {want}")
right = {acc[m]["correct_on_duplicates"] for m in ("analyzer_baseline", "analyzer_finetune", "analyzer_final")}
check(len(right) == 1 and f"Removing them (each model gets {next(iter(right))} of the {acc['n_removed']} right) "
      f"changes test accuracy" in md, "states how many duplicates each model gets right")
check("We did not re-split, because that would mean retraining." in md, "says why there is no re-split")
print("R-23:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
