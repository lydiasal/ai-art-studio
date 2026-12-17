"""Check for R-45: tests SKIP (not FAIL) when inputs are missing, and never write a split file.

Run with the course Python:

    python review/checks/fix_R-45.py [--dataset DIR]

DIR is the Oxford-IIIT Pet folder (the one holding images/ and annotations/).
Default: $ART_STUDIO_PETS, else `inputs/data/oxford-iiit-pet` next to the main
checkout. Each case runs tests from `tests/run_tests.py` in a temporary copy of
the repo (no .git, review/ or data/), never in the repo:

  A. no .pt files, no data/ (a zip without weights): the stats test SKIPs.
     The Stage 2 real-weights run had exactly this one FAIL ("Dataset not found").
  B. the dataset linked in, but no data/pets_splits.json: every data test passes
     or SKIPs, and no data/pets_splits.json is written (on `review`,
     build_splits() recomputed the split and wrote one).
  C. the repo's Git LFS pointer files in place of the weights: every test
     guarded on a checkpoint SKIPs instead of failing on torch.load.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FAILS: list[str] = []

RUNNER = r"""
import importlib.util, json, sys
root = sys.argv[1]
spec = importlib.util.spec_from_file_location("run_tests", root + "/tests/run_tests.py")
rt = importlib.util.module_from_spec(spec); spec.loader.exec_module(rt)
fns = {n: f for _, n, f in rt.TESTS}
for name in sys.argv[2:]:
    try:
        fns[name](); status, note = "ok", ""
    except rt.Skip as exc:
        status, note = "SKIP", str(exc)
    except Exception as exc:
        status, note = "FAIL", f"{type(exc).__name__}: {exc}"[:200]
    print(json.dumps([name, status, note]), flush=True)
"""

DATA_TESTS = ["splits_are_disjoint_and_cover_every_class", "duplicate_groups_merges_identical_hashes",  # renamed by R-48
              "recorded_stats_match_the_actual_splits", "breed_to_species_table_is_complete",
              "evaluation_photos_are_never_training_data",
              "development_content_is_disjoint_from_the_evaluation_photos"]
CKPT_TESTS = ["enhancement_returns_the_candidate_with_the_best_objective",
              "style_scorer_prefers_the_real_painting_over_a_photograph",
              "analyze_subject_returns_the_documented_shape",
              "analyze_subject_rejects_a_photo_that_is_not_a_pet",
              "generate_baseline_and_enhanced_both_return_a_mode",
              "match_style_ranks_gallery_files_and_rejects_an_empty_prompt",
              "streamlit_app_runs_the_subject_tab_end_to_end",
              "streamlit_app_runs_the_curator_feature_end_to_end"]


def check(ok: bool, what: str, got: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {what}" + (f"\n      got: {got}" if not ok and got else ""))
    if not ok:
        FAILS.append(what)


def default_dataset() -> Path | None:
    if os.environ.get("ART_STUDIO_PETS"):
        return Path(os.environ["ART_STUDIO_PETS"])
    try:
        common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
        return Path(common).parent.parent / "inputs" / "data" / "oxford-iiit-pet"
    except Exception:  # noqa: BLE001
        return None


def copy_repo(dest: Path, keep_pointers: bool) -> Path:
    pats = [".git", "review", "data", "__pycache__", "outputs", "content20"]
    if not keep_pointers:
        pats.append("*.pt")
    shutil.copytree(REPO, dest, ignore=shutil.ignore_patterns(*pats))
    return dest


def run(root: Path, names: list[str]) -> dict[str, tuple[str, str]]:
    proc = subprocess.run([sys.executable, "-c", RUNNER, str(root), *names], cwd=root,
                          capture_output=True, text=True)
    out = {}
    for line in proc.stdout.splitlines():
        if line.startswith("["):
            name, status, note = json.loads(line)
            out[name] = (status, note)
    if len(out) != len(names):
        check(False, "the test runner ran every requested test", proc.stderr[-600:])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=None)
    args = ap.parse_args()
    dataset = args.dataset or default_dataset()
    with tempfile.TemporaryDirectory() as t:
        # A
        root = copy_repo(Path(t) / "a", keep_pointers=False)
        res = run(root, ["recorded_stats_match_the_actual_splits"])
        status, note = res.get("recorded_stats_match_the_actual_splits", ("?", ""))
        check(status == "SKIP", "A (no weights, no data/): recorded_stats_match_the_actual_splits SKIPs", f"{status} {note}")

        # B
        if dataset is None or not (dataset / "images").is_dir():
            check(False, "B: Oxford-IIIT Pet found (pass --dataset DIR)", str(dataset))
        else:
            root = copy_repo(Path(t) / "b", keep_pointers=False)
            (root / "data" / "oxford_pet").mkdir(parents=True)
            (root / "data" / "oxford_pet" / "oxford-iiit-pet").symlink_to(dataset.resolve())
            res = run(root, DATA_TESTS)
            bad = {n: s for n, s in res.items() if s[0] == "FAIL"}
            check(not bad, "B (dataset, no split file): no data test FAILs", str(bad))
            check(res.get("recorded_stats_match_the_actual_splits", ("?",))[0] == "SKIP",
                  "B: recorded_stats_match_the_actual_splits SKIPs", str(res.get("recorded_stats_match_the_actual_splits")))
            check(not (root / "data" / "pets_splits.json").exists(),
                  "B: no data/pets_splits.json was written")

        # C
        root = copy_repo(Path(t) / "c", keep_pointers=True)
        pointers = [p.name for p in (root / "student" / "checkpoints").glob("*.pt")
                    if p.read_bytes()[:40].startswith(b"version https://git-lfs")]
        check(len(pointers) >= 5, "C: the copy has the Git LFS pointer files", str(pointers))
        res = run(root, CKPT_TESTS)
        not_skipped = {n: s for n, s in res.items() if s[0] != "SKIP"}
        check(not not_skipped, "C (LFS pointers): every checkpoint-guarded test SKIPs", json.dumps(not_skipped, indent=1))

        # docs
        head = (REPO / "tests" / "run_tests.py").read_text()[:1200]
        readme = (REPO / "README.md").read_text()
        check("runs without pytest" in head, "run_tests.py says it runs without pytest")
        check("A full test run needs the\nweights, `data/` and `eval/content20/`; without them those tests SKIP" in readme,
              "README says what a full test run needs")
    print(f"\n{'FAIL' if FAILS else 'PASS'}: R-45 ({len(FAILS)} failing)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
