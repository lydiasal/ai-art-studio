"""Git LFS pointers, and what tests/run_tests.py would do with them. Read-only, no torch.

1. Every student/checkpoints/*.pt: is it a Git LFS pointer, its oid and real size.
2. Which engine code calls torch.load on a file guarded only by `.is_file()`
   (a pointer passes `.is_file()`, so torch.load gets a text stub).
3. For every test: its Skip guards, the checkpoint files it touches, and whether
   it builds the engine / runs model_card / runs the app. From that, a static
   prediction of SKIP vs FAIL for two situations:
     A. this repo as it is (pointers present, no data/, no eval/content20/)
     B. a zip without the .pt files (data/ and photos still absent)
   This is a reading of the code, not a run: the real outcome is "not checked".

Usage: python3 review/checks/app_lfs_tests.py <team repo root>
"""
import ast
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
ck = root / "student" / "checkpoints"

print("== 1. .pt files ==")
pointers = set()
for p in sorted(ck.glob("*.pt")):
    head = p.read_bytes()[:200].decode("utf-8", "replace")
    is_ptr = head.startswith("version https://git-lfs.github.com/spec/v1")
    oid = re.search(r"oid sha256:([0-9a-f]{64})", head)
    size = re.search(r"size (\d+)", head)
    if is_ptr:
        pointers.add(p.name)
    print(f"{p.name:36s} on disk {p.stat().st_size:5d} B  pointer={is_ptr}  "
          f"real size {int(size.group(1)) / 1e6 if size else float('nan'):8.2f} MB  oid {oid.group(1)[:12] if oid else '-'}")
print("pointer files:", len(pointers))

print("\n== 2. torch.load calls in engine.py and their guard ==")
src = (root / "student" / "engine.py").read_text()
for i, line in enumerate(src.splitlines(), 1):
    if "torch.load" in line:
        print(f"engine.py:{i}: {line.strip()[:100]}")
print("app.py calls engine.model_card() outside _call():",
      bool(re.search(r"^\s+card = engine\.model_card\(\)", (root / "student" / "app.py").read_text(), re.M)))

print("\n== 3. tests: guards and static SKIP/FAIL prediction ==")
tsrc = (root / "tests" / "run_tests.py").read_text()
tree = ast.parse(tsrc)
data_present = (root / "data").is_dir()
eval_present = (root / "eval" / "content20").is_dir()
print(f"data/ present: {data_present}; eval/content20/ present: {eval_present}")

# Per test: the first thing that decides its outcome, read from the code (line numbers
# are checked below so the table cannot drift from the file). Situation A = this repo
# (8 LFS pointers, no data/, no eval/content20/). B = same, but the .pt files removed.
READING = [
    # (test name, line that decides it, A, B)
    ("image_metrics_are_exact_on_identical_images", 'img = _real_photo()', "SKIP no photos", "SKIP no photos"),
    ("image_metrics_degrade_for_a_blurred_copy", 'img = _real_photo()', "SKIP no photos", "SKIP no photos"),
    ("ssim_behaves_like_ssim", 'base = _real_photo()', "SKIP no photos", "SKIP no photos"),
    ("content_metrics_score_one_for_an_untouched_photo", '_real_photo().resize', "SKIP no photos", "SKIP no photos"),
    ("recorded_stats_match_the_actual_splits", 'if not stats_file.is_file():', "FAIL build_splits() needs data/ (download=False)", "same FAIL"),
    ("enhancement_returns_the_candidate_with_the_best_objective", 'StyleScorer(device), policy)', "FAIL torch.load on pointer", "SKIP"),
    ("style_scorer_prefers_the_real_painting_over_a_photograph", 'scorer = StyleScorer(pick_device())', "FAIL torch.load on pointer (before the photo guard)", "SKIP"),
    ("model_card_names_a_part_three_feature", 'card = eng.model_card()', "FAIL torch.load on pointer", "runs: model_card guards each file"),
    ("analyze_subject_returns_the_documented_shape", 'raise Skip("pet images unavailable")', "SKIP no data/", "SKIP"),
    ("analyze_subject_rejects_a_photo_that_is_not_a_pet", 'raise Skip("no development landscape photo")', "SKIP no data/", "SKIP"),
    ("stylize_returns_an_image_and_the_weights_it_was_given", 'out = eng.stylize(', "runs; needs VGG-19 download", "same"),
    ("generate_baseline_and_enhanced_both_return_a_mode", 'raise Skip("frozen policy or style classifier missing")', "FAIL torch.load on pointer", "SKIP"),
    ("generate_falls_back_instead_of_crashing_on_an_unknown_painting", 'raise Skip("no frozen style policy yet")', "FAIL fallback builds the scorer", "FAIL _ckpt raises RuntimeError in the fallback"),
    ("match_style_ranks_gallery_files_and_rejects_an_empty_prompt", 'raise Skip("curator not trained yet")', "FAIL torch.load on pointer", "SKIP"),
    ("streamlit_app_starts_and_renders_every_tab", 'at.run()', "FAIL app.py:685 model_card()", "runs"),
    ("streamlit_app_runs_the_subject_tab_end_to_end", 'raise Skip("analyzer not trained yet")', "FAIL app.py:685 model_card()", "SKIP"),
    ("streamlit_app_runs_the_curator_feature_end_to_end", 'raise Skip("curator not trained yet")', "FAIL app.py:685 model_card()", "SKIP"),
    ("evaluation_photos_are_never_training_data", 'raise Skip("no evaluation photos present")', "SKIP", "SKIP"),
    ("development_content_is_disjoint_from_the_evaluation_photos", 'raise Skip("development content not built")', "SKIP", "SKIP"),
    ("splits_are_disjoint_and_cover_every_class", 'raise Skip("run `python -m src.data_pets` first")', "SKIP", "SKIP"),
    ("breed_to_species_table_is_complete", 'raise Skip("dataset not prepared")', "SKIP", "SKIP"),
]
funcs = {fn.name: fn for fn in tree.body if isinstance(fn, ast.FunctionDef)}
print(f"{'test':62s} {'line':>5s}  {'A: repo as is':52s} B: zip without .pt")
for name, anchor, a, b in READING:
    fn = funcs.get(name)
    seg = ast.get_source_segment(tsrc, fn) if fn else ""
    ok = anchor in seg
    line = fn.lineno + seg[: seg.index(anchor)].count("\n") if ok else -1
    print(f"{name:62s} {line:5d}  {a:52s} {b}" + ("" if ok else "   !! anchor not found"))
n_tests = sum(1 for fn in tree.body if isinstance(fn, ast.FunctionDef) and fn.decorator_list
              and getattr(getattr(fn.decorator_list[0], "func", None), "id", "") == "test")
print(f"\ntests in file: {n_tests}; listed above: {len(READING)}; the rest need no trained file and no data")
fa = sum(r[2].startswith("FAIL") for r in READING); sa = sum(r[2].startswith("SKIP") for r in READING)
fb = sum(r[3].startswith(("FAIL", "same FAIL")) for r in READING); sb = sum(r[3].startswith("SKIP") for r in READING)
print(f"A: {fa} FAIL, {sa} SKIP   B: {fb} FAIL, {sb} SKIP   (a reading of the code, not a run)")
print("\nThe runner's docstring promises: 'Tests whose checkpoints do not exist yet report SKIP rather than failing.'",
      "->", "report SKIP rather than failing" in tsrc)
print("No saved test output exists in the repo:",
      not any("test" in p.name and p.suffix in (".log", ".txt") for p in root.rglob("*") if ".git" not in p.parts))
