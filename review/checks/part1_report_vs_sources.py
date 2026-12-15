"""Part 1 check: report sentences against the code, configs and saved JSON they describe.

Read-only, no torch, no network. Prints file:line for every hit so the problem list can cite it.
Usage: python3 review/checks/part1_report_vs_sources.py <repo root>
"""
import hashlib
import json
import re
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
report = (root / "reports/REPORT.md").read_text().splitlines()
PART1_END = next(i for i, l in enumerate(report) if l.startswith("## Part 2"))


def grep(path, pattern, limit=None):
    lines = (root / path).read_text().splitlines()
    hits = [(i + 1, l.strip()) for i, l in enumerate(lines) if re.search(pattern, l)]
    if limit:
        hits = [h for h in hits if h[0] <= limit]
    return hits


def show(title, path, pattern, limit=None):
    hits = grep(path, pattern, limit)
    print(f"   {title}: " + ("NOT FOUND" if not hits else ""))
    for n, l in hits:
        print(f"      {path}:{n}: {l[:150]}")


cfg = {n: json.load(open(root / f"reports/{n}_result.json"))["config"]
       for n in ("analyzer_baseline", "analyzer_finetune", "analyzer_final")}
ood = json.load(open(root / "reports/ood_calibration.json"))
oodj = json.load(open(root / "student/checkpoints/ood.json"))

print("A. Transforms paragraph")
show("report text", "reports/REPORT.md", r"colour jitter|256 px", PART1_END)
for n, c in cfg.items():
    print(f"      {n}: aug = {c['aug']}")
show("what 'light' adds", "src/data_pets.py", r'strength == "standard"')
print(f"      eval resize int(224 * 1.14) = {int(224 * 1.14)}")

print("\nB. Optuna 'completed' count")
show("report text", "reports/REPORT.md", r"completed, .* pruned", PART1_END)
show("source", "src/tune_analyzer.py", r"done = |n_completed")

print("\nC. Species head and rejection")
show("report text", "reports/REPORT.md", r"second rejection signal|second confidence signal|second opinion", PART1_END)
print(f"      ood.json score = {oodj['score']!r}; ood_calibration.json selected = {ood['selected']['score']!r}")
show("score uses breed logits only", "src/calibrate_ood.py", r'"maxlogit_breed":')

print("\nD. Held-out wording")
show("report", "reports/REPORT.md", r"used once", PART1_END)
show("README", "README.md", r"used once|exactly one|read by")
show("test split scored by training script", "src/train_analyzer.py", r"if save_as:|evaluate\(model, dl\[\"test\"\]")
show("test split scored by calibration", "src/calibrate_ood.py", r'PetsSplit\("test"')
show("20 photos read by calibration", "src/calibrate_ood.py", r"EVAL20")

print("\nE. 'Essentially all' sentence")
show("report", "reports/REPORT.md", r"Essentially all", PART1_END)
show("typed in", "src/build_report.py", r"Essentially all")

print("\nF. Open-set operating point on the test split")
sel = ood["selection"]
for k, v in sel.items():
    print(f"      {k:15s} AUROC {v['auroc_val_vs_calib']:.4f}  val TPR {v['calib_tpr']:.3f}  calib FPR {v['calib_fpr']:.3f}")
for k, v in ood["heldout"].items():
    print(f"      held-out {k:38s} TPR {v['tpr']:.4f}  FPR {v['fpr']:.3f}")
lost = round((1 - ood["heldout"]["places_subset_b"]["tpr"]) * 3669)
print(f"      target TPR {ood['protocol']['target_tpr']}; test pets rejected = {lost} of 3669")
show("selection rule", "src/calibrate_ood.py", r"best_score = max")
show("report states the rule?", "reports/REPORT.md", r"highest AUROC|selected by|rule", PART1_END)

print("\nG. ood.json history and the app")
for f in sorted((root / "reports").glob("FREEZE*.json")):
    d = json.load(open(f))
    rec = d["files"]["student/checkpoints/ood.json"] if isinstance(d["files"], dict) else None
    if rec:
        print(f"      {f.name:36s} ood.json sha256 {rec['sha256'][:12]}  {rec['bytes']} B")
print(f"      current ood.json sha256 {hashlib.sha256((root / 'student/checkpoints/ood.json').read_bytes()).hexdigest()[:12]}")
print(f"      current ood.json keys: {sorted(oodj)}")
show("engine reads", "student/engine.py", r"tpr_at_threshold|fpr_at_threshold|MSP <")
show("§1.5 mentions the re-derivation?", "reports/REPORT.md", r"re-derived|interpolat", PART1_END)
show("where it is mentioned", "reports/REPORT.md", r"re-derived")

print("\nH. The 20 personal photos")
pp = ood["personal_photos"]
ranked = sorted(pp, key=lambda p: -p["score"])
print(f"      rejected {sum(p['rejected'] for p in pp)}/{len(pp)}; top two by score: "
      f"{ranked[0]['file']} {ranked[0]['score']:.3f}, {ranked[1]['file']} {ranked[1]['score']:.3f}")
show("descriptions attached by score rank", "src/build_report.py", r"ranked\[0\], \"a small dog|ranked\[1\], \"a person")
show("garbled expectation", "src/calibrate_ood.py", r"expected ~15")

print("\nI. Training setup described in Part 1 of the report?")
for word in ("AdamW", "cosine", "warm-up|warmup", "early stop", "patience", "0\\.3", "label smoothing|label_smoothing",
             "18 epochs|15 epochs", "cross-entropy"):
    hits = [i + 1 for i, l in enumerate(report[:PART1_END]) if re.search(word, l, re.I)]
    print(f"      {word:28s} REPORT.md Part 1 lines: {hits if hits else 'none'}")
print(f"      baseline config: head_lr {cfg['analyzer_baseline']['head_lr']}, epochs {cfg['analyzer_baseline']['epochs']}, "
      f"dropout {cfg['analyzer_baseline']['dropout']}, smoothing {cfg['analyzer_baseline']['label_smoothing']}, "
      f"aug {cfg['analyzer_baseline']['aug']}, wd {cfg['analyzer_baseline']['weight_decay']}, patience {cfg['analyzer_baseline']['patience']}")

print("\nJ. Figures")
show("per-class + confusion figure source", "src/build_figures.py", r"_test_logits\.pt")
show("analysis source (report table)", "src/analysis_part1.py", r'finetuned: str = "analyzer_finetune"')
show("Optuna figure plots pruned values as dots", "src/build_figures.py", r'if t\["value"\] is not None')
show("OOD table/figure label 'baseline msp breed'", "src/calibrate_ood.py", r"baseline_msp_breed_places_subset_b")

print("\nK. Reproduction")
show("command for part1_analysis_hierarchical.json", "run_all.sh", r"part1_analysis_hierarchical|--finetuned")
show("same in README", "README.md", r"part1_analysis_hierarchical|analysis_part1")
show("report reads it", "src/build_report.py", r"part1_analysis_hierarchical")
order = {m: n for n, l in grep("run_all.sh", r"src\.(calibrate_ood|build_dev_content)") for m in [l.split("src.")[1].split()[0]]}
print(f"      run_all.sh order: calibrate_ood at line {order.get('calibrate_ood')}, build_dev_content "
      f"(writes data/dev_content_reserved.json, build_dev_content.py:95) at line {order.get('build_dev_content')}")
show("calibration reads the reserved file", "src/calibrate_ood.py", r"reserved_file = ")
show("Flowers download", "src/calibrate_ood.py", r"download=True")
print(f"      data/pets_splits.json in repo: {(root / 'data/pets_splits.json').is_file()}")
show("toy duplicate test", "tests/run_tests.py", r"def duplicate_groups_never_straddle|hashes = \[\"0\" \* 64")
