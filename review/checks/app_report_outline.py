"""Check REPORT.md against the assignment's Part 4 outline, the cover, citations and links.
Read-only, stdlib only.

BLINDING: prints only whether a pattern is found, the line numbers and the section
heading, never the matched text.

Usage: python3 review/checks/app_report_outline.py <team repo root>
"""
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
lines = (root / "reports" / "REPORT.md").read_text(encoding="utf-8").splitlines()


def section(i: int) -> str:
    for j in range(i, -1, -1):
        if lines[j].startswith("#"):
            return lines[j].lstrip("# ").strip()[:45]
    return "(top)"


def find(pattern: str, first_n: int | None = None) -> list[int]:
    rng = lines[:first_n] if first_n else lines
    return [i for i, l in enumerate(rng) if re.search(pattern, l, re.I)]


def report(label: str, pattern: str, first_n: int | None = None) -> None:
    idx = find(pattern, first_n)
    where = sorted({f"{section(i)}" for i in idx})[:4]
    print(f"   [{'found' if idx else 'MISSING':7s}] {label:58s} lines {[i + 1 for i in idx][:6]} {where}")


print("== cover (first 6 lines) ==")
report("course name or number", r"Introduction to Deep Learning|0368|course", 6)
report("Tel Aviv University", r"Tel Aviv|TAU", 6)
report("student names", r"\bby\b|authors?|students?:", 6)
report("student IDs (9 digits)", r"\b\d{9}\b", 6)
report("Moodle group", r"group\s*\d+", 6)
report("date", r"20\d\d-\d\d-\d\d|December|January", 6)

print("\n== statement of what was reused and what was built, per part ==")
report("explicit reuse statement", r"\breuse|\breused|taken from the starter|starter code")
report("'implemented ourselves / built by us' statement", r"we (implemented|built|wrote)|our own|ourselves")
report("pretrained ResNet-18 named", r"ResNet-18.*pretrained|pretrained.*ResNet")
report("pretrained VGG-19 named", r"VGG-19")
report("pretrained CLIP checkpoint named (ViT-B-32 / openai)", r"ViT-B-32|openai")
report("course-supplied 20-painting gallery named as given", r"supplied|provided|starter|materials/styles")

print("\n== citations ==")
report("References / Bibliography section", r"^#+\s*(references|bibliography|sources)")
report("Oxford-IIIT Pet citation (Parkhi et al.)", r"Parkhi")
report("Gatys et al. full citation (year/venue)", r"Gatys.*(2015|2016|CVPR|arXiv)")
report("ResNet citation (He et al.)", r"He et al|Deep Residual")
report("VGG citation (Simonyan & Zisserman)", r"Simonyan")
report("ImageNet citation (Deng / Russakovsky)", r"Deng et al|Russakovsky")
report("CLIP citation (Radford et al.)", r"Radford")
report("OpenCLIP named", r"open_clip|OpenCLIP|open-clip")
report("Places365 citation (Zhou et al.)", r"Zhou et al|Places365.*(2017|TPAMI)")
report("Flowers102 citation (Nilsback & Zisserman)", r"Nilsback")
report("painting sources / licence (CC0, museum)", r"CC0|public domain|licen[cs]e|museum")
report("Optuna named", r"Optuna")

print("\n== links ==")
report("any URL", r"https?://")
report("drive link for the trained weights", r"drive\.google|onedrive|dropbox|weights (are|can be) (downloaded|found)")
report("W&B dashboard link", r"wandb\.ai")
report("code/GitHub link", r"github\.com")

print("\n== assignment Part 4 outline (headings or keywords) ==")
items = [
    ("1 dataset, splits, transformations, model", r"Dataset, splits and transforms"),
    ("1 baseline vs fine-tuned on the same test set", r"Baseline and fine-tuned model"),
    ("1 Optuna search space, results, selected", r"search range"),
    ("1 W&B training+validation curves for both models", r"Training and validation curves"),
    ("1 extension: principle, why it suits, implementation", r"^### 1\.5"),
    ("2 implementation, loss functions, layer choices", r"^### 2\.1"),
    ("2 how the baseline was tuned", r"^### 2\.3"),
    ("2 classifier task / data / validation / role", r"^\*\*(Task|Training data|Validation performance|Role in the pipeline)"),
    ("2 shared vs automatically selected settings", r"shared across|selected automatically|per image"),
    ("2 search objective, space, selected settings", r"candidate axis"),
    ("2 comparison on content/style/artifacts (heading only)", r"^### 2\.6"),
    ("2 successes, failures, trade-offs, extra compute (heading)", r"^### 2\.9"),
    ("3 what/why, data, implementation, training", r"^### 3\.[12]"),
    ("3 baseline comparison with metrics", r"^### 3\.4"),
    ("3 success and failure examples, limitations", r"^### 3\.6"),
    ("4 how users interact / how UI calls API / challenges", r"^## Part 4"),
    ("5 visual appendix", r"^## Visual appendix"),
]
for label, pat in items:
    report(label, pat)
n_app = sum(1 for l in lines[[i for i, l in enumerate(lines) if l.startswith("## Visual appendix")][0]:]
            if l.startswith("!["))
print(f"   appendix image blocks: {n_app} (needs 20)")
