"""What a code zip built from the tracked files would contain, and what it would miss. Read-only.

1. Every tracked file (git ls-files = what `git archive` would pack), grouped, with sizes.
2. Files that must NOT be in the zip under the plan's Stage 4 list.
3. Paths that README.md, requirements.txt, REPORT.md, EXPLAINER.md, notebooks/README.md
   or the code name, checked for existence in the repo.
4. Every figure link in REPORT.md resolves to a tracked file.

Usage: python3 review/checks/app_zip_manifest.py <team repo root>
"""
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1])
files = subprocess.run(["git", "-C", str(root), "ls-files"], capture_output=True, text=True,
                       check=True).stdout.splitlines()


def group(rel: str) -> str:
    if rel.startswith("review/"):
        return "review/ (internal)"
    if rel.endswith(".pt"):
        return "LFS pointer .pt"
    if rel.startswith("reports/figures/"):
        return "reports/figures"
    if rel.startswith("reports/"):
        return "reports (JSON, REPORT.md/pdf)"
    if rel.startswith(("src/", "student/", "tests/")) or rel.endswith(".sh"):
        return "code"
    if rel.startswith("materials/"):
        return "materials"
    return "top-level docs/config"


sizes = defaultdict(lambda: [0, 0])
for rel in files:
    g = group(rel)
    sizes[g][0] += 1
    sizes[g][1] += (root / rel).stat().st_size
print("== 1. tracked files by group ==")
for g, (n, b) in sorted(sizes.items()):
    print(f"   {g:32s} {n:4d} files {b / 1e6:7.2f} MB")
print(f"   {'TOTAL':32s} {len(files):4d} files {sum(v[1] for v in sizes.values()) / 1e6:7.2f} MB")

print("\n== 2. tracked files that must stay out of the zip (plan, Stage 4) ==")
bad = [f for f in files if f.startswith("review/") or f.endswith(".pt")]
for f in bad:
    print("   ", f)
print("   also tracked, decide in or out:", [f for f in files if f in
      ("EXPLAINER.md", "CODE_GUIDE.md", ".gitattributes", "reports/REPORT.pdf", "reports/REPORT.md")])
print("   FREEZE records tracked:", [f for f in files if "FREEZE" in f])

print("\n== 3. paths named in the docs and code: present in the repo? ==")
named = {
    "requirements-TAU-Compute-2026-27-with-tools.txt": "requirements.txt:4 ('in this folder')",
    "eval/content20": "README.md:60, run_eval20.py",
    "data": "README.md:65, many scripts",
    "data/dev_content/PROVENANCE.json": "README.md:114",
    "reports/preference_study": "REPORT.md §2.7, EXPLAINER.md:362",
    "reports/preference_study_attempt1": "build_report.py:920, EXPLAINER.md:363",
    "reports/REPORT.html": "README.md:57, run_all.sh:108",
    "wandb": "REPORT.md:56, build_report.py:202",
    "data/pets_splits.json": "tests, build_figures, analysis scripts",
    "reports/human_candidate_picks.json": "README.md:92",
    "CHANGES.md": "plan: change record",
    "student/checkpoints/style_policy.json": "engine.py:93 (app needs it)",
    "student/checkpoints/ood.json": "engine.py:157 (app needs it)",
    "student/outputs": "app.py:194 writes here",
}
for p, where in named.items():
    exists = (root / p).exists()
    tracked = any(f == p or f.startswith(p + "/") for f in files)
    print(f"   {'present' if exists else 'ABSENT ':8s} tracked={str(tracked):5s} {p:52s} named in {where}")

print("\n== 4. REPORT.md figure links ==")
md = (root / "reports" / "REPORT.md").read_text(encoding="utf-8")
links = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md)
missing = [l for l in links if not (root / "reports" / l).is_file()]
print(f"   {len(links)} image links, {len(missing)} missing: {missing}")
urls = sorted(set(re.findall(r"https?://[^\s)>\]]+", md)))
print(f"   URLs in REPORT.md: {urls}")

print("\n== 5. .gitignore against what must never be committed ==")
gi = (root / ".gitignore").read_text().split()
print("   .gitignore lines:", gi)
for must in ("data/", "eval/content20/", "student/checkpoints/*.pt or *.pt", "student/outputs/",
             "reports/preference_study/ballots + key", "*.zip"):
    print("   ", must, "->", "covered" if any(m.strip("*/") and m.strip("*/") in must for m in gi) else "NOT covered")
