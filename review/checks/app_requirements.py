"""Third-party imports in the tracked code vs requirements.txt vs the course environment.
Read-only, stdlib only.

Usage: python3 review/checks/app_requirements.py <team repo root> <starter repo root>
"""
import ast
import re
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
starter = Path(sys.argv[2])
STDLIB = set(sys.stdlib_module_names)
LOCAL = {"src", "engine", "tests"}
PIP = {"PIL": "pillow", "cv2": "opencv-python-headless", "sklearn": "scikit-learn",
       "open_clip": "open-clip-torch", "skimage": "scikit-image", "yaml": "pyyaml"}

files = [f for f in subprocess.run(["git", "-C", str(root), "ls-files", "*.py"], capture_output=True,
                                   text=True, check=True).stdout.splitlines()
         if not f.startswith("review/")]
uses: dict[str, set] = {}
for rel in files:
    tree = ast.parse((root / rel).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        mods = []
        if isinstance(node, ast.Import):
            mods = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mods = [node.module.split(".")[0]]
        for m in mods:
            if m not in STDLIB and m not in LOCAL and m != "__future__":
                uses.setdefault(PIP.get(m, m), set()).add(rel)

req = {l.strip().lower() for l in (root / "requirements.txt").read_text().splitlines()
       if l.strip() and not l.startswith("#")}
tau_text = (starter / "requirements-TAU-Compute-2026-27-with-tools.txt").read_text()
tau = {re.split(r"[=<>\[ ]", l.strip())[0].lower() for l in tau_text.splitlines()
       if l.strip() and not l.startswith("#")}

print(f"{'package':26s} {'in requirements.txt':20s} {'in course env':14s} used by")
for pkg in sorted(uses):
    print(f"{pkg:26s} {str(pkg.lower() in req):20s} {str(pkg.lower() in tau):14s} "
          f"{len(uses[pkg])} files, e.g. {sorted(uses[pkg])[:3]}")
print("\nin requirements.txt but never imported:", sorted(p for p in req if p not in {u.lower() for u in uses}))
print("pins in the course env:", re.findall(r"^(torch\S*|torchvision\S*|torchaudio\S*)$", tau_text, re.M))
print("course interpreter:", re.search(r"Interpreter: (.+)", tau_text).group(1))
print("course env OS:", re.search(r"Environment: (.+)", tau_text).group(1))
print("requirements.txt points to a file 'in this folder':",
      "in this folder" in (root / "requirements.txt").read_text(),
      "| that file is in the repo:", (root / "requirements-TAU-Compute-2026-27-with-tools.txt").exists())
fr = (root / "reports" / "FREEZE_after_review_fixes.json").read_text()
print("python recorded by the freeze:", re.search(r'"python": "([^"]+)"', fr).group(1),
      "| torch version recorded anywhere in reports/:",
      any("torch_version" in p.read_text(errors="ignore") or '"torch":' in p.read_text(errors="ignore")
          for p in (root / "reports").glob("*.json")))
readme = (root / "README.md").read_text()
print("README states:", re.search(r"Python [\d.]+, PyTorch [\d.]+", readme).group(0))
print("README commands use POSIX paths (./.venv/bin/python):", "./.venv/bin/python" in readme)
