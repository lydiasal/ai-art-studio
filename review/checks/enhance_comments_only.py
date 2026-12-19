"""Proves that the change to src/enhance.py after the final evaluation touched comments only.

Compares the frozen version (found in git by the SHA-256 in reports/FREEZE.json) with today's file,
after removing docstrings; Python's parser drops the # comments itself.

    python3 review/checks/enhance_comments_only.py
"""
import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAME = "src/enhance.py"


def code(text):
    tree = ast.parse(text)
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(n) is not None:
            n.body = n.body[1:]
    return ast.dump(tree)


git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, check=True).stdout  # noqa: E731
frozen = None
for c in git("log", "--format=%H", "--", NAME).decode().split():
    blob = git("show", f"{c}:{NAME}")
    if hashlib.sha256(blob).hexdigest() in (ROOT / "reports" / "FREEZE.json").read_text():
        frozen = blob.decode()
        break
if frozen is None:
    sys.exit("FAIL  no version in git matches reports/FREEZE.json")
now = (ROOT / NAME).read_text()
same = code(frozen) == code(now)
print(f"{'PASS' if same else 'FAIL'}  code identical without comments; text {'unchanged' if frozen == now else 'changed'}")
sys.exit(not same)
