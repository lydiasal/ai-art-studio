"""Check for R-50: the build no longer claims that every report number comes from a file.

Reads src/build_report.py's module docstring and notebooks/README.md (stdlib only, read-only).
PASS when neither repeats the false claim and both say that a few numbers are written into
build_report.py's text.
"""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
doc = " ".join(ast.get_docstring(ast.parse((ROOT / "src/build_report.py").read_text())).split())
nb = " ".join((ROOT / "notebooks/README.md").read_text().split())

TRUE = "Most numbers are read from the JSON results; a few are written into the text of"
checks = [
    ("build_report.py docstring drops 'every number comes from a file'", "every number comes from a file" not in doc),
    ("build_report.py docstring says a few numbers are typed in its text", TRUE in doc),
    ("notebooks/README.md drops 'no number in the report is typed in by hand'", "typed in by hand" not in nb),
    ("notebooks/README.md says a few numbers are typed in build_report.py", TRUE in nb),
]
fail = 0
for name, ok in checks:
    print(("PASS  " if ok else "FAIL  ") + name)
    fail |= not ok
sys.exit(fail)
