"""Scan every tracked text file for secrets, personal paths and personal names. Read-only.

Prints file:line for each hit. Hex digests inside JSON results (sha1/sha256/oid)
are expected and are not counted as secrets. review/ is scanned separately because
it never goes in the zip.

Usage: python3 review/checks/app_secrets_paths.py <team repo root>
"""
import re
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
files = subprocess.run(["git", "-C", str(root), "ls-files"], capture_output=True, text=True,
                       check=True).stdout.splitlines()

PATTERNS = {
    "absolute user path": re.compile(r"(/Users/[A-Za-z]|/home/[A-Za-z]|[A-Z]:\\\\Users|~/(?!\.cache))"),
    "tmp path": re.compile(r"/tmp/|/private/tmp"),
    "api key / token word": re.compile(r"(?i)(api[_-]?key|secret|password|passwd|token)\s*[=:]\s*['\"][^'\"]{6,}"),
    "WANDB key env set in code": re.compile(r"WANDB_API_KEY\s*="),
    "40-hex (W&B key shape)": re.compile(r"\b[0-9a-f]{40}\b"),
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}"),
    "github handle / name": re.compile(r"(?i)lydiasal|mayraviv|benmoshe|\blydia\b|\badi\b"),
    "wandb entity": re.compile(r"entity\s*="),
}
TEXT = (".py", ".sh", ".md", ".txt", ".json", ".toml", ".cfg", ".yaml", ".yml", "")

hits = {k: [] for k in PATTERNS}
for rel in files:
    p = root / rel
    if p.suffix not in TEXT or not p.is_file() or p.stat().st_size > 5_000_000:
        continue
    try:
        text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        continue
    for i, line in enumerate(text.splitlines(), 1):
        for name, pat in PATTERNS.items():
            if not pat.search(line):
                continue
            if name == "40-hex (W&B key shape)" and p.suffix == ".json":
                continue  # sha1 digests in result files
            if name == "40-hex (W&B key shape)" and "sha" in line.lower():
                continue
            hits[name].append(f"{rel}:{i}: {line.strip()[:110]}")

for name, rows in hits.items():
    inside = [r for r in rows if not r.startswith("review/")]
    review = len(rows) - len(inside)
    print(f"== {name}: {len(inside)} outside review/ ({review} inside review/) ==")
    for r in inside[:25]:
        print("   ", r)

pdf = root / "reports" / "REPORT.pdf"
if pdf.is_file():
    raw = pdf.read_bytes()
    print("\n== REPORT.pdf metadata ==")
    for key in (b"/Title", b"/Author", b"/Creator", b"/Producer", b"/CreationDate"):
        m = re.search(re.escape(key) + rb"\s*\(([^)]{0,120})\)", raw)
        print(f"   {key.decode():14s} {m.group(1).decode('latin-1') if m else '-'}")
    print("   '/Users/' in PDF bytes:", b"/Users/" in raw, "| 'file://' in PDF bytes:", b"file://" in raw)
