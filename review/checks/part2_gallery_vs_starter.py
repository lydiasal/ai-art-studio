"""Part 2 review check (read-only): is the painting gallery byte-identical to the
course starter kit's? Also prints where the starter says the paintings come from.

Usage: python3 review/checks/part2_gallery_vs_starter.py "<repo root>" "<starter root>"
"""
import hashlib, json, sys
from pathlib import Path

team, starter = Path(sys.argv[1]), Path(sys.argv[2])
t = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (team / "materials/styles").iterdir() if p.is_file()}
s = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (starter / "materials/styles").iterdir() if p.is_file()}
same = sorted(n for n in t if s.get(n) == t[n])
diff = sorted(n for n in t if n in s and s[n] != t[n])
only_team = sorted(set(t) - set(s)); only_starter = sorted(set(s) - set(t))
print(f"team files {len(t)}, starter files {len(s)}")
print(f"byte-identical: {len(same)}; differ: {diff or 'none'}; only in team: {only_team or 'none'}; only in starter: {only_starter or 'none'}")
for line in (starter / "DATA.md").read_text().splitlines():
    if "bundled images" in line:
        print("starter DATA.md:", line[:220])
m = json.loads((team / "materials/styles/manifest.json").read_text())
print("manifest source fields (first 2):", [x["source"] for x in m][:2])
