"""Part 2 review check (read-only, no torch): did the 20 final photos get read by
anything other than the final evaluation, or shape a design choice?

Searches code for references to the evaluation folder and for comments that tie a
design choice to the evaluation photos; prints the photo sizes from the manifest
and what the frozen geometry rule (nst.load_tensor) does to them. If
eval/content20/ is present it also checks each file's SHA-1 against the manifest.
Says nothing about results.

Usage: python3 review/checks/part2_heldout_reads.py "<repo root>"
"""
import hashlib, json, re, sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])
targets = [*sorted((root / "src").glob("*.py")), *sorted((root / "student").glob("*.py")),
           *sorted((root / "tests").glob("*.py")), root / "run_all.sh",
           *sorted((root / "notebooks").glob("*"))]
pat_read = re.compile(r"content20|EVAL20")
pat_shape = re.compile(r"945x2048|evaluation photograph|mirror the final evaluation|same subject families as the final", re.I)
print("== code lines that name the 20-photo folder ==")
for f in targets:
    if not f.is_file():
        continue
    for i, line in enumerate(f.read_text(errors="ignore").splitlines(), 1):
        if pat_read.search(line):
            print(f"  {f.relative_to(root)}:{i}: {line.strip()[:110]}")
print("\n== comments/docstrings that tie a design choice to the 20 photos ==")
for f in targets:
    if not f.is_file() or f.suffix != ".py":
        continue
    for i, line in enumerate(f.read_text(errors="ignore").splitlines(), 1):
        if pat_shape.search(line):
            print(f"  {f.relative_to(root)}:{i}: {line.strip()[:110]}")

man = json.loads((root / "eval/content20_manifest.json").read_text())
sizes = Counter((m["width"], m["height"]) for m in man)
print("\n== photo sizes in eval/content20_manifest.json ==")
print("  ", dict(sizes))
print("   max width:", max(m["width"] for m in man), " max long side:", max(max(m["width"], m["height"]) for m in man))
# nst.load_tensor geometry: short side -> 384, long side capped at round(384*1.6)
w, h = 945, 2048
short, cap = 384, round(384 * 1.6)
long_after = round(h * short / w)
print(f"\n== nst.load_tensor on a {w}x{h} photo ==\n   resize -> {short}x{long_after}; cap {cap}; "
      f"kept {min(cap, long_after)}/{long_after} = {min(cap, long_after)/long_after:.0%} of the long side")
times = sorted({re.search(r"at (\d+\.\d+)", m["original_name"]).group(1) for m in man if "WhatsApp" in m["original_name"]})
print("\n== WhatsApp file-name times (local clock) ==\n  ", times[0], "...", times[-1],
      " dates:", sorted({re.search(r"(\d{4}-\d{2}-\d{2})", m["original_name"]).group(1) for m in man if "WhatsApp" in m["original_name"]}))
d = root / "eval/content20"
print("\n== eval/content20/ SHA-1 check ==")
if not d.is_dir():
    print("   NOT CHECKED: eval/content20/ is not in this clone")
else:
    bad = [m["file"] for m in man if not (d / m["file"]).is_file()
           or hashlib.sha1((d / m["file"]).read_bytes()).hexdigest() != m["sha1"]]
    print("   all 20 match the manifest" if not bad else f"   MISMATCH or missing: {bad}")
