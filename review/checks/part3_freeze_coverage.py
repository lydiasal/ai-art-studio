"""Check 6: which Part 3 inputs does the latest freeze record (reports/FREEZE_after_review_fixes.json)
cover, and do the covered ones still match? curator.pt is a Git LFS pointer here, so its real
bytes cannot be hashed; the pointer's oid is compared instead. Read-only."""
import hashlib, json
from part3_common import ROOT

rec = json.loads((ROOT / "reports" / "FREEZE_after_review_fixes.json").read_text())
files = rec["files"]
print("freeze record:", rec["recorded_at_utc"])
PART3 = ["student/checkpoints/curator.pt", "eval/feature_b_queries.json", "materials/styles/manifest.json",
         "src/curator.py", "src/run_feature_b.py", "src/analysis_part3.py", "reports/feature_b_results.json",
         "reports/part3_analysis.json"]
for rel in PART3:
    p = ROOT / rel
    raw = p.read_bytes()
    if raw.startswith(b"version https://git-lfs"):
        oid = [l.split(":", 1)[1] for l in raw.decode().splitlines() if l.startswith("oid sha256:")][0]
        cur, note = oid, "(LFS pointer oid; real weights not here)"
    else:
        cur, note = hashlib.sha256(raw).hexdigest(), ""
    if rel in files:
        print(f"   {rel:38s} covered, {'MATCH' if files[rel]['sha256'] == cur else 'DIFFERS'} {note}")
    else:
        print(f"   {rel:38s} NOT in freeze record; current sha256 {cur[:16]}... {note}")
