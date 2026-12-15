"""Part 2 review check (read-only, no torch): compare every FREEZE record with each
other and with the files in the repo today.

For .pt files the repo holds Git LFS pointers, so the pointer's `oid sha256:` is
compared instead of the file's own digest. Also lists which Part-2 files the
records do NOT cover.

Usage: python3 review/checks/part2_freeze_diff.py "<repo root>"
"""
import hashlib, json, sys
from pathlib import Path

root = Path(sys.argv[1])
names = ["FREEZE_before_eval_attempt1", "FREEZE_before_eval", "FREEZE",
         "FREEZE_after_analysis", "FREEZE_after_review_fixes"]
recs = {n: json.loads((root / "reports" / f"{n}.json").read_text()) for n in names}

def now_digest(rel):
    p = root / rel
    if not p.is_file():
        return None
    head = p.read_bytes()[:200]
    if head.startswith(b"version https://git-lfs"):
        for line in head.decode().splitlines():
            if line.startswith("oid sha256:"):
                return line.split(":", 1)[1].strip()
    return hashlib.sha256(p.read_bytes()).hexdigest()

print("== records ==")
for n, r in recs.items():
    print(f"{n:28s} {r['recorded_at_utc']}  git_commit={r['git_commit']}  files={len(r['files'])}")

print("\nFREEZE.json byte-identical to FREEZE_before_eval.json:",
      (root/'reports/FREEZE.json').read_bytes() == (root/'reports/FREEZE_before_eval.json').read_bytes())

order = ["FREEZE_before_eval_attempt1", "FREEZE_before_eval", "FREEZE_after_analysis",
         "FREEZE_after_review_fixes"]
print("\n== changes between consecutive records ==")
for a, b in zip(order, order[1:]):
    fa, fb = recs[a]["files"], recs[b]["files"]
    diff = [k for k in fb if fa.get(k, {}).get("sha256") != fb[k]["sha256"]]
    print(f"{a} -> {b}: " + (", ".join(f"{k} ({(fa.get(k,{}).get('sha256') or '-')[:8]} -> {fb[k]['sha256'][:8]})" for k in diff) or "none"))

print("\n== today vs each record (LFS oid used for .pt) ==")
for n in order:
    diff = [k for k, v in recs[n]["files"].items() if now_digest(k) != v["sha256"]]
    print(f"today vs {n}: {diff or 'identical'}")

print("\n== metrics_style.py versions ==")
for n in order:
    print(f"  {n:28s} {recs[n]['files']['src/metrics_style.py']['sha256'][:8]}")
print(f"  {'today':28s} {now_digest('src/metrics_style.py')[:8]}")

part2 = ["src/tune_style.py", "src/tune_enhance.py", "src/validate_screening.py",
         "src/compare_optimizers.py", "src/build_dev_content.py", "src/preference_study.py",
         "src/freeze_evidence.py", "reports/human_candidate_picks.json",
         "reports/screening_validation.json", "reports/optimizer_comparison.json",
         "reports/style_classifier.json", "materials/styles/manifest.json",
         "tests/run_tests.py", "src/models.py", "src/data_pets.py", "student/engine.py"]
covered = set(recs["FREEZE_after_review_fixes"]["files"])
print("\n== Part-2 related files NOT in any FREEZE record ==")
print("  " + ", ".join(p for p in part2 if p not in covered))
paintings = sorted((root / "materials/styles").glob("*.jpg"))
print(f"  plus the {len(paintings)} gallery paintings in materials/styles/ (none hashed)")
