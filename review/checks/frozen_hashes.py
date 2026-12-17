"""Our own fingerprint list of the frozen files (R-24), recorded before Stage 3 and checked after every merge.

Why our own: the draft's `src.freeze_evidence` overwrites its record when run without --verify,
and FREEZE.json already differs from the current files. This script only ever writes
review/frozen-hashes.json, and only with `record`.

Groups
  a  frozen, never changes: every file in FREEZE_after_review_fixes.json, the 8 .pt files
     (their Git LFS oid = the real file's SHA-256), student/checkpoints/*.json, the painting
     gallery, src/models.py, the Feature B results and queries, and the FREEZE records themselves
  b  code where only comments may change: compared as an AST with docstrings removed
  c  derived Part 3 analysis: may gain keys after an approved rerun, but existing values stay
  d  every other result JSON in reports/: may change only with May's approval (CHANGES.md);
     a change here is listed, not failed

Usage (stdlib only, read-only except `record`):
    python3 review/checks/frozen_hashes.py record               # once, before Stage 3
    python3 review/checks/frozen_hashes.py verify               # after every merge; exit 1 if a or b or c broke
    python3 review/checks/frozen_hashes.py verify --weights DIR # also hash the real .pt files in DIR
"""
import ast
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECORD = ROOT / "review" / "frozen-hashes.json"

GROUP_B = ["src/curator.py", "src/run_feature_b.py"]
GROUP_C = ["reports/part3_analysis.json"]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fingerprint(p: Path) -> str:
    """For a Git LFS pointer, the oid it names; otherwise the file's own SHA-256."""
    head = p.read_bytes()[:200]
    if head.startswith(b"version https://git-lfs"):
        for line in head.decode().splitlines():
            if line.startswith("oid sha256:"):
                return line.split(":", 1)[1]
    return sha256(p)


def ast_fingerprint(p: Path) -> str:
    tree = ast.parse(p.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                and isinstance(getattr(body[0], "value", None), ast.Constant) \
                and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def flatten(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, f"{prefix}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from flatten(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def group_a() -> list[str]:
    freeze = json.loads((ROOT / "reports/FREEZE_after_review_fixes.json").read_text())
    files = set(freeze["files"])
    files |= {str(p.relative_to(ROOT)) for p in (ROOT / "student/checkpoints").glob("*.pt")}
    files |= {str(p.relative_to(ROOT)) for p in (ROOT / "student/checkpoints").glob("*.json")}
    files |= {str(p.relative_to(ROOT)) for p in (ROOT / "materials/styles").iterdir() if p.is_file()}
    files |= {str(p.relative_to(ROOT)) for p in (ROOT / "reports").glob("FREEZE*.json")}
    files |= {"src/models.py", "reports/feature_b_results.json", "eval/feature_b_queries.json"}
    return sorted(files)


def group_d(exclude: set[str]) -> list[str]:
    return sorted(str(p.relative_to(ROOT)) for p in (ROOT / "reports").glob("*.json")
                  if str(p.relative_to(ROOT)) not in exclude)


def record() -> None:
    a = group_a()
    out = {
        "recorded_on": "the review branch before Stage 3",
        "a": {f: fingerprint(ROOT / f) for f in a},
        "b": {f: ast_fingerprint(ROOT / f) for f in GROUP_B},
        "c": {f: dict(flatten(json.loads((ROOT / f).read_text()))) for f in GROUP_C},
        "d": {f: sha256(ROOT / f) for f in group_d(set(a) | set(GROUP_C))},
    }
    RECORD.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"recorded {len(out['a'])} frozen files, {len(out['b'])} code files, "
          f"{len(out['c'])} derived file, {len(out['d'])} result files -> {RECORD.relative_to(ROOT)}")


def verify(weights: Path | None) -> int:
    rec = json.loads(RECORD.read_text())
    broken, changed = [], []
    for f, h in rec["a"].items():
        p = ROOT / f
        if not p.exists():
            broken.append(f"a  missing        {f}")
        elif fingerprint(p) != h:
            broken.append(f"a  CHANGED        {f}")
    for f, h in rec["b"].items():
        if ast_fingerprint(ROOT / f) != h:
            broken.append(f"b  CODE CHANGED   {f} (more than comments or docstrings)")
    for f, old in rec["c"].items():
        new = dict(flatten(json.loads((ROOT / f).read_text())))
        for k, v in old.items():
            if new.get(k, "<missing>") != v:
                broken.append(f"c  VALUE CHANGED  {f} {k}: {v!r} -> {new.get(k, '<missing>')!r}")
    for f, h in rec["d"].items():
        p = ROOT / f
        if not p.exists() or sha256(p) != h:
            changed.append(f"d  changed        {f} (needs May's approval and a CHANGES.md line)")
    if weights:
        for f, h in rec["a"].items():
            if f.endswith(".pt"):
                real = weights / Path(f).name
                status = "ok" if real.exists() and sha256(real) == h else "MISMATCH or missing"
                if status != "ok":
                    broken.append(f"a  REAL WEIGHT {status}: {real}")
    for line in broken + changed:
        print(line)
    print(f"{len(rec['a'])} frozen, {len(rec['b'])} code, {len(rec['c'])} derived, {len(rec['d'])} result files checked: "
          f"{'FAIL' if broken else 'PASS'} ({len(broken)} broken, {len(changed)} result files changed)")
    return 1 if broken else 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "record":
        record()
    elif len(sys.argv) >= 2 and sys.argv[1] == "verify":
        w = Path(sys.argv[sys.argv.index("--weights") + 1]) if "--weights" in sys.argv else None
        sys.exit(verify(w))
    else:
        print(__doc__)
        sys.exit(2)
