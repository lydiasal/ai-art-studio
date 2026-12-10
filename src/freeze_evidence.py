"""Record what was frozen, and when, before the 20 personal photos were touched.

The assignment requires the baseline, the classifier and the enhancement
procedure to be frozen before the final evaluation. A claim like that is only
worth something if it can be checked, so this writes a timestamped record with a
SHA-256 digest of every artefact the evaluation depends on. Re-running it after
the evaluation and diffing the digests shows nothing changed in between.

    python -m src.freeze_evidence            # write reports/FREEZE.json
    python -m src.freeze_evidence --verify    # compare against the recorded state
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "FREEZE.json"

ARTEFACTS = [
    "student/checkpoints/style_policy.json",
    "student/checkpoints/style_classifier.pt",
    "student/checkpoints/analyzer_final.pt",
    "student/checkpoints/curator.pt",
    "student/checkpoints/ood.json",
    "src/nst.py",
    "src/enhance.py",
    "src/style_classifier.py",
    "src/run_eval20.py",
    "src/metrics_style.py",
    "eval/content20_manifest.json",
    "eval/feature_b_queries.json",
    "reports/enhance_tuning.json",
    "reports/style_baseline_grid.json",
]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot() -> dict:
    files = {}
    for rel in ARTEFACTS:
        path = ROOT / rel
        files[rel] = {
            "exists": path.is_file(),
            "sha256": digest(path) if path.is_file() else None,
            "bytes": path.stat().st_size if path.is_file() else None,
        }
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                capture_output=True, text=True, timeout=5,
                                check=False).stdout.strip() or None
    except Exception:  # noqa: BLE001
        commit = None
    return {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "purpose": "state of every artefact the final 20-photo evaluation depends on, "
                   "recorded before that evaluation was run",
        "python": sys.version.split()[0],
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "git_commit": commit,
        "files": files,
    }


def main(verify: bool) -> None:
    current = snapshot()
    if not verify:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(current, indent=2))
        missing = [k for k, v in current["files"].items() if not v["exists"]]
        print(f"wrote {OUT} at {current['recorded_at_utc']}")
        for rel, info in current["files"].items():
            mark = info["sha256"][:12] if info["sha256"] else "MISSING"
            print(f"  {mark}  {rel}")
        if missing:
            print(f"\nnote: {len(missing)} artefact(s) not present yet: {missing}")
        return

    if not OUT.is_file():
        raise SystemExit(f"no freeze record at {OUT}; run without --verify first")
    recorded = json.loads(OUT.read_text())
    changed, same, appeared = [], [], []
    for rel, info in current["files"].items():
        before = recorded["files"].get(rel, {})
        if not before.get("exists") and info["exists"]:
            appeared.append(rel)
        elif before.get("sha256") != info["sha256"]:
            changed.append(rel)
        else:
            same.append(rel)
    print(f"freeze recorded at {recorded['recorded_at_utc']}")
    print(f"  unchanged: {len(same)}")
    if appeared:
        print(f"  created after the freeze: {appeared}")
    if changed:
        print(f"  CHANGED after the freeze: {changed}")
    raise SystemExit(1 if changed else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    main(**vars(ap.parse_args()))
