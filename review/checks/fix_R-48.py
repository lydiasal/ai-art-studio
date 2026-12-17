"""Check for R-48: stale comments, docstrings and a test name in code that may be edited.

Stdlib only, read-only. Two parts:
  1. each stale phrase is gone and its corrected text is there (FAIL on `review`, PASS after the fix);
  2. the edit is comment-only: for every file except calibrate_ood.py (one print string) and
     tests/run_tests.py (one test renamed), the AST with docstrings removed equals the one at the
     merge base of HEAD and `review` (needs git; SKIP without it). src/curator.py and src/run_feature_b.py are
     also covered by `frozen_hashes.py verify` (group b).
preference_study.py's "coin flip" lines are left to R-02, which rewrites them.
"""
import ast
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def base_text(f):
    """The file at the merge base of HEAD and review (raises without git)."""
    mb = subprocess.run(["git", "-C", str(ROOT), "merge-base", "HEAD", "review"], capture_output=True,
                        text=True, check=True).stdout.strip()
    return subprocess.run(["git", "-C", str(ROOT), "show", f"{mb}:{f}"], capture_output=True,
                          text=True, check=True).stdout


def text(f):
    return (ROOT / f).read_text(encoding="utf-8")


def flat(f):
    return " ".join(text(f).split())


# (file, stale phrase that must be gone, corrected phrase that must be there)
PHRASES = [
    ("src/data_pets.py", "any pair within 4 bits shares one", "any pair within 3 bits shares one; ~10% of 4-bit pairs share none"),
    ("src/data_pets.py", None, "Buckets over 400 are skipped"),
    ("src/calibrate_ood.py", "-logsumexp(logits), the energy score", "logsumexp(logits), the negative energy (Liu et al., 2020)"),
    ("src/calibrate_ood.py", "expected ~15 of 20", None),
    ("CODE_GUIDE.md", "is garbled and does not match the result", "R-48 removed it"),
    ("CODE_GUIDE.md", "the docstring at 352–353 overstates it", "as the docstring (350–354) now says"),
    ("src/analysis_part1.py", '"88.7% to 93%"', '"88.7% to 90.5% on test"'),
    ("src/tune_analyzer.py", None, "counts PRUNED trials too"),
    ("tests/run_tests.py", "def duplicate_groups_never_straddle_a_split", "def duplicate_groups_merges_identical_hashes"),
    ("src/curator.py", "not as the headline result", "this is the frozen configuration (weight 0.1)"),
    ("src/curator.py", "used exactly once, for the final table", "The test split was scored once under an earlier, flawed protocol"),
    ("src/curator.py", "dev-based early stopping", "both were rejected by cross-validation"),
    ("src/curator.py", "Early stopping is on dev nDCG@5", "That is a training-score snapshot, not early stopping on validation data."),
    ("src/run_feature_b.py", "a clean held-out split, scored once, after the protocol was fixed", "already scored once under the flawed protocol"),
    ("src/run_feature_b.py", "tag text (1 parameter)", "(1 weight, picked from a grid on all dev queries)"),
    ("src/analysis_part3.py", "clearly better on the clean", "though its 95% interval includes zero"),
    ("src/analysis_part3.py", "the caveat is closed quantitatively", "The partition does not isolate the tag blend by itself"),
    ("src/tune_enhance.py", "--lambda-content", "This script belongs to the first design (λ, screening). The final objective's μ was not chosen here."),
    ("src/compare_optimizers.py", "the run stalls near its initialisation", "The logged losses do not show a stall"),
    ("src/compare_optimizers.py", "as large as Adam's or larger",
     "on average larger than Adam's (0.337 against 0.301; larger on 2 of the 3 pairs)"),
]

COMMENT_ONLY = ["src/data_pets.py", "src/analysis_part1.py", "src/tune_analyzer.py", "src/curator.py",
                "src/run_feature_b.py", "src/analysis_part3.py", "src/tune_enhance.py",
                "src/compare_optimizers.py"]


def ast_fp(src: str) -> str:
    tree = ast.parse(src)
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                and isinstance(getattr(body[0], "value", None), ast.Constant) \
                and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


fail = 0
for f, old, new in PHRASES:
    s = flat(f)
    if old is not None:
        ok = old not in s
        print(("PASS  " if ok else "FAIL  ") + f"{f}: stale '{old}' gone")
        fail |= not ok
    if new is not None:
        ok = " ".join(new.split()) in s
        print(("PASS  " if ok else "FAIL  ") + f"{f}: has '{new}'")
        fail |= not ok

# the renamed test is still a registered data test
tree = ast.parse(text("tests/run_tests.py"))
reg = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "duplicate_groups_merges_identical_hashes"
       and any(isinstance(d, ast.Call) and getattr(d.func, "id", "") == "test" for d in n.decorator_list)]
print(("PASS  " if reg else "FAIL  ") + "renamed test is still decorated with @test")
fail |= not reg

for f in COMMENT_ONLY:
    try:
        base = base_text(f)
    except (OSError, subprocess.CalledProcessError):
        print(f"SKIP  {f}: comment-only check needs git and the review branch")
        continue
    ok = ast_fp(base) == ast_fp(text(f))
    print(("PASS  " if ok else "FAIL  ") + f"{f}: code unchanged (AST without docstrings equals the merge base's)")
    fail |= not ok

# line counts unchanged, so CODE_GUIDE.md's line pointers into these files stay right
for f in COMMENT_ONLY + ["src/calibrate_ood.py", "tests/run_tests.py"]:
    try:
        base = base_text(f)
    except (OSError, subprocess.CalledProcessError):
        continue
    ok = base.count("\n") == text(f).count("\n")
    if not ok:
        print(f"FAIL  {f}: line count changed ({base.count(chr(10))} -> {text(f).count(chr(10))})")
    fail |= not ok
sys.exit(fail)
