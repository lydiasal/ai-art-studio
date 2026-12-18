"""Check for R-44: one run order in run_all.sh, README and notebooks/README.md; tune_enhance runs
again but refuses to overwrite the frozen reports/enhance_tuning.json without --force.

Run with the course Python (part A imports torch):
    <course python> review/checks/fix_R-44.py

A  tune_enhance, in a temporary copy of src/ and reports/enhance_tuning.json (the repo is never
   written). The style-transfer, classifier and metric classes are replaced by stubs, so nothing
   is painted or loaded:
     1. `render` and `select` without --force refuse while enhance_tuning.json exists;
     2. `render --force` gets past `EnhancementPolicy(...)` without the old TypeError
        (it then stops at the missing development photos or at the stubbed painting step);
     3. without enhance_tuning.json, `render` runs without --force.
B  the command lists in run_all.sh (including its commented manual steps), README.md and
   notebooks/README.md are the same sequence, plus the wording the fix asks for.
"""
import ast
import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
fail = 0


def check(name, ok, detail=""):
    global fail
    print(("PASS  " if ok else "FAIL  ") + name + (f"   [{detail}]" if detail and not ok else ""))
    fail |= not ok


# ------------------------------------------------------------------ A: tune_enhance
CHILD = r'''
import runpy, sys
sys.path.insert(0, ".")
class Reached(Exception):
    pass
class Stub:
    def __init__(self, *a, **k): pass
    def run(self, *a, **k): raise Reached("painting")
    def score(self, *a, **k): raise Reached("scoring")
    def evaluate(self, *a, **k): raise Reached("metrics")
class LoadStub(Stub):
    def __init__(self, *a, **k): raise Reached("model loading")
import src.nst, src.style_classifier, src.metrics_style
stub = LoadStub if sys.argv[1] == "loadstub" else Stub
src.nst.StyleTransfer = src.style_classifier.StyleScorer = src.metrics_style.StyleMetrics = stub
sys.argv = ["tune_enhance"] + sys.argv[2:]
try:
    runpy.run_module("src.tune_enhance", run_name="__main__", alter_sys=True)
    print("RESULT finished")
except SystemExit as e:
    print("RESULT exit", repr(e.code))
except TypeError as e:
    print("RESULT typeerror", e)
except Reached as e:
    print("RESULT reached", e)
except FileNotFoundError as e:
    print("RESULT nodevphotos", e)
'''


def run_child(tmp, stub, *args):
    r = subprocess.run([sys.executable, "-c", CHILD, stub, *args], cwd=tmp, capture_output=True, text=True)
    lines = [l for l in r.stdout.splitlines() if l.startswith("RESULT ")]
    return lines[-1][7:] if lines else f"no result (exit {r.returncode}): {r.stderr.strip().splitlines()[-1:]}"


try:
    import torch  # noqa: F401
    have_torch = True
except ImportError:
    have_torch = False
check("part A needs torch (run with the course Python)", have_torch)

if have_torch:
    real = ROOT / "reports" / "enhance_tuning.json"
    real_hash = hashlib.sha256(real.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(ROOT / "src", Path(tmp) / "src", ignore=shutil.ignore_patterns("__pycache__"))
        (Path(tmp) / "reports").mkdir()
        out = Path(tmp) / "reports" / "enhance_tuning.json"
        shutil.copy2(real, out)
        h0 = hashlib.sha256(out.read_bytes()).hexdigest()

        res = run_child(tmp, "loadstub", "render", "--style-weight", "1e6")
        check("render without --force refuses while enhance_tuning.json exists",
              res.startswith("exit") and "--force" in res, res)
        res = run_child(tmp, "loadstub", "select")
        check("select without --force refuses while enhance_tuning.json exists",
              res.startswith("exit") and "--force" in res, res)
        res = run_child(tmp, "stub", "render", "--style-weight", "1e6", "--force")
        check("render --force gets past EnhancementPolicy(...) (no TypeError)",
              res.startswith(("nodevphotos", "reached painting")), res)
        check("the copy of enhance_tuning.json is unchanged", hashlib.sha256(out.read_bytes()).hexdigest() == h0)
        out.unlink()
        res = run_child(tmp, "stub", "render", "--style-weight", "1e6")
        check("without enhance_tuning.json, render runs without --force",
              res.startswith(("nodevphotos", "reached painting")), res)
    check("the repo's reports/enhance_tuning.json is unchanged",
          hashlib.sha256(real.read_bytes()).hexdigest() == real_hash)

tree = ast.parse((ROOT / "src" / "tune_enhance.py").read_text(encoding="utf-8"))
calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "EnhancementPolicy"]
check("tune_enhance.py builds EnhancementPolicy() with no screen_steps argument",
      bool(calls) and all(not c.keywords and not c.args for c in calls))

# ------------------------------------------------------------------ B: one run order
KEYFLAGS = {"--verify", "--retrain-best", "--hierarchical", "--finetuned", "--preset", "--trials"}


def key(cmd: str) -> str:
    toks = cmd.split()
    if toks[0] == "-m":
        name, rest = toks[1], toks[2:]
    else:
        name, rest = toks[0], toks[1:]
    mode = rest[0] if rest and not rest[0].startswith("-") else ""
    flags = sorted(t for t in rest if t in KEYFLAGS)
    return " ".join([name, mode, *flags]).replace("  ", " ").strip()


def joined(lines):
    out, buf = [], ""
    for l in lines:
        buf += l.rstrip("\\").rstrip() + " " if l.rstrip().endswith("\\") else l
        if not l.rstrip().endswith("\\"):
            out.append(buf)
            buf = ""
    return out


def from_run_all():
    lines = joined((ROOT / "run_all.sh").read_text(encoding="utf-8").splitlines())
    cmds = []
    for l in lines:
        m = re.match(r"\s*(?:#\s+)?\$PY\s+(-m\s+\S+.*|tests/\S+.*)", l)
        if m:
            cmds.append(key(m.group(1).split("#")[0]))
    return cmds


def from_block(text):
    m = re.search(r"```bash\n(.*?)```", text, re.S)
    if not m:
        return []
    cmds = []
    for l in joined(m.group(1).splitlines()):
        l = l.split("#")[0].strip()
        if l.startswith("python "):
            cmds.append(key(l[len("python "):]))
    return cmds


readme = (ROOT / "README.md").read_text(encoding="utf-8")
repro = readme.split("## Reproducing everything", 1)[1].split("\n## ", 1)[0]
nb = (ROOT / "notebooks" / "README.md").read_text(encoding="utf-8")
ra, rd, nbc = from_run_all(), from_block(repro), from_block(nb)
check("run_all.sh lists the hierarchical analysis_part1 run", "src.analysis_part1 --finetuned" in ra)
check("run_all.sh lists validate_screening and the manual tune_enhance select / tune_style freeze",
      {"src.validate_screening", "src.tune_enhance select", "src.tune_style freeze"} <= set(ra))
check("README's command list is run_all.sh's, in the same order", rd == ra,
      f"run_all={ra} README={rd}")
check("notebooks/README.md's command list is run_all.sh's, in the same order", nbc == ra,
      f"notebooks={nbc}")

flat = lambda t: " ".join(t.split())
WARN = "These commands retrain and overwrite the frozen files. To rebuild only the report: `./run_all.sh report`."
check("README has the 'retrain and overwrite' warning above the list", WARN in flat(repro))
check("notebooks/README.md has the same warning", WARN.replace("These", "these") in flat(nb) or WARN in flat(nb))
ras = (ROOT / "run_all.sh").read_text(encoding="utf-8")
check("run_all.sh usage line lists setup", "(setup | part1 | part2 | part3 | report | tests)" in ras)
check("run_all.sh Part 2 step renamed to the first design",
      "first design: λ and screening (historical; overwrites a frozen file)" in ras)
for name, text in (("run_all.sh", ras), ("README", repro)):
    check(f"{name}: calibrate_ood comment on dev_content_reserved.json and Flowers102",
          "data/dev_content_reserved.json present" in text and "Flowers102" in text)
    check(f"{name}: μ = 16 is a fixed setting of tune_style freeze", "μ = 16 is a fixed setting of tune_style freeze" in text)
    check(f"{name}: run_feature_b marked never rerun", re.search(r"never rerun.*\n.*src\.run_feature_b|src\.run_feature_b.*never rerun", text) is not None)
check("README:47 metrics_style line", "Part 2 image metrics (its SSIM is also used inside the search objective)" in readme)
check("README:56 build_figures line", "15 report figures, from the JSON results and saved test logits" in readme)
sys.exit(fail)
