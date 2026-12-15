"""Compare the team's ArtEngine with the starter's method contracts. Read-only, no torch.

For each method the starter documents, it lists:
  - the signature in the starter and in the team engine (names and defaults)
  - the return keys the starter's docstring asks for
  - the keys each `return {...}` in the team method really has
  - the keys student/app.py reads from that method's result
and prints any key that is asked for or read but never returned.

Usage: python3 review/checks/app_contract.py <team repo root> <starter repo root>
"""
import ast
import re
import sys
from pathlib import Path

team = Path(sys.argv[1])
starter = Path(sys.argv[2])


def methods(path: Path) -> dict:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "ArtEngine":
            return {f.name: f for f in node.body if isinstance(f, ast.FunctionDef)}
    return {}


def signature(fn: ast.FunctionDef) -> str:
    args = fn.args
    pos = [a.arg for a in args.args]
    defaults = [ast.unparse(d) for d in args.defaults]
    pad = [None] * (len(pos) - len(defaults)) + defaults
    parts = [f"{a}={d}" if d is not None else a for a, d in zip(pos, pad)]
    if args.vararg:
        parts.append("*" + args.vararg.arg)
    if args.kwarg:
        parts.append("**" + args.kwarg.arg)
    return ", ".join(parts)


KEY_LINE = re.compile(r"^\s{2,}([a-z_][a-z_0-9]*(?:\s*(?:\([a-z]+\))?\s*,\s*[a-z_][a-z_0-9]*)*)\s*(?:\([a-z]+\))?\s*(?::|$)")


def doc_keys(fn: ast.FunctionDef) -> list[str]:
    """Keys listed under 'Return', 'Return at least', 'Required keys' or 'plus:'."""
    doc = ast.get_docstring(fn, clean=False) or ""
    keys, on = [], False
    for line in doc.splitlines():
        low = line.strip().lower()
        if low.startswith(("return", "required keys")) or low.endswith("plus:"):
            on = True
            continue
        if on and not line.strip():
            on = False
            continue
        if on:
            m = KEY_LINE.match(line)
            if m:
                keys += [re.sub(r"\s*\(.*\)", "", k).strip() for k in m.group(1).split(",")]
    return keys


def returned_keys(fn: ast.FunctionDef) -> list[set]:
    """Key sets of every dict literal that is returned (also via a nested helper)."""
    sets = []
    helpers = {n.name: n for n in ast.walk(fn) if isinstance(n, ast.FunctionDef) and n is not fn}
    for node in ast.walk(fn):
        if isinstance(node, ast.Return) and node.value is not None:
            val = node.value
            if isinstance(val, ast.Dict):
                sets.append({k.value for k in val.keys if isinstance(k, ast.Constant)})
            elif isinstance(val, ast.Call) and isinstance(val.func, ast.Name) and val.func.id in helpers:
                pass  # counted through the helper's own return below
    return sets


def app_reads(app_src: str) -> dict:
    """Keys app.py reads, by the variable naming used in app.py."""
    reads = {}
    for var in ("result", "main", "level", "item", "record\\[\"result\"\\]", "row", "policy",
                "baseline", "enhancement", "card", "outputs\\[\"baseline\"\\]"):
        pat = re.compile(var + r"""(?:\.get\(|\[)["']([a-z_]+)["']""")
        reads[var.replace("\\", "")] = sorted(set(pat.findall(app_src)))
    return reads


team_m = methods(team / "student" / "engine.py")
start_m = methods(starter / "student" / "engine.py")
app_src = (team / "student" / "app.py").read_text(encoding="utf-8")

print("== signatures (starter vs team) ==")
for name, fn in start_m.items():
    t = team_m.get(name)
    same = t is not None and signature(t) == signature(fn)
    print(f"{name:16s} {'same' if same else 'DIFFERENT'}")
    if not same:
        print(f"   starter: ({signature(fn)})")
        print(f"   team:    ({signature(t) if t else 'MISSING'})")

print("\n== return keys: starter docstring vs team return dicts ==")
for name in ("analyze_subject", "stylize", "generate", "match_style", "model_card"):
    want = doc_keys(start_m[name])
    if name == "generate":
        want = doc_keys(start_m["stylize"]) + want
    got_sets = returned_keys(team_m["_build_model_card" if name == "model_card" else name])
    print(f"\n{name}: starter asks for {want}")
    for i, s in enumerate(got_sets):
        missing = [k for k in want if k not in s]
        print(f"   team return #{i + 1}: {sorted(s)}")
        print(f"      missing vs starter: {missing if missing else 'none'}")

print("\n== keys app.py reads (by variable) ==")
for var, keys in app_reads(app_src).items():
    print(f"   {var:24s} {keys}")

# Special checks the docstrings state in words
print("\n== worded contract points ==")
an = ast.get_source_segment((team / "student" / "engine.py").read_text(), team_m["analyze_subject"])
print("analyze_subject 'scores' is top-k only:", "topk(" in an,
      "| starter says 'one value in [0, 1] per class'")
print("analyze_subject rejected result has 'confidence': None:", '"confidence": None' in an)
sp = (team / "student" / "engine.py").read_text()
print("style_policy built from style_policy.json:", "_load_style_policy" in sp,
      "| uses_search True:", '"uses_search": True' in sp)
