"""Reproduce what the app prints, using the engine's own f-strings and the saved JSON. Read-only, no torch.

1. The rejection detail line (engine.analyze_subject): evaluates the exact f-strings
   from engine.py with the real student/checkpoints/ood.json and a sample score.
2. The Models-tab rejection phrase (engine._build_model_card): which score name it prints
   against which score ood.json really uses.
3. The Search-trials slider range in app.py against the number of candidates the
   frozen policy can produce.
4. Which result keys the Generate caption (app._result_caption) prints, and which
   timing the enhanced result puts in "seconds".
5. The CLIP model name shown against the one curator.py loads.

Usage: python3 review/checks/app_display.py <team repo root>
"""
import ast
import json
import math
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
engine_src = (root / "student" / "engine.py").read_text(encoding="utf-8")
app_src = (root / "student" / "app.py").read_text(encoding="utf-8")
enh_src = (root / "src" / "enhance.py").read_text(encoding="utf-8")
ood = json.loads((root / "student" / "checkpoints" / "ood.json").read_text())
policy = json.loads((root / "student" / "checkpoints" / "style_policy.json").read_text())
tree = ast.parse(engine_src)

print("== 1. rejection detail line ==")
print("ood.json keys:", sorted(ood))
for node in ast.walk(tree):
    if isinstance(node, ast.FunctionDef) and node.name == "analyze_subject":
        for d in ast.walk(node):
            if isinstance(d, ast.Dict):
                keys = [k.value for k in d.keys if isinstance(k, ast.Constant)]
                if "rejected" in keys:
                    expr = d.values[keys.index("detail")]
                    # expr is `detail + ( f"..." f"..." )`; evaluate the right-hand f-string part
                    rhs = expr.right if isinstance(expr, ast.BinOp) else expr
                    code = compile(ast.Expression(rhs), "<detail>", "eval")
                    text = eval(code, {"float": float}, {"ood": ood, "score": 1.234})
                    print(f"engine.py:{rhs.lineno}-{rhs.end_lineno} evaluates to:")
                    print("   ", text.strip())
                    print("    contains 'nan%':", "nan%" in text)
                    for k in ("tpr_at_threshold", "fpr_at_threshold"):
                        print(f"    engine reads ood[{k!r}] -> present in ood.json: {k in ood}")

print("\n== 2. Models-tab rejection phrase ==")
m = re.search(r'f", rejects non-pets at (\w+) <', engine_src)
line = engine_src[: m.start()].count("\n") + 1 if m else None
print(f"engine.py:{line} prints the score as {m.group(1) if m else '?'!r}; "
      f"ood.json score_name = {ood.get('score_name')!r}, threshold = {ood['threshold']:.3f}")
print("   an MSP (max softmax probability) is in [0, 1], so 'MSP <", f"{ood['threshold']:.3f}'",
      "would reject every photo:", ood["threshold"] > 1)

print("\n== 3. Search-trials slider ==")
sm = re.search(r'"Search trials", min_value=(\d+), max_value=(\d+)', app_src)
enh = policy["enhancement"]
n_cand = min(len(enh["multipliers"]) * len(enh["profiles"]), enh["max_candidates"])
print(f"app.py slider range: {sm.group(1)}..{sm.group(2)}; frozen candidate count: {n_cand}")
cut = re.search(r"if trials:\n\s+candidates = candidates\[: max\(1, int\(trials\)\)\]", enh_src)
print("enhance.py slices the list to `trials` (so >9 silently runs 9, <9 runs fewer):", bool(cut))

print("\n== 4. Generate caption ==")
cap = ast.get_source_segment(app_src, next(n for n in ast.walk(ast.parse(app_src))
                                            if isinstance(n, ast.FunctionDef) and n.name == "_result_caption"))
shown = sorted(set(re.findall(r'"([a-z_]+)"', cap)) - {"result"})
print("keys the caption can print:", shown)
returned = ["candidate", "target_prob", "trials", "search_seconds"]
print("enhanced-only keys generate() returns but the caption never prints:",
      [k for k in returned if k not in shown])
sec = re.search(r'"seconds": res\["seconds"\]', enh_src)
srch = re.search(r'"search_seconds": time.time\(\) - t0', enh_src)
print("enhance.py 'seconds' = the winning candidate's single paint:", bool(sec),
      "| whole search time is only in 'search_seconds':", bool(srch))
print("engine.packed copies seconds from out['seconds']:", '"seconds": out["seconds"]' in engine_src)

print("\n== 5. CLIP model name ==")
cur = (root / "src" / "curator.py").read_text()
cm = re.search(r'CLIP_MODEL\s*=\s*"([^"]+)"', cur)
print("engine.py prints 'CLIP ViT-B-32':", engine_src.count("CLIP ViT-B-32"), "times; curator.py loads",
      repr(cm.group(1) if cm else None))

print("\n== 6. sidebar defaults vs frozen baseline ==")
b = policy["baseline"]
print(f"frozen: steps {b['steps']}, size {b['size']}, content {b['content_weight']}, style {b['style_weight']}")
print("sidebar size options:", re.search(r'options=\[([0-9, ]+)\]', app_src).group(1),
      "| steps max:", re.search(r'"Steps per paint", min_value=1, max_value=(\d+)', app_src).group(1))
print("generate() uses the sidebar steps/size instead of the frozen ones when they differ:",
      "steps=int(steps) if steps else base.steps" in engine_src)
