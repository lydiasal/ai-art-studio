"""Part 2 review check (read-only, no torch): the optimiser evidence (§2.2) and
how the development set is actually used (§2.3).

Usage: python3 review/checks/part2_optimizer_and_dev.py "<repo root>"
"""
import ast, json, re, sys
from pathlib import Path

root = Path(sys.argv[1])
o = json.loads((root / "reports/optimizer_comparison.json").read_text())
print("== optimiser comparison ==")
print("setup:", o["setup"])
for opt in ("lbfgs", "adam"):
    for pair in ("dev_beach", "dev_vineyard", "dev_church"):
        rows = sorted((r for r in o["runs"] if r["optimizer"] == opt and r["content"] == pair), key=lambda r: r["style_weight"])
        print(f"  {opt:5s} {pair:13s} content loss " + " -> ".join(f"{r['content_loss']:.3f}" for r in rows)
              + " | style loss " + " -> ".join(f"{r['style_loss']:.2e}" for r in rows))
print("  (every run starts from the content photo, where content loss = 0; 'stalls near its initialisation' would mean content loss stays near 0)")
print("lbfgs violations:", [(v["content"], v["from_weight"], v["to_weight"]) for v in o["verdict"]["lbfgs"]["violations"]])

def assigned(path, name):
    tree = ast.parse((root / path).read_text())
    for n in ast.walk(tree):
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            tgt = n.targets[0] if isinstance(n, ast.Assign) else n.target
            if getattr(tgt, "id", "") == name:
                return ast.literal_eval(n.value)
wanted = [w for w, _ in assigned("src/build_dev_content.py", "WANTED")]
used = {}
for path, name in [("src/tune_style.py", "DEV_PAIRS"), ("src/tune_enhance.py", "DEV_PAIRS"), ("src/compare_optimizers.py", "PAIRS")]:
    used[path] = assigned(path, name)
stems = {s.replace("dev_", "") for v in used.values() for s, _ in v}
print("\n== development set ==")
print(f"photos built by build_dev_content.py: {len(wanted)} -> {wanted}")
print(f"photos used by any tuning script: {len(stems)} -> {sorted(stems)}")
print(f"never used: {sorted(set(wanted) - stems)}")
dev_paintings = sorted({p for v in used.values() for _, p in v})
eval_paintings = sorted(set(assigned("src/run_eval20.py", "ASSIGNMENT").values()))
print(f"paintings in dev pairs: {len(dev_paintings)}; paintings in the final evaluation: {len(eval_paintings)}; "
      f"final-evaluation paintings never seen in development: {sorted(set(eval_paintings) - set(dev_paintings))}")
print("tune_style DEV_PAIRS == tune_enhance DEV_PAIRS:", used["src/tune_style.py"] == used["src/tune_enhance.py"])

print("\n== per-layer scale of the style loss in nst.py (algebra, no torch) ==")
print("code: G = F F^T / (C*H*W), loss = mean over C*C entries -> 4/C^2 times Gatys' E_l")
for layer, ch in [("conv1_1", 64), ("conv2_1", 128), ("conv3_1", 256), ("conv4_1", 512), ("conv5_1", 512)]:
    print(f"  {layer}: C={ch:3d}  factor 4/C^2 = {4/ch**2:.2e}  relative to conv1_1: 1/{(ch/64)**2:.0f}")
