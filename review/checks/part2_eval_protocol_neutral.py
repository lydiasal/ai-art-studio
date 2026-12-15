"""Part 2 review check (read-only, no torch). NEUTRAL: checks only the evaluation
protocol, never which method did better.

  * number of distinct paintings (code ASSIGNMENT dict and the results JSON)
  * both methods at the same size and step count (JSON fields)
  * the saved baseline and enhanced PNGs have the same pixel size (PNG header
    only; no image is opened or shown)

Usage: python3 review/checks/part2_eval_protocol_neutral.py "<repo root>"
"""
import ast, json, struct, sys
from pathlib import Path

root = Path(sys.argv[1])
src = (root / "src/run_eval20.py").read_text()
tree = ast.parse(src)
assign = next(ast.literal_eval(n.value) for n in ast.walk(tree)
              if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "ASSIGNMENT")
print("ASSIGNMENT entries:", len(assign), " distinct paintings in code:", len(set(assign.values())))
res = json.loads((root / "reports/eval20_results.json").read_text())
print("results protocol.n_distinct_paintings:", res["protocol"]["n_distinct_paintings"],
      " n_content:", res["protocol"]["n_content"])
pairs = sorted((root / "reports/eval20_pairs").glob("content_*.json"))
same_cfg = all(json.loads(p.read_text())["size"] == 384 and json.loads(p.read_text())["steps"] == 300 for p in pairs)
print(f"pair files: {len(pairs)}; every pair size 384 and steps 300: {same_cfg}")

def png_size(p):
    b = p.read_bytes()[:24]
    assert b[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", b[16:24])

fig = root / "reports/figures/eval20"
equal = missing = 0
mism = []
for k in sorted(assign):
    a, b = fig / f"{k}_baseline.png", fig / f"{k}_enhanced.png"
    if not (a.is_file() and b.is_file()):
        missing += 1
        continue
    if png_size(a) == png_size(b):
        equal += 1
    else:
        mism.append(k)
print(f"output PNG pairs with identical pixel size: {equal}/20; size mismatches: {mism or 'none'}; missing: {missing}")
code_comment = [l.strip() for l in src.splitlines() if "different" in l and "paintings are used" in l]
print("run_eval20.py comment:", code_comment)
