"""Read the real checkpoints' metadata WITHOUT torch and without running pickled code,
then rebuild the Models-tab text exactly as engine._build_model_card would.

How: a torch .pt file is a zip with a pickle (`*/data.pkl`). A restricted Unpickler maps
every class reference to an inert stub and every tensor reference to a placeholder, so
nothing from the file is executed. Dicts, lists, strings and numbers come out as they are.

Checks:
  1. sha256 of each real .pt against the oid in the repo's LFS pointer
  2. every key the engine reads without a fallback is present
  3. the Models-tab sentences, built with the engine's own f-strings

Usage: python3 review/checks/app_ckpt_keys.py <team repo root> <weights folder>
"""
import ast
import hashlib
import io
import json
import pickle
import re
import sys
import zipfile
from pathlib import Path

root = Path(sys.argv[1])
weights = Path(sys.argv[2])


class Stub:
    def __init__(self, *a, **k):
        self.args = a

    def __setstate__(self, state):
        self.state = state

    def __call__(self, *a, **k):
        return Stub(*a)

    def __repr__(self):
        return "<stub>"


class ODict(dict):
    def __setstate__(self, state):
        self.state = state


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return ODict
        return Stub

    def persistent_load(self, pid):
        return "<tensor>"


def load_meta(path: Path):
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith("data.pkl"))
        return SafeUnpickler(io.BytesIO(z.read(name))).load()


print("== 1. sha256 vs LFS pointer oid ==")
for p in sorted(weights.glob("*.pt")):
    ptr = (root / "student" / "checkpoints" / p.name).read_text()
    oid = re.search(r"oid sha256:([0-9a-f]{64})", ptr).group(1)
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    print(f"   {p.name:36s} match={h == oid}")

print("\n== 2. keys the engine reads ==")
meta = {n: load_meta(weights / n) for n in ("analyzer_final.pt", "style_classifier.pt", "curator.pt")}
need = {
    "analyzer_final.pt": ["state_dict", "config", "breed_names", "breed_to_species", "test",
                          "config.backbone", "config.hierarchical", "config.unfreeze", "config.dropout",
                          "test.breed_acc", "test.breed_macro_f1", "species_names", "image_size"],
    "style_classifier.pt": ["state_dict", "classes", "best", "best.val_acc"],
    "curator.pt": ["config", "config.name", "test_metrics", "test_metrics.ndcg_at_5",
                   "test_metrics.p_at_1", "baseline_test_metrics", "baseline_test_metrics.ndcg_at_5",
                   "head", "fusion"],
}
for name, keys in need.items():
    m = meta[name]
    for k in keys:
        cur = m
        for part in k.split("."):
            cur = cur.get(part, KeyError) if isinstance(cur, dict) else KeyError
        print(f"   {name:22s} {k:34s} {'present' if cur is not KeyError else 'MISSING'}"
              + (f" = {cur!r}"[:60] if isinstance(cur, (int, float, str, bool)) else ""))
print("   curator.pt fusion is None:", meta["curator.pt"].get("fusion") is None,
      "| config.use_fusion:", meta["curator.pt"]["config"].get("use_fusion"))
print("   curator.pt holds gallery embeddings:",
      any("emb" in k for k in meta["curator.pt"]), "| keys:", sorted(meta["curator.pt"]))

print("\n== 3. Models-tab text, from engine._build_model_card's own f-strings ==")
src = (root / "student" / "engine.py").read_text()
tree = ast.parse(src)
fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_build_model_card")
ood = json.loads((root / "student" / "checkpoints" / "ood.json").read_text())
pol = json.loads((root / "student" / "checkpoints" / "style_policy.json").read_text())
styles = json.loads((root / "materials" / "styles" / "manifest.json").read_text(encoding="utf-8"))
blob, sblob, cblob = meta["analyzer_final.pt"], meta["style_classifier.pt"], meta["curator.pt"]
ns = {"blob": blob, "test": blob.get("test", {}), "cfg": blob.get("config", {}), "ood": ood,
      "levels": "species -> breed" if blob["config"].get("hierarchical") else "breed",
      "sblob": sblob, "acc": sblob.get("best", {}).get("val_acc"), "clf": "style_classifier.pt",
      "base": {**pol["baseline"]}, "cblob": cblob, "tm": cblob.get("test_metrics", {}),
      "bm": cblob.get("baseline_test_metrics", {}), "self": type("E", (), {"styles": styles})(),
      "float": float, "len": len}
for node in ast.walk(fn):
    if isinstance(node, ast.Assign) and isinstance(node.value, (ast.JoinedStr, ast.IfExp)):
        target = ast.unparse(node.targets[0])
        if target in ("reject", "clf"):
            ns[target] = eval(compile(ast.Expression(node.value), "<x>", "eval"), ns)
for node in ast.walk(fn):
    if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) in ("subject", "style", "features['B']") \
            and isinstance(node.value, (ast.JoinedStr, ast.BinOp)):
        text = eval(compile(ast.Expression(node.value), "<x>", "eval"), ns)
        print(f"   {ast.unparse(node.targets[0])} (engine.py:{node.lineno}):\n      {text}")
