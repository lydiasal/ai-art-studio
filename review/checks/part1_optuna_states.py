"""Part 1 check: what the Optuna record really says.

Reads reports/optuna_analyzer.json and the two retrained result JSONs. Read-only, no torch.
Usage: python3 review/checks/part1_optuna_states.py <repo root>
"""
import json
import sys
from collections import Counter
from statistics import mean

root = sys.argv[1] if len(sys.argv) > 1 else "."
o = json.load(open(f"{root}/reports/optuna_analyzer.json"))
trials = o["trials"]

states = Counter(t["state"] for t in trials)
print("1. Trial states")
print(f"   states in trials[]: {dict(states)}")
print(f"   JSON summary fields: n_trials={o['n_trials']} n_completed={o['n_completed']} n_pruned={o['n_pruned']}")
with_value = sum(1 for t in trials if t["value"] is not None)
print(f"   trials with a non-null value: {with_value}  (this is what tune_analyzer.py:119 counts as 'completed')")

complete = [t for t in trials if t["state"] == "COMPLETE"]
pruned = [t for t in trials if t["state"] == "PRUNED"]
best_c = max(t["value"] for t in complete)
print("\n2. Best value")
print(f"   best_value in JSON = {o['best_value']:.5f}; max over COMPLETE = {best_c:.5f}; "
      f"max over PRUNED (last reported value) = {max(t['value'] for t in pruned):.5f}")
ties = [t for t in complete if abs(t["value"] - best_c) < 1e-9]
for t in ties:
    print(f"   tie at best: trial {t['number']:2d} unfreeze={t['params']['unfreeze']} "
          f"aug={t['params']['aug']} head_lr={t['params']['head_lr']:.2e} "
          f"best epoch={t['user_attrs'].get('epoch')}")
print(f"   best_value * 738 = {o['best_value'] * 738:.2f} validation images "
      f"(one image = {100 / 738:.3f} pt)")

print("\n3. What the completed trials say about augmentation and unfreezing (validation top-1)")
for key in ("aug", "unfreeze"):
    groups = {}
    for t in complete:
        groups.setdefault(t["params"][key], []).append(t["value"])
    for k, v in sorted(groups.items(), key=lambda kv: str(kv[0])):
        print(f"   {key}={k!s:9s} n={len(v):2d} mean={mean(v):.4f} max={max(v):.4f}")
base = json.load(open(f"{root}/reports/analyzer_baseline_result.json"))
print(f"   frozen baseline (aug={base['config']['aug']}, label_smoothing={base['config']['label_smoothing']}, "
      f"untuned): val {base['best']['val_breed_acc']:.4f}")
worse = [t["number"] for t in complete if t["value"] < base["best"]["val_breed_acc"]]
print(f"   completed fine-tuning trials with LOWER validation accuracy than the frozen baseline: {worse}")

print("\n4. Search schedule vs the retrained models")
for name in ("analyzer_finetune", "analyzer_final"):
    r = json.load(open(f"{root}/reports/{name}_result.json"))
    c = r["config"]
    print(f"   {name}: epochs={c['epochs']} patience={c['patience']} hierarchical={c['hierarchical']} "
          f"species_loss_weight={c['species_loss_weight']} epochs run={len(r['history'])} "
          f"best epoch={r['best']['epoch']} val={r['best']['val_breed_acc']:.4f}")
print(f"   search: epochs_per_trial={o['epochs_per_trial']} (patience 4, tune_analyzer.py:60)")
