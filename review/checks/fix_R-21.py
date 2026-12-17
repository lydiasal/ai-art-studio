"""Check for R-21: the per-class and confusion figures use the flat fine-tuned model (the one in
the §1.3 table), and the confusion figure's colour bar no longer sits on the right panel.

Runs build_figures.per_class_delta() on made-up test logits in a temporary folder: the flat and
hierarchical "models" get different per-class accuracies, so the bars show which file was read.
_save is replaced, so nothing is written to reports/figures/. No real weights or split file needed.

    <course python> -I review/checks/fix_R-21.py      (needs matplotlib and torch)
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import build_figures as bf  # noqa: E402

ok = True


def check(cond, what):
    global ok
    print(("PASS  " if cond else "FAIL  ") + what)
    ok &= bool(cond)


def logits_with_acc(y, acc_per_class, n_classes, rng):
    """Logits whose argmax is right on the first acc*n images of each class."""
    pred = (y + 1) % n_classes
    for c, acc in enumerate(acc_per_class):
        idx = np.where(y == c)[0]
        pred[idx[: int(round(acc * len(idx)))]] = c
    logits = torch.from_numpy(rng.normal(size=(len(y), n_classes))).float()
    logits[torch.arange(len(y)), torch.from_numpy(pred)] += 100
    return logits


rng = np.random.default_rng(0)
K, per = 6, 20
y = np.repeat(np.arange(K), per)
acc = {"baseline": [0.5] * K,
       "finetune": [0.9, 0.8, 0.7, 0.6, 0.5, 0.4],   # flat model
       "final": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]}      # hierarchical model
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    (tmp / "data").mkdir()
    names = [f"Breed_{c}" for c in range(K)]
    (tmp / "data" / "pets_splits.json").write_text(json.dumps({"breed_names": names}))
    for k, a in acc.items():
        torch.save({"breed_y": torch.from_numpy(y), "breed_logits": logits_with_acc(y, a, K, rng)},
                   tmp / f"analyzer_{k}_test_logits.pt")
    bf.CKPT, bf.ROOT = tmp, tmp
    figs = {}
    bf._save = lambda fig, name: figs.setdefault(name, fig)
    bf.per_class_delta()

bars = figs["part1_per_class_delta.png"].axes[0].patches
labels = [t.get_text() for t in figs["part1_per_class_delta.png"].axes[0].get_yticklabels()]
shown = {lab: round(b.get_width(), 6) for lab, b in zip(labels, bars)}
want = {f"Breed {c}": round(acc["finetune"][c] - acc["baseline"][c], 6) for c in range(K)}
check(shown == want, "per-class bars = flat fine-tuned minus baseline (not the hierarchical model)")

fig = figs["part1_confusion_crops.png"]
check(type(fig.get_layout_engine()).__name__ == "ConstrainedLayoutEngine",
      "confusion figure uses the constrained layout")
fig.canvas.draw()
right, cbar = fig.axes[1].get_window_extent(), fig.axes[-1].get_window_extent()
check(cbar.x0 >= right.x1 - 1, f"colour bar starts right of the right panel "
                               f"(panel ends at x={right.x1:.0f}, bar starts at x={cbar.x0:.0f})")
print("R-21:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
