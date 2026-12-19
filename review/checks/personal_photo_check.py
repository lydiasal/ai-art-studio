"""Score the 20 evaluation photos with the frozen Part 1 model and the frozen threshold.

src/calibrate_ood.py does this too, but it also recomputes the threshold and needs the
datasets. This uses the same functions and rewrites only `personal_photos` in
reports/ood_calibration.json. Nothing is trained, tuned or chosen here.

    python review/checks/personal_photo_check.py          # print only
    python review/checks/personal_photo_check.py --write
"""
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.calibrate_ood import CKPT, EVAL20, OOD_FILE, REPORT, Analyzer, ImageList, compute_scores, logits_for  # noqa: E402

blob = torch.load(CKPT / "analyzer_final.pt", map_location="cpu", weights_only=False)
cfg = blob["config"]
model = Analyzer(backbone=cfg["backbone"], n_breeds=len(blob["breed_names"]),
                 hierarchical=cfg["hierarchical"], unfreeze=cfg["unfreeze"],
                 dropout=cfg["dropout"], head_hidden=cfg.get("head_hidden", 0))
model.load_state_dict(blob["state_dict"])
model.eval()

ood = json.loads(OOD_FILE.read_text())
report = json.loads(REPORT.read_text())
assert ood["threshold"] == report["selected"]["threshold"]
names = {m["file"]: m["original_name"]
         for m in json.loads((ROOT / "eval" / "content20_manifest.json").read_text())}
paths = sorted(EVAL20.glob("content_*.jpg"))
assert [p.name for p in paths] == sorted(names)
breed, species = logits_for(model, DataLoader(ImageList(paths, blob.get("image_size", 224)), batch_size=20),
                            torch.device("cpu"))
scores = compute_scores(breed, species)[ood["score_name"]]
rows = [{"file": p.name, "score": float(s), "rejected": bool(s < ood["threshold"]),
         "species_head": ["cat", "dog"][int(k)]}
        for p, s, k in zip(paths, scores, species.argmax(-1))]
for r, b in zip(rows, breed.argmax(-1).tolist()):
    print(f"{r['file']}  {names[r['file']]:24s} {r['score']:7.3f}  "
          f"{'rejected' if r['rejected'] else 'ACCEPTED as ' + blob['breed_names'][b]}")
if "--write" in sys.argv:
    report["personal_photos"] = rows
    REPORT.write_text(json.dumps(report, indent=2))
