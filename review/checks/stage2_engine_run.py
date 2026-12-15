"""Stage 2 check: call every engine method the app uses, with the real weights, and record what it returns.

Run from the root of a RUN COPY of the repo that has the real .pt files in student/checkpoints/
(never from the git checkout, so the weights cannot be committed by accident).
Only development photos and pet photos are used. None of the 20 final evaluation photos.

    python review/checks/stage2_engine_run.py <run copy root> <a pet photo> <output json>
"""
import json, sys, time
from pathlib import Path

root, pet_photo, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(root))
from PIL import Image
from student.engine import ArtEngine

res = {}
t0 = time.time(); eng = ArtEngine(); res["init_seconds"] = round(time.time() - t0, 1)
res["describe_device"] = eng.describe_device()
res["model_card"] = eng.model_card()
res["style_policy"] = eng.style_policy

def strip(d):
    return {k: v for k, v in d.items() if k != "image"}

pet = Image.open(pet_photo)
res["analyze_pet"] = eng.analyze_subject(pet)
non_pet = Image.open(root / "materials/content/dev_church.jpg")
res["analyze_non_pet"] = eng.analyze_subject(non_pet)
res["match_style"] = eng.match_style("a dark gloomy nightclub", k=5)

content = Image.open(root / "materials/content/dev_vineyard.jpg")
style_item = next(s for s in eng.styles if s["file"] == "vangogh-poets-garden.jpg")
style = Image.open(style_item["path"])
for mode in ("baseline", "enhanced"):
    t0 = time.time()
    r = eng.generate(content, style, mode=mode, style_name=style_item["title"])
    r = strip(r); r["wall_seconds"] = round(time.time() - t0, 1)
    res[f"generate_{mode}"] = r

out.write_text(json.dumps(res, indent=2, default=str))
print(json.dumps({k: (v if k.startswith(("analyze", "generate", "match", "describe", "init")) else "…") for k, v in res.items()}, indent=2, default=str)[:6000])
