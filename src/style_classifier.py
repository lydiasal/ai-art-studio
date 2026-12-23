"""Part 2 — the classifier that improves the style-transfer pipeline.

Task
----
21-way classification of an image *patch*: which of the 20 gallery paintings is
it from, or is it an ordinary photograph? Trained on random crops, so at
inference time it answers "how much does this patch look like the brushwork and
palette of painting X, as opposed to looking like a photograph".

Why that task
-------------
The enhancement needs a signal for "the output actually took on this painting's
character and stopped looking like an untouched photo". A painting-identity
classifier gives exactly that in one number: p(target painting | stylised
output). The `photograph` class is what makes it informative — without it the
model could only say which painting is closest, never whether any style was
applied at all.

Honest splits
-------------
There are only 20 paintings, so crops of the same painting could trivially leak
between train and validation. Each painting is therefore divided into a 4x4 grid
of tiles; 13 tiles per painting feed training crops and 3 feed validation crops,
chosen once with a fixed seed. A crop belongs to the split of the tile its
centre falls in, so training crops can still overlap the validation tiles.

The photograph class uses Oxford-IIIT Pet *training* images, plus Places365 scenes
when that dataset is present. **The Part-2 development photos and the 20 personal
evaluation photos are never used here** — that is asserted at build time.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src import data_pets
from src.device import pick_device, seed_everything
from src.models import Analyzer

ROOT = Path(__file__).resolve().parent.parent
STYLES = ROOT / "materials" / "styles"
DEV_CONTENT = ROOT / "data" / "dev_content"
EVAL20 = ROOT / "eval" / "content20"
CKPT = ROOT / "student" / "checkpoints" / "style_classifier.pt"
REPORT = ROOT / "reports" / "style_classifier.json"

PHOTO_CLASS = "__photograph__"
GRID = 4
VAL_TILES_PER_PAINTING = 3
CROPS_PER_PAINTING = 160
PHOTO_CROPS = 1600


# ----------------------------------------------------------------------
# crop plan
# ----------------------------------------------------------------------

@dataclass
class Crop:
    path: str
    box: tuple[int, int, int, int]
    label: int
    split: str


def _painting_files() -> list[str]:
    manifest = json.loads((STYLES / "manifest.json").read_text())
    return [item["file"] for item in manifest]


def _photo_sources(n_pets: int = 600, n_places: int = 600) -> list[Path]:
    """Photographs for the negative class.

    Two sources, so "photograph" does not collapse to "picture of an animal":
    Oxford-IIIT Pet *training* images and Places365 validation scenes. The 20
    personal evaluation photos and the Part-2 development content photos are both
    excluded, the former because they must stay untouched, the latter to keep the
    classifier's training data disjoint from the set used for visual tuning.
    """
    rng = np.random.default_rng(7)
    paths: list[Path] = []

    pets = data_pets._raw("trainval")
    splits = data_pets.build_splits()
    pet_paths = [Path(pets._images[i]) for i in splits.train]
    idx = rng.choice(len(pet_paths), size=min(n_pets, len(pet_paths)), replace=False)
    paths += [pet_paths[i] for i in idx]

    places_root = ROOT / "data" / "places365"
    if places_root.is_dir():
        from torchvision.datasets import Places365

        try:
            places = Places365(root=str(places_root), split="val", small=True, download=False)
        except Exception as exc:  # noqa: BLE001
            print(f"   (Places365 unavailable: {exc}); using pet photos only")
        else:
            reserved_file = ROOT / "data" / "dev_content_reserved.json"
            reserved = set(json.loads(reserved_file.read_text())["places365_val_indices"]) \
                if reserved_file.is_file() else set()
            allowed = [i for i in range(len(places.imgs)) if i not in reserved]
            pick = rng.choice(len(allowed), size=min(n_places, len(allowed)), replace=False)
            paths += [Path(places.imgs[allowed[i]][0]) for i in pick]

    forbidden = {p.resolve() for p in EVAL20.glob("*") if p.is_file()}
    if DEV_CONTENT.is_dir():
        forbidden |= {p.resolve() for p in DEV_CONTENT.glob("*") if p.is_file()}
    chosen = [p for p in paths if p.resolve() not in forbidden]
    assert len(chosen) == len(paths), "an evaluation or development photo leaked into training"
    return chosen


def build_crop_plan(seed: int = 1337) -> tuple[list[Crop], list[str]]:
    rng = np.random.default_rng(seed)
    files = _painting_files()
    classes = files + [PHOTO_CLASS]
    crops: list[Crop] = []

    for label, file in enumerate(files):
        with Image.open(STYLES / file) as im:
            w, h = im.size
        tiles = [(r, c) for r in range(GRID) for c in range(GRID)]
        rng.shuffle(tiles)
        val_tiles = set(tiles[:VAL_TILES_PER_PAINTING])
        for _ in range(CROPS_PER_PAINTING):
            frac = rng.uniform(0.18, 0.45)
            cw, ch = int(w * frac), int(h * frac)
            cw, ch = max(32, min(cw, w)), max(32, min(ch, h))
            x = int(rng.integers(0, max(1, w - cw)))
            y = int(rng.integers(0, max(1, h - ch)))
            cx, cy = x + cw // 2, y + ch // 2
            tile = (min(GRID - 1, cy * GRID // h), min(GRID - 1, cx * GRID // w))
            crops.append(Crop(str(STYLES / file), (x, y, x + cw, y + ch), label,
                              "val" if tile in val_tiles else "train"))

    photos = _photo_sources()
    per_photo = max(1, PHOTO_CROPS // max(1, len(photos)))
    photo_label = len(files)
    for i, path in enumerate(photos):
        split = "val" if i % 5 == 0 else "train"
        try:
            with Image.open(path) as im:
                w, h = im.size
        except Exception:  # noqa: BLE001
            continue
        for _ in range(per_photo):
            frac = rng.uniform(0.3, 0.8)
            cw, ch = max(32, int(w * frac)), max(32, int(h * frac))
            x = int(rng.integers(0, max(1, w - cw)))
            y = int(rng.integers(0, max(1, h - ch)))
            crops.append(Crop(str(path), (x, y, x + cw, y + ch), photo_label, split))
    return crops, classes


# ----------------------------------------------------------------------
# dataset
# ----------------------------------------------------------------------

class CropDataset(Dataset):
    def __init__(self, crops: list[Crop], split: str, size: int = 224, train_aug: bool = True):
        self.items = [c for c in crops if c.split == split]
        ops = [transforms.Resize((size, size), antialias=True)]
        if train_aug and split == "train":
            ops += [transforms.RandomHorizontalFlip(),
                    transforms.ColorJitter(0.15, 0.15, 0.15, 0.02)]
        ops += [transforms.ToTensor(),
                transforms.Normalize(data_pets.IMAGENET_MEAN, data_pets.IMAGENET_STD)]
        self.tf = transforms.Compose(ops)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        c = self.items[i]
        with Image.open(c.path) as im:
            patch = im.convert("RGB").crop(c.box)
        return self.tf(patch), c.label


# ----------------------------------------------------------------------
# training
# ----------------------------------------------------------------------

def train(epochs: int = 6, batch_size: int = 48, lr: float = 1e-3,
          backbone_lr: float = 1e-4, use_wandb: bool = False) -> dict:
    seed_everything(1337)
    device = pick_device()
    crops, classes = build_crop_plan()
    train_ds = CropDataset(crops, "train")
    val_ds = CropDataset(crops, "val", train_aug=False)
    print(f"style classifier: {len(classes)} classes · "
          f"{len(train_ds)} train crops · {len(val_ds)} val crops")

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    model = Analyzer(backbone="resnet18", n_breeds=len(classes), hierarchical=False,
                     unfreeze=1, dropout=0.2).to(device)
    opt = torch.optim.AdamW(model.param_groups(lr, backbone_lr), weight_decay=1e-4)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    run = None
    if use_wandb:
        import wandb

        run = wandb.init(project="ai-art-studio-analyzer", name="part2-style-classifier",
                         tags=["part2", "style-classifier"],
                         config={"classes": len(classes), "epochs": epochs,
                                 "batch_size": batch_size, "lr": lr,
                                 "backbone_lr": backbone_lr,
                                 "train_crops": len(train_ds), "val_crops": len(val_ds)},
                         reinit=True)

    history = []
    best = {"val_acc": -1.0}
    best_state = None
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        tot, correct, loss_sum = 0, 0, 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(x)["breed"]
            loss = crit(out, y)
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach()) * x.size(0)
            correct += int((out.argmax(-1) == y).sum())
            tot += x.size(0)
        model.eval()
        vtot, vcorrect, vloss = 0, 0, 0.0
        photo_correct, photo_tot = 0, 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                out = model(x)["breed"]
                vloss += float(crit(out, y)) * x.size(0)
                pred = out.argmax(-1)
                vcorrect += int((pred == y).sum())
                vtot += x.size(0)
                is_photo = y == (len(classes) - 1)
                photo_tot += int(is_photo.sum())
                photo_correct += int((pred[is_photo] == y[is_photo]).sum())
        row = {"epoch": epoch, "train/loss": loss_sum / tot, "train/acc": correct / tot,
               "val/loss": vloss / vtot, "val/acc": vcorrect / vtot,
               "val/photo_recall": photo_correct / max(1, photo_tot)}
        history.append(row)
        if run is not None:
            run.log(row, step=epoch)
        print(f"[style-clf] epoch {epoch}/{epochs} train_acc {row['train/acc']:.4f} "
              f"val_acc {row['val/acc']:.4f} photo_recall {row['val/photo_recall']:.4f}")
        if row["val/acc"] > best["val_acc"]:
            best = {"val_acc": row["val/acc"], "epoch": epoch,
                    "val_photo_recall": row["val/photo_recall"]}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state:
        model.load_state_dict(best_state)
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": classes,
                "photo_class": PHOTO_CLASS, "best": best, "history": history,
                "image_size": 224,
                "crop_plan": {"grid": GRID, "val_tiles_per_painting": VAL_TILES_PER_PAINTING,
                              "crops_per_painting": CROPS_PER_PAINTING,
                              "train_crops": len(train_ds), "val_crops": len(val_ds)}}, CKPT)
    result = {"best": best, "history": history, "classes": classes,
              "minutes": (time.time() - t0) / 60,
              "task": "21-way: which of the 20 gallery paintings is this patch from, or is it a photograph",
              "negatives": "Oxford-IIIT Pet training images, plus Places365 scenes when present; development and evaluation photos are excluded by assertion"}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(result, indent=2))
    if run is not None:
        run.summary.update({f"best/{k}": v for k, v in best.items()})
        run.finish()
    print(f"[style-clf] best val_acc {best['val_acc']:.4f} (epoch {best['epoch']}), "
          f"photo recall {best['val_photo_recall']:.4f}")
    return result


# ----------------------------------------------------------------------
# inference: the score the enhancement uses
# ----------------------------------------------------------------------

class StyleScorer:
    """p(target painting | image), averaged over a fixed deterministic crop grid."""

    def __init__(self, device: torch.device, path: Path = CKPT, crops: int = 5,
                 crop_frac: float = 0.55):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        self.classes: list[str] = blob["classes"]
        self.index = {name: i for i, name in enumerate(self.classes)}
        self.photo_index = self.index[blob["photo_class"]]
        self.model = Analyzer(backbone="resnet18", n_breeds=len(self.classes),
                              hierarchical=False, unfreeze=1)
        self.model.load_state_dict(blob["state_dict"])
        self.model = self.model.to(device).eval()
        self.device = device
        self.size = blob.get("image_size", 224)
        self.n_crops = crops
        self.crop_frac = crop_frac
        self.normalize = transforms.Normalize(data_pets.IMAGENET_MEAN, data_pets.IMAGENET_STD)
        self.val_acc = blob.get("best", {}).get("val_acc")

    def _views(self, image: Image.Image) -> torch.Tensor:
        """Centre crop plus the four corners — deterministic, so scores are repeatable."""
        from torchvision.transforms import functional as TF

        w, h = image.size
        cw, ch = int(w * self.crop_frac), int(h * self.crop_frac)
        boxes = [((w - cw) // 2, (h - ch) // 2), (0, 0), (w - cw, 0), (0, h - ch), (w - cw, h - ch)]
        views = []
        for x, y in boxes[: self.n_crops]:
            patch = image.convert("RGB").crop((x, y, x + cw, y + ch)).resize(
                (self.size, self.size), Image.Resampling.BILINEAR
            )
            views.append(self.normalize(TF.to_tensor(patch)))
        return torch.stack(views).to(self.device)

    @torch.no_grad()
    def probabilities(self, image: Image.Image) -> torch.Tensor:
        logits = self.model(self._views(image))["breed"]
        return logits.softmax(-1).mean(0)

    @torch.no_grad()
    def score(self, image: Image.Image, style_file: str) -> dict[str, float]:
        probs = self.probabilities(image)
        target = self.index.get(style_file)
        if target is None:
            raise ValueError(f"{style_file!r} is not a class of the style classifier")
        return {
            "target_prob": float(probs[target]),
            "photo_prob": float(probs[self.photo_index]),
            "painting_prob": float(1.0 - probs[self.photo_index]),
            "top_class": self.classes[int(probs.argmax())],
        }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args()
    train(epochs=args.epochs, use_wandb=args.wandb)
