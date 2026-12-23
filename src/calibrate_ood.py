"""Part 1 extension — open-set rejection, calibrated on validation.

The analyzer is trained on 37 cat and dog breeds, but the app receives arbitrary
photographs: landscapes, buildings, birds, people. A closed-set classifier must
answer "Abyssinian" to a photo of a waterfall, which is both wrong and
unhelpful. So the hierarchy is extended with a third decision above it:

    not a pet  ->  which species (cat / dog)  ->  which breed

The rejection decision uses a confidence score computed from the classifier's
own outputs. Five scores are compared, including two that exploit the hierarchy:

    msp_breed       max softmax probability over the 37 breeds (the standard baseline)
    maxlogit_breed  max pre-softmax logit
    energy_breed    logsumexp(logits), the negative energy (Liu et al., 2020)
    msp_species     max softmax probability of the species head
    hierarchy_prod  msp_breed * msp_species — the two levels must agree to accept

Protocol
--------
in-distribution  : the 738-image validation split (never the test split)
out-of-distribution, CALIBRATION : Places365 validation photographs, subset A
out-of-distribution, HELD-OUT    : Places365 subset B, disjoint from A, plus
                                   Flowers102 as a second, different source
The score and the threshold are chosen on validation + subset A only. Subset B
and Flowers102 are scored once, afterwards. The 20 personal photos are reported
separately and purely qualitatively; they never influence the threshold.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src import data_pets
from src.device import pick_device, seed_everything
from src.models import Analyzer

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "student" / "checkpoints"
OOD_FILE = CKPT / "ood.json"
REPORT = ROOT / "reports" / "ood_calibration.json"
EVAL20 = ROOT / "eval" / "content20"

N_CALIB = 1000
N_TEST = 1000
TARGET_TPR = 0.95


class ImageList(Dataset):
    def __init__(self, paths: list[Path], size: int):
        self.paths = paths
        self.tf = data_pets.eval_transform(size)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        with Image.open(self.paths[i]) as im:
            return self.tf(im.convert("RGB")), 0


# ----------------------------------------------------------------------
# scores
# ----------------------------------------------------------------------

def compute_scores(breed_logits: torch.Tensor,
                   species_logits: torch.Tensor | None) -> dict[str, np.ndarray]:
    probs = breed_logits.softmax(-1)
    out = {
        "msp_breed": probs.max(-1).values.numpy(),
        "maxlogit_breed": breed_logits.max(-1).values.numpy(),
        # Negative energy, i.e. logsumexp(logits): higher means more in-distribution,
        # so it points the same way as the probability-based scores.
        "energy_breed": torch.logsumexp(breed_logits, dim=-1).numpy(),
    }
    if species_logits is not None:
        sp = species_logits.softmax(-1)
        out["msp_species"] = sp.max(-1).values.numpy()
        out["hierarchy_prod"] = (probs.max(-1).values * sp.max(-1).values).numpy()
    return out


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score(in) > score(out)). Computed by rank statistics, ties counted as 0.5."""
    labels = np.concatenate([np.ones_like(pos), np.zeros_like(neg)])
    scores = np.concatenate([pos, neg])
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    uniq, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    sums = np.zeros(len(uniq))
    np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    n_pos, n_neg = len(pos), len(neg)
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def threshold_at_tpr(pos: np.ndarray, tpr: float) -> float:
    """Largest threshold that still accepts at least `tpr` of in-distribution images.

    `method="lower"` picks an actual order statistic rather than interpolating
    between two of them. With acceptance defined as `score >= threshold`, an
    interpolated value sits strictly between two samples and the realised true
    positive rate lands just *below* the target; taking the lower order statistic
    guarantees it is met.
    """
    return float(np.quantile(pos, 1.0 - tpr, method="lower"))


def rates(pos: np.ndarray, neg: np.ndarray, thr: float) -> dict[str, float]:
    return {"tpr": float((pos >= thr).mean()), "fpr": float((neg >= thr).mean())}


def aupr_out(pos: np.ndarray, neg: np.ndarray) -> float:
    """Average precision treating OOD as the positive class (lower score = OOD)."""
    scores = np.concatenate([-pos, -neg])
    labels = np.concatenate([np.zeros(len(pos)), np.ones(len(neg))])
    order = np.argsort(-scores, kind="mergesort")
    labels = labels[order]
    tp = np.cumsum(labels)
    precision = tp / np.arange(1, len(labels) + 1)
    return float((precision * labels).sum() / max(1, labels.sum()))


# ----------------------------------------------------------------------

@torch.no_grad()
def logits_for(model: Analyzer, loader: DataLoader, device: torch.device):
    breed, species = [], []
    for batch in loader:
        # PetsSplit yields (image, breed, species); ImageList yields (image, 0).
        x = batch[0]
        out = model(x.to(device))
        breed.append(out["breed"].float().cpu())
        if "species" in out:
            species.append(out["species"].float().cpu())
    return torch.cat(breed), (torch.cat(species) if species else None)


def places_paths(n_calib: int, n_test: int, seed: int = 11) -> tuple[list[Path], list[Path]]:
    from torchvision.datasets import Places365

    places = Places365(root=str(ROOT / "data" / "places365"), split="val",
                       small=True, download=False)
    reserved_file = ROOT / "data" / "dev_content_reserved.json"
    reserved = set(json.loads(reserved_file.read_text())["places365_val_indices"]) \
        if reserved_file.is_file() else set()
    allowed = np.array([i for i in range(len(places.imgs)) if i not in reserved])
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(allowed), size=min(n_calib + n_test, len(allowed)), replace=False)
    chosen = [Path(places.imgs[allowed[i]][0]) for i in pick]
    return chosen[:n_calib], chosen[n_calib:n_calib + n_test]


def flowers_paths(n: int = 500, seed: int = 13) -> list[Path]:
    try:
        from torchvision.datasets import Flowers102

        ds = Flowers102(root=str(ROOT / "data" / "flowers102"), split="test", download=True)
    except Exception as exc:  # noqa: BLE001
        print(f"   (Flowers102 unavailable: {exc})")
        return []
    rng = np.random.default_rng(seed)
    files = list(ds._image_files)
    pick = rng.choice(len(files), size=min(n, len(files)), replace=False)
    return [Path(files[i]) for i in pick]


def main(checkpoint: str = "analyzer_final.pt") -> None:
    seed_everything(1337)
    device = pick_device()
    blob = torch.load(CKPT / checkpoint, map_location="cpu", weights_only=False)
    cfg = blob["config"]
    size = blob.get("image_size", 224)
    model = Analyzer(backbone=cfg["backbone"], n_breeds=len(blob["breed_names"]),
                     hierarchical=cfg["hierarchical"], unfreeze=cfg["unfreeze"],
                     dropout=cfg["dropout"], head_hidden=cfg.get("head_hidden", 0))
    model.load_state_dict(blob["state_dict"])
    model = model.to(device).eval()

    splits = data_pets.build_splits()

    def loader_for(ds) -> DataLoader:
        return DataLoader(ds, batch_size=64, shuffle=False, num_workers=2)

    # in-distribution: validation (selection) and test (held-out reporting)
    val_dl = loader_for(data_pets.PetsSplit("val", data_pets.eval_transform(size), splits))
    test_dl = loader_for(data_pets.PetsSplit("test", data_pets.eval_transform(size), splits))
    in_val = compute_scores(*logits_for(model, val_dl, device))
    in_test = compute_scores(*logits_for(model, test_dl, device))

    calib_paths, heldout_paths = places_paths(N_CALIB, N_TEST)
    out_calib = compute_scores(*logits_for(model, loader_for(ImageList(calib_paths, size)), device))
    out_heldout = compute_scores(*logits_for(model, loader_for(ImageList(heldout_paths, size)), device))
    flowers = flowers_paths()
    out_flowers = compute_scores(*logits_for(model, loader_for(ImageList(flowers, size)), device)) \
        if flowers else {}

    # ---- choose the score on validation + calibration negatives only ----
    selection = {}
    for name in in_val:
        selection[name] = {
            "auroc_val_vs_calib": auroc(in_val[name], out_calib[name]),
            "aupr_ood_val_vs_calib": aupr_out(in_val[name], out_calib[name]),
        }
        thr = threshold_at_tpr(in_val[name], TARGET_TPR)
        selection[name]["threshold_at_95tpr"] = thr
        selection[name].update({f"calib_{k}": v
                                for k, v in rates(in_val[name], out_calib[name], thr).items()})
        print(f"{name:16s} AUROC(val vs calib) {selection[name]['auroc_val_vs_calib']:.4f} "
              f"thr {thr:.4f} TPR {selection[name]['calib_tpr']:.3f} "
              f"FPR {selection[name]['calib_fpr']:.3f}")

    best_score = max(selection, key=lambda k: selection[k]["auroc_val_vs_calib"])
    best_thr = selection[best_score]["threshold_at_95tpr"]
    print(f"\nselected score = {best_score}, threshold = {best_thr:.4f} "
          f"(95% TPR on the validation split)")

    # ---- single held-out evaluation ----
    heldout = {
        "places_subset_b": {
            "auroc": auroc(in_test[best_score], out_heldout[best_score]),
            "aupr_ood": aupr_out(in_test[best_score], out_heldout[best_score]),
            **rates(in_test[best_score], out_heldout[best_score], best_thr),
            "n_ood": len(heldout_paths),
        }
    }
    if out_flowers:
        heldout["flowers102"] = {
            "auroc": auroc(in_test[best_score], out_flowers[best_score]),
            "aupr_ood": aupr_out(in_test[best_score], out_flowers[best_score]),
            **rates(in_test[best_score], out_flowers[best_score], best_thr),
            "n_ood": len(flowers),
        }
    # the baseline score, for comparison, at its own 95%-TPR threshold
    base_thr = threshold_at_tpr(in_val["msp_breed"], TARGET_TPR)
    heldout["baseline_msp_breed_places_subset_b"] = {
        "auroc": auroc(in_test["msp_breed"], out_heldout["msp_breed"]),
        **rates(in_test["msp_breed"], out_heldout["msp_breed"], base_thr),
        "threshold": base_thr,
    }
    heldout["always_accept"] = {"auroc": 0.5, "tpr": 1.0, "fpr": 1.0}

    print("\n=== held-out open-set results (scored once) ===")
    for name, row in heldout.items():
        print(f"  {name:38s} " + "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                           for k, v in row.items()))

    # ---- qualitative check on the 20 personal photos (never used for selection) ----
    personal = sorted(p for p in EVAL20.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    personal_rows = []
    if personal:
        breed, species = logits_for(model, loader_for(ImageList(personal, size)), device)
        sc = compute_scores(breed, species)
        for i, (path, value) in enumerate(zip(personal, sc[best_score])):
            row = {"file": path.name, "score": float(value), "rejected": bool(value < best_thr)}
            if species is not None:  # what the species head says, also for rejected photos
                row["species_head"] = data_pets.SPECIES_NAMES[int(species[i].argmax())]
            personal_rows.append(row)
        n_rej = sum(1 for r in personal_rows if r["rejected"])
        print(f"\n20 personal photos: {n_rej}/{len(personal_rows)} "
              f"rejected as non-pet")

    OOD_FILE.parent.mkdir(parents=True, exist_ok=True)
    OOD_FILE.write_text(json.dumps({
        "enabled": True,
        "score": "msp" if best_score == "msp_breed" else best_score,
        "score_name": best_score,
        "threshold": best_thr,
        "target_tpr": TARGET_TPR,
        "tpr_at_threshold_on_validation": selection[best_score]["calib_tpr"],
        "fpr_at_threshold_on_calibration_ood": selection[best_score]["calib_fpr"],
        "calibrated_on": "Oxford-IIIT Pet validation split vs Places365 validation subset A",
    }, indent=2))
    REPORT.write_text(json.dumps({
        "protocol": {
            "in_distribution_selection": "Oxford-IIIT Pet validation (738 images)",
            "in_distribution_heldout": "Oxford-IIIT Pet test (3669 images)",
            "ood_calibration": f"Places365 val subset A ({len(calib_paths)} images)",
            "ood_heldout": f"Places365 val subset B ({len(heldout_paths)} images)"
                           + (f" and Flowers102 test ({len(flowers)} images)" if flowers else ""),
            "target_tpr": TARGET_TPR,
            "note": "the 20 personal photos are reported qualitatively only and never "
                    "influenced the score choice or the threshold",
        },
        "selection": selection,
        "selected": {"score": best_score, "threshold": best_thr},
        "heldout": heldout,
        "personal_photos": personal_rows,
    }, indent=2))
    print(f"\nwrote {OOD_FILE} and {REPORT}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="analyzer_final.pt")
    main(**vars(ap.parse_args()))
