"""Part 1 analysis: is the baseline-to-fine-tuned gap real, and where does it come from?

Three questions the report has to answer, because a headline of "88.7% to 90.5% on test"
is thin on its own:

1. **Is the difference statistically real?** McNemar's exact test on the paired
   per-image predictions of the two models on the same 3669-image test set.
   Accuracy differences on a shared test set are paired data, so McNemar is the
   right test, not a two-proportion z-test.

2. **Where does the gain land?** Per-class accuracy deltas, the worst classes,
   and the breed pairs the frozen baseline confuses that fine-tuning fixes.

3. **Is the frozen baseline flattered by ImageNet?** ImageNet-1k already
   contains many cat and dog breeds, so a frozen ImageNet backbone starts with
   features built for exactly this task. The test set is therefore split into
   breeds that have an ImageNet-1k class and breeds that do not, and both models
   are scored on each part. If the frozen probe is strong mainly on the
   overlapping breeds and fine-tuning gains most on the rest, that is the honest
   explanation of the modest headline gap.

Writes reports/part1_analysis.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "student" / "checkpoints"
OUT = ROOT / "reports" / "part1_analysis.json"

# Reviewed by hand against the ImageNet-1k class list that ships with the
# torchvision weights. "" means the breed has no ImageNet-1k class of its own.
# Cat breeds are poorly covered by ImageNet, which only has a handful of cat
# classes, so most map to "".
IMAGENET_MATCH: dict[str, str] = {
    "Abyssinian": "",
    "American_Bulldog": "",
    "American_Pit_Bull_Terrier": "American Staffordshire terrier",
    "Basset_Hound": "basset",
    "Beagle": "beagle",
    "Bengal": "",
    "Birman": "",
    "Bombay": "",
    "Boxer": "boxer",
    "British_Shorthair": "",
    "Chihuahua": "Chihuahua",
    "Egyptian_Mau": "Egyptian cat",
    "English_Cocker_Spaniel": "cocker spaniel",
    "English_Setter": "English setter",
    "German_Shorthaired": "German short-haired pointer",
    "Great_Pyrenees": "Great Pyrenees",
    "Havanese": "",
    "Japanese_Chin": "Japanese spaniel",
    "Keeshond": "keeshond",
    "Leonberger": "Leonberg",
    "Maine_Coon": "",
    "Miniature_Pinscher": "miniature pinscher",
    "Newfoundland": "Newfoundland",
    "Persian": "Persian cat",
    "Pomeranian": "Pomeranian",
    "Pug": "pug",
    "Ragdoll": "",
    "Russian_Blue": "",
    "Saint_Bernard": "Saint Bernard",
    "Samoyed": "Samoyed",
    "Scottish_Terrier": "Scotch terrier",
    "Shiba_Inu": "",
    "Siamese": "Siamese cat",
    "Sphynx": "",
    "Staffordshire_Bull_Terrier": "Staffordshire bullterrier",
    "Wheaten_Terrier": "soft-coated wheaten terrier",
    "Yorkshire_Terrier": "Yorkshire terrier",
}



def _norm(name: str) -> str:
    """Oxford-IIIT Pet class names use spaces; the table above uses underscores."""
    return name.strip().lower().replace(" ", "_").replace("-", "_")


IMAGENET_BY_NORM: dict[str, str] = {_norm(k): v for k, v in IMAGENET_MATCH.items()}


def imagenet_class_for(breed: str) -> str:
    """The ImageNet-1k class for a breed, or "" if it has none. Raises on a typo."""
    key = _norm(breed)
    if key not in IMAGENET_BY_NORM:
        raise KeyError(f"breed {breed!r} is missing from IMAGENET_MATCH")
    return IMAGENET_BY_NORM[key]


def _exact_binom(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    try:
        from scipy.stats import binomtest

        return float(binomtest(k, n=n, p=0.5, alternative="two-sided").pvalue)
    except Exception:  # noqa: BLE001
        from math import comb

        return float(min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2**n))


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact McNemar on paired correctness vectors. a = baseline, b = fine-tuned."""
    b_only = int(np.sum(correct_a & ~correct_b))   # baseline right, fine-tuned wrong
    c_only = int(np.sum(~correct_a & correct_b))   # baseline wrong, fine-tuned right
    n = b_only + c_only
    return {
        "both_correct": int(np.sum(correct_a & correct_b)),
        "both_wrong": int(np.sum(~correct_a & ~correct_b)),
        "only_baseline_correct": b_only,
        "only_finetuned_correct": c_only,
        "discordant_pairs": n,
        "p_value_exact": _exact_binom(max(b_only, c_only), n),
        "test": "McNemar, exact two-sided binomial on the discordant pairs",
    }


def verify_imagenet_mapping() -> dict:
    """Check every non-empty mapping really is an ImageNet-1k class name."""
    from torchvision.models import ResNet18_Weights

    categories = set(ResNet18_Weights.IMAGENET1K_V1.meta["categories"])
    bad = {breed: name for breed, name in IMAGENET_MATCH.items()
           if name and name not in categories}
    matched = sum(1 for v in IMAGENET_MATCH.values() if v)
    return {"n_breeds": len(IMAGENET_MATCH), "n_with_imagenet_class": matched,
            "n_without": len(IMAGENET_MATCH) - matched,
            "unverified_names": bad,
            "imagenet_class_count": len(categories)}


def main(baseline: str = "analyzer_baseline", finetuned: str = "analyzer_finetune",
         out: str | None = None) -> None:
    out_path = Path(out) if out else OUT
    paths = {name: CKPT / f"{name}_test_logits.pt" for name in (baseline, finetuned)}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise SystemExit(f"missing test logits: {missing}")

    blobs = {name: torch.load(path, map_location="cpu", weights_only=False)
             for name, path in paths.items()}
    names = json.loads((ROOT / "data" / "pets_splits.json").read_text())["breed_names"]
    y = blobs[baseline]["breed_y"].numpy()
    assert np.array_equal(y, blobs[finetuned]["breed_y"].numpy()), \
        "the two models were evaluated on different test orders"

    pred = {name: blob["breed_logits"].argmax(-1).numpy() for name, blob in blobs.items()}
    correct = {name: (p == y) for name, p in pred.items()}

    acc = {name: float(c.mean()) for name, c in correct.items()}
    err = {name: 1.0 - v for name, v in acc.items()}
    result = {
        "test_set_size": int(len(y)),
        "accuracy": acc,
        "error_rate": err,
        "error_reduction": {
            "absolute_accuracy_gain": acc[finetuned] - acc[baseline],
            "relative_error_reduction": (err[baseline] - err[finetuned]) / err[baseline]
            if err[baseline] else 0.0,
            "statement": (
                f"the frozen baseline gets {err[baseline]:.1%} of the test set wrong and the "
                f"fine-tuned model {err[finetuned]:.1%}, which removes "
                f"{(err[baseline] - err[finetuned]) / max(err[baseline], 1e-9):.0%} of the "
                f"remaining errors"
            ),
        },
        "mcnemar": mcnemar(correct[baseline], correct[finetuned]),
    }

    # ---- per class ----
    per_class = []
    for c, breed in enumerate(names):
        mask = y == c
        if not mask.any():
            continue
        per_class.append({
            "breed": breed,
            "n": int(mask.sum()),
            "baseline_acc": float(correct[baseline][mask].mean()),
            "finetuned_acc": float(correct[finetuned][mask].mean()),
            "delta": float(correct[finetuned][mask].mean() - correct[baseline][mask].mean()),
            "has_imagenet_class": bool(imagenet_class_for(breed)),
        })
    per_class.sort(key=lambda r: r["delta"])
    result["per_class"] = per_class
    result["worst_baseline_classes"] = sorted(per_class, key=lambda r: r["baseline_acc"])[:8]
    result["largest_gains"] = per_class[-8:][::-1]
    result["largest_losses"] = per_class[:8]

    # ---- confusable pairs the baseline got wrong ----
    conf = np.zeros((len(names), len(names)), dtype=int)
    for t, p in zip(y, pred[baseline]):
        conf[t, p] += 1
    np.fill_diagonal(conf, 0)
    pairs = []
    for i in range(len(names)):
        for j in range(len(names)):
            if conf[i, j] == 0:
                continue
            fine_conf = int(np.sum((y == i) & (pred[finetuned] == j)))
            pairs.append({"true": names[i], "predicted": names[j],
                          "baseline_count": int(conf[i, j]), "finetuned_count": fine_conf})
    pairs.sort(key=lambda r: -r["baseline_count"])
    result["top_confusions"] = pairs[:15]

    # ---- ImageNet overlap split ----
    mapping = verify_imagenet_mapping()
    overlap_classes = [c for c, breed in enumerate(names) if imagenet_class_for(breed)]
    novel_classes = [c for c, breed in enumerate(names) if not imagenet_class_for(breed)]
    groups = {}
    for label, classes in (("has_imagenet_class", overlap_classes),
                           ("no_imagenet_class", novel_classes)):
        mask = np.isin(y, classes)
        if not mask.any():
            continue
        b_acc = float(correct[baseline][mask].mean())
        f_acc = float(correct[finetuned][mask].mean())
        groups[label] = {
            "n_breeds": len(classes), "n_images": int(mask.sum()),
            "baseline_acc": b_acc, "finetuned_acc": f_acc, "delta": f_acc - b_acc,
            "relative_error_reduction": (1 - f_acc) and ((1 - b_acc) - (1 - f_acc)) / (1 - b_acc)
            if b_acc < 1 else 0.0,
            "mcnemar": mcnemar(correct[baseline][mask], correct[finetuned][mask]),
        }
    result["imagenet_overlap"] = {"mapping_check": mapping, "groups": groups,
                                  "mapping": IMAGENET_MATCH}

    # ---- hierarchy: explicit species head vs species implied by the breed ----
    fine_blob = blobs[finetuned]
    if fine_blob.get("species_logits") is not None:
        b2s = np.array(torch.load(CKPT / f"{finetuned}.pt", map_location="cpu",
                                  weights_only=False)["breed_to_species"])
        sy = fine_blob["species_y"].numpy()
        s_head = fine_blob["species_logits"].argmax(-1).numpy()
        s_implied = b2s[pred[finetuned]]
        result["hierarchy"] = {
            "species_acc_explicit_head": float((s_head == sy).mean()),
            "species_acc_implied_by_breed": float((s_implied == sy).mean()),
            "consistency_head_vs_breed": float((s_head == s_implied).mean()),
            "breed_acc_when_species_head_correct": float(
                correct[finetuned][s_head == sy].mean()),
            "breed_acc_when_species_head_wrong": float(
                correct[finetuned][s_head != sy].mean()) if (s_head != sy).any() else None,
            "note": "the explicit species head is compared with the species you get for free "
                    "by mapping the predicted breed to its parent, which is the honest test "
                    "of whether the extra head earns its place",
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    result["models"] = {"baseline": baseline, "finetuned": finetuned}
    out_path.write_text(json.dumps(result, indent=2))

    print(f"test set {result['test_set_size']} images")
    print(f"  {baseline:20s} acc {acc[baseline]:.4f}  error {err[baseline]:.4f}")
    print(f"  {finetuned:20s} acc {acc[finetuned]:.4f}  error {err[finetuned]:.4f}")
    print(f"  {result['error_reduction']['statement']}")
    m = result["mcnemar"]
    print(f"  McNemar: baseline-only {m['only_baseline_correct']}, "
          f"fine-tuned-only {m['only_finetuned_correct']}, p={m['p_value_exact']:.3g}")
    if mapping["unverified_names"]:
        print(f"  !! unverified ImageNet names: {mapping['unverified_names']}")
    for label, row in groups.items():
        print(f"  {label:20s} {row['n_breeds']:2d} breeds, {row['n_images']:4d} images: "
              f"{row['baseline_acc']:.4f} -> {row['finetuned_acc']:.4f} "
              f"(Δ {row['delta']:+.4f}, McNemar p={row['mcnemar']['p_value_exact']:.3g})")
    if "hierarchy" in result:
        h = result["hierarchy"]
        print(f"  species: explicit head {h['species_acc_explicit_head']:.4f} vs "
              f"implied by breed {h['species_acc_implied_by_breed']:.4f}, "
              f"consistency {h['consistency_head_vs_breed']:.4f}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="analyzer_baseline")
    ap.add_argument("--finetuned", default="analyzer_finetune")
    ap.add_argument("--out")
    main(**vars(ap.parse_args()))
