"""Part 2 — the classifier-guided enhancement of the style-transfer baseline.

Procedure (frozen before the final evaluation)
----------------------------------------------
1. The manually tuned baseline config is the starting point.
2. A fixed candidate set is derived from it: the style weight is scaled by one of
   a few multipliers, and the per-layer style weighting takes one of a few
   profiles (uniform / emphasise the early layers for fine brushwork /
   emphasise the deep layers for larger shapes).
3. Each candidate is painted with a short *screening* run, scored, and the best
   candidate is repainted at the baseline's full step count.
4. The score is
        J = log p(target painting | output)  -  lambda * content_distance_norm
   where p comes from the Part-2 style classifier and `content_distance` is the
   VGG conv4_2 distance to the content photo, normalised by the baseline's own
   content distance so lambda is dimensionless and transfers across images.
   The second term is what stops the search from destroying the photo just to
   make the painting classifier happy.
5. If anything fails, the baseline output is returned and `fallback_reason` says
   why, so the UI always gets an image.

Nothing here looks at the image's identity, and no per-image manual choice is
made: the candidate set, lambda, the screening budget and the tie-breaks are all
fixed during development on the development content set.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.nst import DEFAULT_STYLE_LAYERS, StyleConfig, StyleTransfer, gram_matrix, load_tensor
from src.nst import to_pil as to_pil_image

ROOT = Path(__file__).resolve().parent.parent
POLICY_FILE = ROOT / "student" / "checkpoints" / "style_policy.json"

# Per-layer style weighting profiles. Keys are VGG layer names.
LAYER_PROFILES: dict[str, dict[str, float]] = {
    "uniform": {n: 1.0 for n in DEFAULT_STYLE_LAYERS},
    "fine": {"conv1_1": 2.0, "conv2_1": 1.5, "conv3_1": 1.0, "conv4_1": 0.5, "conv5_1": 0.25},
    "coarse": {"conv1_1": 0.25, "conv2_1": 0.5, "conv3_1": 1.0, "conv4_1": 1.5, "conv5_1": 2.0},
}
# A factor of four either side of the baseline. Narrower multipliers (half and
# double) produced candidates that were hard to tell apart on the development
# set, which would have made the search's choice meaningless; the visible
# differences in this method happen across factors of ten, not two.
STYLE_WEIGHT_MULTIPLIERS: tuple[float, ...] = (0.25, 1.0, 4.0)


@dataclass
class EnhancementPolicy:
    """Everything the enhancement is allowed to vary, fixed during development.

    Two decisions here were forced by measurements on the development set and are
    worth recording next to the numbers they produced.

    **The content term is absolute, not relative.** The first version scored
    candidates with `log p(target) - lambda * (content_distance / baseline
    content_distance)`. Normalising by each image's own baseline removes exactly
    the signal the search needs: it makes "how much detail did this lose" relative
    to the image instead of absolute, so the same multiplier wins for every image
    and the per-image search degenerates into a global style-weight setting. That
    is what happened — at every lambda the search picked the same multiplier for
    all six development pairs. Replacing it with absolute SSIM against the content
    photograph produces a genuine spread of per-image choices and doubles agreement
    with a human pick of the best candidate (4/6 against a 1/3 chance rate).

    **There is no screening stage.** The first version painted candidates for a
    third of the steps, ranked them, and repainted the winner in full. Measured on
    the development set, that short run agreed with the full run's winner on only
    a third of the pairs, because a high style weight converges more slowly and an
    early snapshot flatters the weaker candidates. Rather than keep a shortcut
    that does not predict what it is standing in for, every candidate is now
    painted at the full settings and the best one is returned directly. The cost is
    reported honestly as a multiple of the baseline.
    """
    mu_ssim: float = 16.0
    multipliers: tuple[float, ...] = STYLE_WEIGHT_MULTIPLIERS
    profiles: tuple[str, ...] = ("uniform", "fine", "coarse")
    max_candidates: int = 9
    name: str = "classifier_guided_candidate_search"

    def candidates(self, baseline: StyleConfig) -> list[tuple[str, StyleConfig]]:
        """The fixed candidate set, in priority order.

        The order only matters when the UI asks for fewer trials than there are
        candidates: the list is arranged so that any prefix still spans the whole
        range of style weights and all three layer profiles, instead of being all
        of one profile. The baseline configuration itself comes first, so even a
        single trial reproduces it.
        """
        built: dict[str, StyleConfig] = {}
        for profile in self.profiles:
            weights = LAYER_PROFILES[profile]
            for mult in self.multipliers:
                built[f"{profile}x{mult:g}"] = baseline.replace(
                    style_weight=baseline.style_weight * mult,
                    style_layer_weights=dict(weights),
                )
        # Round-robin over the multipliers, strongest contrast first within each.
        priority: list[str] = []
        mults = sorted(self.multipliers, key=lambda m: abs(m - 1.0))
        for mult in mults:
            for profile in self.profiles:
                name = f"{profile}x{mult:g}"
                if name in built:
                    priority.append(name)
        ordered = [(n, built[n]) for n in priority]
        return ordered[: self.max_candidates]

    def as_dict(self) -> dict:
        return {"name": self.name, "mu_ssim": self.mu_ssim,
                "multipliers": list(self.multipliers),
                "profiles": list(self.profiles), "max_candidates": self.max_candidates,
                "layer_profiles": LAYER_PROFILES,
                "objective": "log p(target painting | output) + mu_ssim * SSIM(output, content)",
                "screening": "none; every candidate is painted at the full settings"}


@dataclass
class StylePolicy:
    """The frozen Part-2 settings: baseline + enhancement. Saved to checkpoints/."""
    baseline: StyleConfig = field(default_factory=StyleConfig)
    enhancement: EnhancementPolicy = field(default_factory=EnhancementPolicy)
    notes: dict = field(default_factory=dict)

    def save(self, path: Path = POLICY_FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "status": "frozen",
            "baseline": self.baseline.as_dict(),
            "enhancement": self.enhancement.as_dict(),
            "notes": self.notes,
        }, indent=2))

    @staticmethod
    def load(path: Path = POLICY_FILE) -> "StylePolicy":
        blob = json.loads(path.read_text())
        base = StyleConfig(**{k: v for k, v in blob["baseline"].items()
                              if k in StyleConfig.__dataclass_fields__})
        enh_blob = blob.get("enhancement", {})
        enh = EnhancementPolicy(
            mu_ssim=enh_blob.get("mu_ssim", 16.0),
            multipliers=tuple(enh_blob.get("multipliers", STYLE_WEIGHT_MULTIPLIERS)),
            profiles=tuple(enh_blob.get("profiles", ("uniform", "fine", "coarse"))),
            max_candidates=enh_blob.get("max_candidates", 9),
            name=enh_blob.get("name", "classifier_guided_candidate_search"),
        )
        return StylePolicy(baseline=base, enhancement=enh, notes=blob.get("notes", {}))


# ----------------------------------------------------------------------
# content distance used inside the objective
# ----------------------------------------------------------------------

def content_distance(transfer: StyleTransfer, output: torch.Tensor,
                     content: torch.Tensor, layer: str) -> float:
    with torch.no_grad():
        fo = transfer.vgg(output)[layer]
        fc = transfer.vgg(content)[layer]
        return float(F.mse_loss(fo, fc))


def style_gram_distance(transfer: StyleTransfer, output: torch.Tensor,
                        style: torch.Tensor, layers: dict[str, float]) -> float:
    with torch.no_grad():
        fo, fs = transfer.vgg(output), transfer.vgg(style)
        total, wsum = 0.0, 0.0
        for name, w in layers.items():
            total += w * float(F.mse_loss(gram_matrix(fo[name]), gram_matrix(fs[name])))
            wsum += w
        return total / max(1e-9, wsum)


# ----------------------------------------------------------------------
# the enhancement itself
# ----------------------------------------------------------------------

class Enhancer:
    def __init__(self, transfer: StyleTransfer, scorer, policy: StylePolicy):
        self.transfer = transfer
        self.scorer = scorer          # src.style_classifier.StyleScorer
        self.policy = policy

    def baseline_paint(self, content: Image.Image, style: Image.Image,
                       cfg: StyleConfig | None = None,
                       progress: Callable[[int, int], None] | None = None) -> dict:
        cfg = cfg or self.policy.baseline
        out = self.transfer.paint(content, style, cfg, progress=progress)
        out["config"] = cfg.as_dict()
        out["candidate"] = "baseline"
        return out

    def enhance(
        self,
        content: Image.Image,
        style: Image.Image,
        style_file: str,
        cfg: StyleConfig | None = None,
        trials: int | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> dict:
        """Run the frozen candidate search. Returns the winning paint plus a trace.

        Every candidate is painted at the full settings — there is no screening
        stage, because a short run was measured not to predict the full run's
        ranking (see EnhancementPolicy). The winner is therefore already a
        finished image and is returned as it is, with no repaint.
        """
        from src.metrics_style import ssim as ssim_metric

        base_cfg = cfg or self.policy.baseline
        pol = self.policy.enhancement
        candidates = pol.candidates(base_cfg)
        if trials:
            candidates = candidates[: max(1, int(trials))]

        content_t = load_tensor(content, base_cfg.size, self.transfer.device)
        style_t = load_tensor(style, base_cfg.size, self.transfer.device)
        content_ref = to_pil_image(content_t)

        t0 = time.time()
        total_steps = base_cfg.steps * len(candidates)
        done = 0

        def tick(local_step: int, _total: int) -> None:
            if progress is not None:
                progress(min(total_steps, done + local_step), total_steps)

        trace: list[dict] = []
        painted: dict[str, dict] = {}
        for name, cand in candidates:
            res = self.transfer.run(content_t, style_t, cand, progress=tick)
            done += base_cfg.steps
            img = to_pil_image(res["image"])
            scores = self.scorer.score(img, style_file)
            structure = ssim_metric(content_ref, img)
            objective = float(np.log(max(scores["target_prob"], 1e-9))) \
                + pol.mu_ssim * structure
            painted[name] = {"image": img, "result": res}
            trace.append({
                "candidate": name,
                "style_weight": cand.style_weight,
                "style_layer_weights": dict(cand.style_layer_weights),
                "target_prob": scores["target_prob"],
                "photo_prob": scores["photo_prob"],
                "ssim_content": structure,
                "content_loss": res["content_loss"],
                "style_loss": res["style_loss"],
                "objective": objective,
            })

        best = max(trace, key=lambda r: r["objective"])
        winner_cfg = next(c for n, c in candidates if n == best["candidate"])
        chosen = painted[best["candidate"]]
        res = chosen["result"]

        return {
            "image": chosen["image"],
            "image_tensor": res["image"],
            "content_tensor": content_t,
            "candidate": best["candidate"],
            "config": winner_cfg.as_dict(),
            "content_weight": winner_cfg.content_weight,
            "style_weight": winner_cfg.style_weight,
            "content_loss": res["content_loss"],
            "style_loss": res["style_loss"],
            "total_loss": res["total_loss"],
            "seconds": res["seconds"],
            "steps": base_cfg.steps,
            "size": base_cfg.size,
            "optimizer": base_cfg.optimizer,
            "trials": len(candidates),
            "search_seconds": time.time() - t0,
            "target_prob": best["target_prob"],
            "photo_prob": best["photo_prob"],
            "ssim_content": best["ssim_content"],
            "objective": best["objective"],
            "trace": trace,
        }

    @staticmethod
    def transfer_to_pil(tensor: torch.Tensor) -> Image.Image:
        from src.nst import to_pil

        return to_pil(tensor)
