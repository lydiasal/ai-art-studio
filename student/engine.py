"""ArtEngine — the inference API the AI Art Studio UI calls.

Nothing is trained here. Every model is trained by the scripts in `src/`, saved
into `student/checkpoints/`, and only loaded and run in this file.

  Part 1  analyze_subject   hierarchical pet classifier (species -> breed) with
                            open-set rejection for photos that are not pets
  Part 2  stylize           one Gatys neural style transfer with given weights
          generate          the frozen baseline, or the classifier-guided
                            enhancement of it
  Part 3  match_style       Feature B, the CLIP Semantic Curator

Models are loaded lazily, so the app's first screen draws immediately and each
model is only paid for when a tab that needs it is used.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from src.device import describe as describe_device_line  # noqa: E402
from src.device import pick_device  # noqa: E402


def find_materials() -> Path:
    """Locate the shared materials folder. This does not load a network."""
    here = Path(__file__).resolve().parent
    candidates = [
        Path(os.environ["ART_STUDIO_MATERIALS"]) if os.environ.get("ART_STUDIO_MATERIALS") else None,
        here / "materials",
        here.parent / "materials",
    ]
    for path in candidates:
        if path is not None and (path / "styles").is_dir():
            return path
    raise FileNotFoundError(
        "Could not find materials/styles. Keep student/ next to materials/ at the "
        "repository root, or set ART_STUDIO_MATERIALS to the materials folder."
    )


class ArtEngine:
    def __init__(self, materials_dir: Path | None = None):
        self.materials = Path(materials_dir) if materials_dir else find_materials()
        manifest = self.materials / "styles" / "manifest.json"
        self.styles = json.loads(manifest.read_text(encoding="utf-8"))
        for item in self.styles:
            item["path"] = str(self.materials / "styles" / item["file"])
        self.style_by_file = {item["file"]: item for item in self.styles}
        self.checkpoint_dir = Path(__file__).resolve().parent / "checkpoints"
        self.gallery_dir = Path(__file__).resolve().parent / "outputs" / "gallery"

        self.device = pick_device()
        self._analyzer = None
        self._analyzer_blob = None
        self._ood = None
        self._transfer = None
        self._scorer = None
        self._enhancer = None
        self._curator = None
        self._curator_blob = None
        self._policy = None
        self._card = None

        self.style_policy = self._load_style_policy()

    # ------------------------------------------------------------------
    # lazy loading
    # ------------------------------------------------------------------

    def _ckpt(self, name: str) -> Path:
        path = self.checkpoint_dir / name
        if not path.is_file():
            raise RuntimeError(
                f"Missing checkpoint {path.name}. Train it first with the scripts in src/ "
                f"(see README). Expected at {path}."
            )
        return path

    def _load_style_policy(self) -> dict:
        """The dictionary the sidebar reads. Falls back to a visible placeholder."""
        path = self.checkpoint_dir / "style_policy.json"
        if not path.is_file():
            return {
                "status": "placeholder",
                "baseline": {"steps": None, "size": 256, "content_weight": None,
                             "style_weight": None, "content_layer": None,
                             "style_layer_weights": {}, "optimizer": None},
                "enhancement": {"name": "classifier_guided_candidate_search",
                                "uses_search": False, "trials": None},
            }
        from src.enhance import StylePolicy

        self._policy = StylePolicy.load(path)
        base = self._policy.baseline
        enh = self._policy.enhancement
        return {
            "status": "frozen",
            "baseline": {
                "steps": base.steps, "size": base.size,
                "content_weight": base.content_weight, "style_weight": base.style_weight,
                "content_layer": base.content_layer,
                "style_layer_weights": dict(base.style_layer_weights),
                "optimizer": base.optimizer, "init": base.init,
            },
            "enhancement": {
                "name": enh.name,
                "uses_search": True,
                "trials": len(enh.candidates(base)),
            },
        }

    @property
    def policy(self):
        if self._policy is None:
            self._load_style_policy()
        if self._policy is None:
            raise RuntimeError(
                "No frozen style policy. Run `python -m src.tune_style` to choose and save "
                "the baseline before using the Generate tab."
            )
        return self._policy

    @property
    def analyzer(self):
        if self._analyzer is None:
            from src.models import Analyzer

            blob = torch.load(self._ckpt("analyzer_final.pt"), map_location="cpu",
                              weights_only=False)
            cfg = blob["config"]
            model = Analyzer(
                backbone=cfg["backbone"], n_breeds=len(blob["breed_names"]),
                hierarchical=cfg["hierarchical"], unfreeze=cfg["unfreeze"],
                dropout=cfg["dropout"], head_hidden=cfg.get("head_hidden", 0),
            )
            model.load_state_dict(blob["state_dict"])
            self._analyzer = model.to(self.device).eval()
            self._analyzer_blob = blob
        return self._analyzer

    @property
    def ood(self) -> dict:
        """Open-set rejection settings calibrated on validation."""
        if self._ood is None:
            path = self.checkpoint_dir / "ood.json"
            self._ood = json.loads(path.read_text()) if path.is_file() else {
                "enabled": False, "reason": "no ood.json; rejection disabled",
            }
        return self._ood

    @property
    def transfer(self):
        if self._transfer is None:
            from src.nst import StyleTransfer

            self._transfer = StyleTransfer(self.device, avg_pool=self.policy.baseline.avg_pool)
        return self._transfer

    @property
    def scorer(self):
        if self._scorer is None:
            from src.style_classifier import StyleScorer

            self._scorer = StyleScorer(self.device, self._ckpt("style_classifier.pt"))
        return self._scorer

    @property
    def enhancer(self):
        if self._enhancer is None:
            from src.enhance import Enhancer

            self._enhancer = Enhancer(self.transfer, self.scorer, self.policy)
        return self._enhancer

    @property
    def curator(self):
        if self._curator is None:
            from src.curator import Clip, Curator, CuratorConfig

            blob = torch.load(self._ckpt("curator.pt"), map_location="cpu", weights_only=False)
            clip = Clip(self.device)
            head, fusion, cfg = blob.get("head"), blob.get("fusion"), blob["config"]
            curator = Curator(clip, self.styles, head=head.to(self.device) if head is not None else None,
                              fusion=fusion.to(self.device) if fusion is not None else None)
            self._curator = (curator, CuratorConfig(**{k: v for k, v in cfg.items()
                                                       if k in CuratorConfig.__dataclass_fields__}))
            self._curator_blob = blob
        return self._curator

    # ------------------------------------------------------------------
    # REQUIRED — Parts 1 and 2
    # ------------------------------------------------------------------

    def describe_device(self) -> str:
        return describe_device_line(self.device)

    def model_card(self) -> dict:
        """Cached: Streamlit calls this on every rerun, and it reads checkpoints."""
        if self._card is None:
            self._card = self._build_model_card()
        return self._card

    def _build_model_card(self) -> dict:
        base = self.style_policy.get("baseline", {})
        subject = "Not trained yet — run `python -m src.train_analyzer`."
        analyzer_ckpt = self.checkpoint_dir / "analyzer_final.pt"
        if analyzer_ckpt.is_file():
            blob = torch.load(analyzer_ckpt, map_location="cpu", weights_only=False)
            test = blob.get("test", {})
            cfg = blob.get("config", {})
            levels = "species -> breed" if cfg.get("hierarchical") else "breed"
            ood = self.ood
            reject = (f", rejects non-pets when the max breed logit < {ood['threshold']:.3f} "
                      f"({ood.get('score_name')})" if ood.get("enabled") else "")
            subject = (
                f"analyzer_final.pt — {cfg.get('backbone', 'resnet18')} fine-tuned "
                f"({levels}, {len(blob.get('breed_names', []))} breeds), "
                f"test top-1 {test.get('breed_acc', float('nan')):.1%}, "
                f"macro-F1 {test.get('breed_macro_f1', float('nan')):.1%}{reject}"
            )

        style = "No frozen baseline yet — run `python -m src.tune_style`."
        if self.style_policy.get("status") == "frozen":
            clf = "style_classifier.pt"
            if (self.checkpoint_dir / clf).is_file():
                sblob = torch.load(self.checkpoint_dir / clf, map_location="cpu",
                                   weights_only=False)
                acc = sblob.get("best", {}).get("val_acc")
                clf = f"{clf} (21-way painting/photo patch classifier; val acc {acc:.1%} on a split that overlaps the training crops, see report §2.4)"
            style = (
                f"Gatys NST on VGG-19 via forward hooks — baseline: {base.get('steps')} "
                f"{base.get('optimizer')} steps at {base.get('size')}px, content "
                f"{base.get('content_weight'):g} / style {base.get('style_weight'):g} "
                f"on {base.get('content_layer')}; enhanced: candidate search scored by {clf}"
                f" · frozen procedure: {base.get('steps')} steps, {base.get('size')} px, "
                f"{self.style_policy['enhancement']['trials']} trials; other sidebar values "
                f"run an unevaluated variant"
            )

        features: dict[str, str] = {}
        if (self.checkpoint_dir / "curator.pt").is_file():
            cblob = torch.load(self.checkpoint_dir / "curator.pt", map_location="cpu",
                               weights_only=False)
            # `test_metrics` in curator.pt holds the 'final' split (run_feature_b.py:213).
            tm = cblob.get("test_metrics", {})
            bm = cblob.get("baseline_test_metrics", {})
            features["B"] = (
                f"CLIP ViT-B-32-quickgelu (OpenAI weights) retrieval over {len(self.styles)} "
                f"paintings, improved by {cblob.get('config', {}).get('name', 'prompt ensembling')}"
                f" — nDCG@5 on the held-out 'final' split {bm.get('ndcg_at_5', float('nan')):.3f} → "
                f"{tm.get('ndcg_at_5', float('nan')):.3f}"
            )
        return {"subject": subject, "style": style, "features": features}

    # ---------------- Part 1 ----------------

    def analyze_subject(self, image: Image.Image) -> dict:
        """Classify one photo: species, breed, and whether it is a pet at all."""
        model = self.analyzer
        blob = self._analyzer_blob
        breed_names = blob["breed_names"]
        species_names = blob.get("species_names", ["cat", "dog"])
        b2s = torch.tensor(blob["breed_to_species"])
        size = blob.get("image_size", 224)

        from src.data_pets import eval_transform

        x = eval_transform(size)(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = model(x)
        breed_probs = out["breed"].softmax(-1).squeeze(0).cpu()
        breed_idx = int(breed_probs.argmax())
        breed_conf = float(breed_probs[breed_idx])

        if "species" in out:
            species_probs = out["species"].softmax(-1).squeeze(0).cpu()
            species_idx = int(species_probs.argmax())
            species_conf = float(species_probs[species_idx])
        else:
            species_idx = int(b2s[breed_idx])
            species_conf = float(breed_probs[(b2s == species_idx)].sum())

        detail = (
            f"analyzer_final.pt · {blob['config'].get('backbone', 'resnet18')}, "
            f"{len(breed_names)} breeds, test top-1 "
            f"{blob.get('test', {}).get('breed_acc', float('nan')):.1%}"
        )

        ood = self.ood
        if ood.get("enabled"):
            score = self._ood_score(out["breed"].squeeze(0).cpu(),
                                    out["species"].squeeze(0).cpu() if "species" in out else None,
                                    ood)
            if score < ood["threshold"]:
                return {
                    "label": "not a cat or dog",
                    "confidence": None,
                    "detail": detail + (
                        f" · open-set score {score:.3f} < threshold {ood['threshold']:.3f} "
                        f"({ood.get('score_name', ood.get('score'))}, calibrated on validation; "
                        f"TPR {ood.get('tpr_at_threshold_on_validation', float('nan')):.0%} on "
                        f"validation pets, FPR "
                        f"{ood.get('fpr_at_threshold_on_calibration_ood', float('nan')):.0%} on the "
                        f"calibration non-pets (Places365 subset A))"
                    ),
                    "rejected": True,
                    "reason": (
                        "This photo does not look like one of the 37 cat and dog breeds the "
                        "analyzer was trained on, so no breed is reported. The closest class "
                        f"would have been {breed_names[breed_idx]} ({breed_conf:.0%})."
                    ),
                }

        top = torch.topk(breed_probs, k=min(5, len(breed_names)))
        return {
            "label": breed_names[breed_idx],
            "confidence": breed_conf,
            "detail": detail,
            "hierarchy": [
                {"level": "species", "label": species_names[species_idx], "confidence": species_conf},
                {"level": "breed", "label": breed_names[breed_idx], "confidence": breed_conf},
            ],
            "scores": {breed_names[int(i)]: float(v) for v, i in zip(top.values, top.indices)},
        }

    @staticmethod
    def _ood_score(breed_logits: torch.Tensor, species_logits: torch.Tensor | None,
                   ood: dict) -> float:
        """The open-set score, computed exactly as src/calibrate_ood.py does.

        Higher means more in-distribution for every variant, so one threshold
        comparison works whichever score the calibration selected.
        """
        name = ood.get("score_name") or ood.get("score", "msp_breed")
        probs = breed_logits.softmax(-1)
        if name in ("msp", "msp_breed"):
            return float(probs.max())
        if name == "maxlogit_breed":
            return float(breed_logits.max())
        if name == "energy_breed":
            return float(torch.logsumexp(breed_logits, dim=-1))
        if name in ("msp_species", "hierarchy_prod"):
            if species_logits is None:
                raise ValueError(f"{name!r} needs a model with a species head")
            species = float(species_logits.softmax(-1).max())
            return species if name == "msp_species" else float(probs.max()) * species
        raise ValueError(f"unknown open-set score {name!r}")

    # ---------------- Part 2 ----------------

    def stylize(
        self,
        content_image: Image.Image,
        style_image: Image.Image,
        steps: int = 300,
        content_weight: float = 1.0,
        style_weight: float = 1.0,
        size: int = 256,
        progress=None,
        style_name: str = "",
        **kwargs,
    ) -> dict:
        """One Gatys transfer with exactly the weights given. No search here."""
        cfg = self.policy.baseline.replace(
            steps=int(steps), size=int(size),
            content_weight=float(content_weight), style_weight=float(style_weight),
        )
        out = self.transfer.paint(content_image, style_image, cfg, progress=progress)
        return {
            "image": out["image"],
            "style_name": style_name,
            "content_weight": cfg.content_weight,
            "style_weight": cfg.style_weight,
            "steps": cfg.steps,
            "size": cfg.size,
            "seconds": out["seconds"],
            "content_loss": out["content_loss"],
            "style_loss": out["style_loss"],
            "optimizer": cfg.optimizer,
        }

    def generate(
        self,
        content_image: Image.Image,
        style_image: Image.Image,
        mode: str = "enhanced",
        steps: int | None = None,
        size: int | None = None,
        progress=None,
        style_name: str = "",
        **kwargs,
    ) -> dict:
        """Part 2's Generate button: the frozen baseline, or its enhancement."""
        base = self.policy.baseline
        cfg = base.replace(
            steps=int(steps) if steps else base.steps,
            size=int(size) if size else base.size,
        )
        style_file = self._style_file_for(style_name, style_image)

        def packed(out: dict, mode_name: str, reason: str = "") -> dict:
            return {
                "image": out["image"],
                "style_name": style_name,
                "content_weight": out.get("content_weight", cfg.content_weight),
                "style_weight": out.get("style_weight", cfg.style_weight),
                "steps": cfg.steps,
                "size": cfg.size,
                "seconds": out.get("search_seconds") or out["seconds"],
                "paint_seconds": out["seconds"],
                "content_loss": out["content_loss"],
                "style_loss": out["style_loss"],
                "optimizer": cfg.optimizer,
                "mode": mode_name,
                "fallback_reason": reason,
                "candidate": out.get("candidate", "baseline"),
                "target_prob": out.get("target_prob"),
                "trials": out.get("trials"),
                "search_seconds": out.get("search_seconds"),
            }

        if mode == "baseline":
            return packed(self._baseline(content_image, style_image, cfg, progress),
                          "baseline")

        try:
            if style_file is None:
                raise ValueError(
                    "the selected painting is not one of the gallery files the style "
                    "classifier knows, so the guided search cannot score candidates"
                )
            out = self.enhancer.enhance(content_image, style_image, style_file, cfg,
                                        trials=kwargs.get("trials"), progress=progress)
            return packed(out, "enhanced")
        except Exception as exc:  # noqa: BLE001
            fallback = self._baseline(content_image, style_image, cfg, progress)
            return packed(fallback, "baseline_fallback", f"{type(exc).__name__}: {exc}")

    def _style_file_for(self, style_name: str, style_image: Image.Image) -> str | None:
        """The UI passes the painting's title; map it back to its gallery filename."""
        for item in self.styles:
            if item["title"] == style_name or item["file"] == style_name:
                return item["file"]
        path = getattr(style_image, "filename", "") or ""
        name = Path(path).name
        return name if name in self.style_by_file else None

    def _baseline(self, content_image: Image.Image, style_image: Image.Image, cfg,
                  progress=None) -> dict:
        """The frozen baseline paint, the same image as `Enhancer.baseline_paint`, but
        without building the enhancer, so it does not need the style classifier."""
        out = self.transfer.paint(content_image, style_image, cfg, progress=progress)
        out["candidate"] = "baseline"
        return out

    # ------------------------------------------------------------------
    # PART 3 — Feature B, Semantic Curator
    # ------------------------------------------------------------------

    def match_style(self, prompt: str, k: int = 5) -> dict:
        if not prompt or not prompt.strip():
            raise ValueError("type a description of the style you want first")
        curator, cfg = self.curator
        t0 = time.time()
        ranked = curator.rank(prompt.strip(), cfg, k=k)
        blob = self._curator_blob or {}
        tm = blob.get("test_metrics", {})
        return {
            "ranked": [
                {"file": r["file"], "title": r["title"], "artist": r["artist"],
                 "score": r["score"]}
                for r in ranked
            ],
            "method": (
                f"CLIP ViT-B-32-quickgelu (OpenAI weights) cosine similarity, {cfg.name} "
                f"(nDCG@5 on the held-out 'final' split {tm.get('ndcg_at_5', float('nan')):.3f}, "
                f"P@1 {tm.get('p_at_1', float('nan')):.2f}) · {time.time() - t0:.2f}s"
            ),
            "prompt": prompt.strip(),
        }

    # ------------------------------------------------------------------
    # PART 3 — features we did not implement stay placeholders
    # ------------------------------------------------------------------

    def encode_image(self, image: Image.Image, source: dict) -> dict:
        raise NotImplementedError("encode_image")

    def decode_image(self, item: dict) -> Image.Image:
        raise NotImplementedError("decode_image")

    def match_vibe(self, journal: str) -> dict:
        raise NotImplementedError("match_vibe")

    def advise_styles(self, image: Image.Image, k: int = 5) -> dict:
        raise NotImplementedError("advise_styles")

    def custom_feature(self, image: Image.Image, note: str, **kwargs) -> dict:
        raise NotImplementedError("custom_feature")
