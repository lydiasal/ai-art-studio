"""Part 2 — Neural Style Transfer (Gatys, Ecker & Bethge 2016).

Implements the method from scratch:
  * intermediate VGG-19 activations are captured with **PyTorch forward hooks**
    (`torch.nn.Module.register_forward_hook`), not by slicing the network;
  * content loss  = MSE between the content image's and the generated image's
    activations at one chosen layer;
  * style loss    = weighted MSE between Gram matrices of the style image's and
    the generated image's activations at several layers;
  * the VGG-19 weights stay frozen; only the generated image's pixels are
    optimised.

Everything is float32 (MPS has no float64).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models import VGG19_Weights, vgg19
from torchvision.transforms import functional as TF

# torchvision's vgg19.features indices for the named conv layers used by Gatys.
VGG19_LAYERS: dict[str, int] = {
    "conv1_1": 0, "conv1_2": 2,
    "conv2_1": 5, "conv2_2": 7,
    "conv3_1": 10, "conv3_2": 12, "conv3_3": 14, "conv3_4": 16,
    "conv4_1": 19, "conv4_2": 21, "conv4_3": 23, "conv4_4": 25,
    "conv5_1": 28, "conv5_2": 30, "conv5_3": 32, "conv5_4": 34,
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Gatys' own choices, and our defaults.
DEFAULT_CONTENT_LAYER = "conv4_2"
DEFAULT_STYLE_LAYERS: tuple[str, ...] = ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")


# ----------------------------------------------------------------------
# Image <-> tensor
# ----------------------------------------------------------------------

def load_tensor(image: Image.Image, size: int, device: torch.device,
                max_aspect: float = 1.6) -> torch.Tensor:
    """Resize the short side to `size`, keeping the aspect ratio, and return 1x3xHxW in [0,1].

    The long side is capped at `max_aspect * size` so a very tall phone photo stays
    recognisably itself instead of being centre-cropped into a square — most of the
    evaluation photographs are 945x2048, and a square crop would throw away two
    thirds of them. The cap keeps the cost of a step bounded.

    Gram matrices are normalised by the number of spatial positions, so the style
    image's shape does not have to match the content image's.
    """
    img = image.convert("RGB")
    img = TF.resize(img, size, antialias=True)          # short side -> size
    width, height = img.size
    limit = int(round(size * max_aspect))
    if max(width, height) > limit:
        img = TF.center_crop(img, [min(height, limit), min(width, limit)])
    return TF.to_tensor(img).unsqueeze(0).to(device=device, dtype=torch.float32)


def to_pil(tensor: torch.Tensor) -> Image.Image:
    return TF.to_pil_image(tensor.detach().clamp(0, 1).squeeze(0).cpu())


def gram_matrix(feat: torch.Tensor) -> torch.Tensor:
    """Gram matrix of one feature map, normalised by the number of elements.

    feat: 1 x C x H x W  ->  C x C. Dividing by C*H*W keeps the loss scale
    independent of layer size, so one style_weight works across layers.
    """
    b, c, h, w = feat.shape
    flat = feat.reshape(b * c, h * w)
    return (flat @ flat.t()) / (c * h * w)


# ----------------------------------------------------------------------
# The hooked, frozen VGG-19 feature extractor
# ----------------------------------------------------------------------

class VGGFeatures(torch.nn.Module):
    """Frozen VGG-19 that returns the activations of named layers, captured by hooks."""

    def __init__(self, layers: Iterable[str], device: torch.device, avg_pool: bool = True):
        super().__init__()
        self.layer_names = list(dict.fromkeys(layers))
        unknown = [n for n in self.layer_names if n not in VGG19_LAYERS]
        if unknown:
            raise ValueError(f"unknown VGG layers: {unknown}; known: {sorted(VGG19_LAYERS)}")
        features = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features
        if avg_pool:
            # Gatys reports average pooling gives slightly more pleasing results.
            for i, mod in enumerate(features):
                if isinstance(mod, torch.nn.MaxPool2d):
                    features[i] = torch.nn.AvgPool2d(kernel_size=2, stride=2)
        last = max(VGG19_LAYERS[n] for n in self.layer_names)
        self.features = features[: last + 1].to(device).eval()
        for p in self.features.parameters():
            p.requires_grad_(False)

        self._captured: dict[str, torch.Tensor] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        for name in self.layer_names:
            idx = VGG19_LAYERS[name]
            self._handles.append(
                self.features[idx].register_forward_hook(self._make_hook(name))
            )
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1))

    def _make_hook(self, name: str) -> Callable:
        def hook(_module, _inputs, output):
            self._captured[name] = output
        return hook

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """image: 1x3xHxW in [0,1]. Returns {layer_name: activation}."""
        self._captured = {}
        self.features((image - self.mean) / self.std)
        missing = [n for n in self.layer_names if n not in self._captured]
        if missing:
            raise RuntimeError(f"hooks did not fire for {missing}")
        return dict(self._captured)

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


# ----------------------------------------------------------------------
# Config + the optimisation loop
# ----------------------------------------------------------------------

@dataclass
class StyleConfig:
    """One complete, reproducible style-transfer setting."""
    steps: int = 300
    size: int = 384
    content_weight: float = 1.0
    style_weight: float = 1e6
    tv_weight: float = 0.0
    content_layer: str = DEFAULT_CONTENT_LAYER
    style_layer_weights: dict[str, float] = field(
        default_factory=lambda: {n: 1.0 for n in DEFAULT_STYLE_LAYERS}
    )
    # Adam is the default: see src/compare_optimizers.py — L-BFGS is not monotonic
    # in the style weight here, because the gradient magnitude scales with it and
    # the per-step line search stalls at large weights.
    optimizer: str = "adam"           # "adam" or "lbfgs"
    lr: float | None = None           # None -> 0.02 for adam, 1.0 for lbfgs
    init: str = "content"             # "content" | "noise" | "content+noise"
    avg_pool: bool = True
    seed: int = 1337

    def as_dict(self) -> dict:
        return {
            "steps": self.steps, "size": self.size,
            "content_weight": self.content_weight, "style_weight": self.style_weight,
            "tv_weight": self.tv_weight, "content_layer": self.content_layer,
            "style_layer_weights": dict(self.style_layer_weights),
            "optimizer": self.optimizer, "lr": self.lr, "init": self.init,
            "avg_pool": self.avg_pool, "seed": self.seed,
        }

    def replace(self, **kw) -> "StyleConfig":
        data = self.as_dict()
        data.update(kw)
        return StyleConfig(**data)


def total_variation(img: torch.Tensor) -> torch.Tensor:
    return (img[..., 1:, :] - img[..., :-1, :]).abs().mean() + \
           (img[..., :, 1:] - img[..., :, :-1]).abs().mean()


class StyleTransfer:
    """Reusable engine: builds the hooked VGG once, then paints many images."""

    #: Layers the engine may ask for. Only these are hooked, because every hooked
    #: layer keeps an activation alive for autograd on every forward pass.
    DEFAULT_LAYERS: tuple[str, ...] = DEFAULT_STYLE_LAYERS + ("conv3_2", "conv4_2", "conv5_2")

    def __init__(self, device: torch.device, avg_pool: bool = True,
                 layers: Sequence[str] | None = None):
        self.device = device
        self.avg_pool = avg_pool
        needed = list(layers) if layers else list(self.DEFAULT_LAYERS)
        self.vgg = VGGFeatures(needed, device=device, avg_pool=avg_pool)

    def _targets(self, content: torch.Tensor, style: torch.Tensor, cfg: StyleConfig):
        with torch.no_grad():
            c_feats = self.vgg(content)
            content_target = c_feats[cfg.content_layer].detach().clone()
            s_feats = self.vgg(style)
            style_targets = {
                name: gram_matrix(s_feats[name]).detach().clone()
                for name in cfg.style_layer_weights
            }
        return content_target, style_targets

    def run(
        self,
        content: torch.Tensor,
        style: torch.Tensor,
        cfg: StyleConfig,
        progress: Callable[[int, int], None] | None = None,
        log_every: int = 0,
    ) -> dict:
        """Optimise pixels. Returns {image(tensor), content_loss, style_loss, ...}."""
        torch.manual_seed(cfg.seed)
        content_target, style_targets = self._targets(content, style, cfg)

        if cfg.init == "noise":
            canvas = torch.rand_like(content)
        elif cfg.init == "content+noise":
            canvas = (content + 0.1 * torch.randn_like(content)).clamp(0, 1)
        else:
            canvas = content.clone()
        canvas = canvas.contiguous().requires_grad_(True)

        if cfg.optimizer == "lbfgs":
            opt = torch.optim.LBFGS([canvas], max_iter=1,
                                    lr=1.0 if cfg.lr is None else cfg.lr,
                                    line_search_fn="strong_wolfe")
        elif cfg.optimizer == "adam":
            opt = torch.optim.Adam([canvas], lr=0.02 if cfg.lr is None else cfg.lr)
        else:
            raise ValueError(f"optimizer must be 'lbfgs' or 'adam', got {cfg.optimizer!r}")

        history: list[dict] = []
        state = {"content": 0.0, "style": 0.0, "total": 0.0}

        def closure():
            opt.zero_grad(set_to_none=True)
            feats = self.vgg(canvas)
            c_loss = F.mse_loss(feats[cfg.content_layer], content_target)
            s_loss = canvas.new_zeros(())
            for name, weight in cfg.style_layer_weights.items():
                if weight == 0:
                    continue
                s_loss = s_loss + weight * F.mse_loss(
                    gram_matrix(feats[name]), style_targets[name]
                )
            total = cfg.content_weight * c_loss + cfg.style_weight * s_loss
            if cfg.tv_weight:
                total = total + cfg.tv_weight * total_variation(canvas)
            total.backward()
            state["content"] = float(c_loss.detach())
            state["style"] = float(s_loss.detach())
            state["total"] = float(total.detach())
            return total

        t0 = time.time()
        for step in range(1, cfg.steps + 1):
            opt.step(closure)
            with torch.no_grad():
                canvas.clamp_(0, 1)
            if progress is not None and (step % 5 == 0 or step == cfg.steps):
                progress(step, cfg.steps)
            if log_every and (step % log_every == 0 or step == cfg.steps):
                history.append({"step": step, **state})
        seconds = time.time() - t0

        return {
            "image": canvas.detach(),
            "content_loss": state["content"],
            "style_loss": state["style"],
            "total_loss": state["total"],
            "seconds": seconds,
            "steps": cfg.steps,
            "size": cfg.size,
            "optimizer": cfg.optimizer,
            "history": history,
        }

    def paint(
        self,
        content_image: Image.Image,
        style_image: Image.Image,
        cfg: StyleConfig,
        progress: Callable[[int, int], None] | None = None,
        log_every: int = 0,
    ) -> dict:
        """PIL in, PIL out."""
        content = load_tensor(content_image, cfg.size, self.device)
        style = load_tensor(style_image, cfg.size, self.device)
        out = self.run(content, style, cfg, progress=progress, log_every=log_every)
        out["image_tensor"] = out["image"]
        out["image"] = to_pil(out["image"])
        out["content_tensor"] = content
        return out
