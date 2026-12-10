"""Part 2 evaluation metrics that sit OUTSIDE the search objective.

The enhancement's search objective is built from VGG-19 conv4_2 (content), Gram
matrices at conv1_1/2_1/3_1/4_1/5_1 (style), and a style-classifier probability.
Reporting those same quantities back as "quality" would only prove that the
search optimised its own objective, which the assignment explicitly warns
against ("Higher classifier confidence alone does not demonstrate better style
transfer"). So every metric here is deliberately disjoint from the objective:

  content preservation
    * clip_content_sim  — CLIP image-image cosine(output, content photo).
                          A completely different network from VGG-19.
    * ssim_content      — hand-rolled SSIM on luminance against the content photo.
    * edge_iou          — agreement of Canny edge maps with the content photo.
  style match
    * clip_style_sim    — CLIP image-image cosine(output, style painting).
    * gram_heldout      — Gram distance to the painting at VGG layers that the
                          objective never touches (conv2_2, conv3_3, conv4_3,
                          conv5_2). Same backbone family, so it is reported as
                          supporting evidence, not as the headline.
    * colour_emd        — 1-D earth-mover distance between the output's and the
                          painting's per-channel colour histograms.
  artefacts
    * tv_ratio          — total-variation of the output over that of the content;
                          values far above 1 indicate high-frequency noise.

Everything uses only torch, torchvision, numpy, cv2 and open_clip.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.nst import VGG19_LAYERS, gram_matrix

# VGG layers deliberately NOT used by the optimisation objective.
HELDOUT_STYLE_LAYERS: tuple[str, ...] = ("conv2_2", "conv3_3", "conv4_3", "conv5_2")


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------

def _to_tensor(img: Image.Image, size: int | None = None) -> torch.Tensor:
    from torchvision.transforms import functional as TF

    im = img.convert("RGB")
    if size:
        im = TF.resize(im, [size, size], antialias=True)
    return TF.to_tensor(im).unsqueeze(0).float()


def _match(a: Image.Image, b: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
    """Put both images on the same grid (a's size) so pixel metrics are defined."""
    ta = _to_tensor(a)
    tb = _to_tensor(b.resize(a.size, Image.Resampling.LANCZOS))
    return ta, tb


def _luma(x: torch.Tensor) -> torch.Tensor:
    return (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)


def _gauss_window(size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] @ g[None, :]).view(1, 1, size, size)


# ----------------------------------------------------------------------
# content preservation
# ----------------------------------------------------------------------

def ssim(a: Image.Image, b: Image.Image) -> float:
    """Structural similarity on luminance. Hand-rolled (scikit-image is not allowed).

    Follows Wang et al. (2004): an 11x11 Gaussian window with sigma 1.5, C1 = 0.01^2
    and C2 = 0.03^2 for data in [0, 1], computed on the luminance channel.

    The convolutions are **unpadded**. Zero-padding them would leave the window
    weights summing to less than one near the border, which biases the local means
    and variances there and so biases the mean SSIM; reference implementations use a
    valid convolution for exactly this reason.
    """
    ta, tb = _match(a, b)
    x, y = _luma(ta), _luma(tb)
    win = _gauss_window().to(x.dtype)
    mu_x = F.conv2d(x, win)
    mu_y = F.conv2d(y, win)
    xx = F.conv2d(x * x, win) - mu_x**2
    yy = F.conv2d(y * y, win) - mu_y**2
    xy = F.conv2d(x * y, win) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mu_x * mu_y + c1) * (2 * xy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (xx + yy + c2))
    return float(s.mean())


def edge_agreement(a: Image.Image, b: Image.Image) -> float:
    """Intersection-over-union of Canny edge maps: does the structure survive?"""
    import cv2

    ia = cv2.cvtColor(np.array(a.convert("RGB")), cv2.COLOR_RGB2GRAY)
    ib = cv2.cvtColor(np.array(b.convert("RGB").resize(a.size, Image.Resampling.LANCZOS)),
                      cv2.COLOR_RGB2GRAY)
    ea = cv2.Canny(ia, 80, 180) > 0
    eb = cv2.Canny(ib, 80, 180) > 0
    union = (ea | eb).sum()
    if union == 0:
        # Neither image has detectable edges, so they agree completely.
        return 1.0
    return float((ea & eb).sum() / union)


# ----------------------------------------------------------------------
# style match
# ----------------------------------------------------------------------

def colour_emd(a: Image.Image, b: Image.Image, bins: int = 32) -> float:
    """Mean 1-D earth-mover distance between per-channel colour histograms (0 = identical)."""
    arr_a = np.asarray(a.convert("RGB"), dtype=np.float32).reshape(-1, 3) / 255.0
    arr_b = np.asarray(b.convert("RGB"), dtype=np.float32).reshape(-1, 3) / 255.0
    total = 0.0
    for c in range(3):
        ha, _ = np.histogram(arr_a[:, c], bins=bins, range=(0, 1), density=False)
        hb, _ = np.histogram(arr_b[:, c], bins=bins, range=(0, 1), density=False)
        ha = ha / max(1, ha.sum())
        hb = hb / max(1, hb.sum())
        total += float(np.abs(np.cumsum(ha) - np.cumsum(hb)).sum() / bins)
    return total / 3.0


class HeldoutGram:
    """Gram distance at VGG layers the optimisation objective never used."""

    def __init__(self, device: torch.device, size: int = 256):
        from src.nst import VGGFeatures

        self.device = device
        self.size = size
        self.vgg = VGGFeatures(HELDOUT_STYLE_LAYERS, device=device, avg_pool=True)

    @torch.no_grad()
    def distance(self, output: Image.Image, style: Image.Image) -> float:
        from src.nst import load_tensor

        o = load_tensor(output, self.size, self.device)
        s = load_tensor(style, self.size, self.device)
        fo, fs = self.vgg(o), self.vgg(s)
        total = 0.0
        for name in HELDOUT_STYLE_LAYERS:
            total += float(F.mse_loss(gram_matrix(fo[name]), gram_matrix(fs[name])))
        return total / len(HELDOUT_STYLE_LAYERS)


class ClipSimilarity:
    """CLIP image-image cosine similarity — a network unrelated to the objective."""

    def __init__(self, device: torch.device):
        from src.curator import Clip

        self.clip = Clip(device)

    @torch.no_grad()
    def similarity(self, a: Image.Image, b: Image.Image) -> float:
        import torch as _t

        batch = _t.stack([self.clip.preprocess(a.convert("RGB")),
                          self.clip.preprocess(b.convert("RGB"))]).to(self.clip.device)
        emb = self.clip.model.encode_image(batch).float()
        emb = F.normalize(emb, dim=-1)
        return float(emb[0] @ emb[1])


# ----------------------------------------------------------------------
# artefacts
# ----------------------------------------------------------------------

def tv_ratio(output: Image.Image, content: Image.Image) -> float:
    """Total variation of the output divided by that of the content photo."""
    to, tc = _match(output, content)

    def tv(x: torch.Tensor) -> float:
        return float((x[..., 1:, :] - x[..., :-1, :]).abs().mean()
                     + (x[..., :, 1:] - x[..., :, :-1]).abs().mean())

    base = tv(tc)
    return float(tv(to) / base) if base > 0 else float("nan")


# ----------------------------------------------------------------------
# one call for the whole suite
# ----------------------------------------------------------------------

class StyleMetrics:
    def __init__(self, device: torch.device, size: int = 256):
        self.device = device
        self.clip = ClipSimilarity(device)
        self.gram = HeldoutGram(device, size=size)

    def reference(self, content: Image.Image, output: Image.Image) -> Image.Image:
        """The content photograph put through exactly the generator's geometry.

        The generator resizes the short side and crops the long one, so simply
        resizing the full photograph to the output's shape would compare a cropped
        image against a squashed one and report a large difference that has nothing
        to do with style transfer.
        """
        from src.nst import load_tensor, to_pil

        if content.size == output.size:
            return content.convert("RGB")
        return to_pil(load_tensor(content, min(output.size), self.device))

    def evaluate(self, output: Image.Image, content: Image.Image,
                 style: Image.Image) -> dict[str, float]:
        """All pixel comparisons happen at the generated image's resolution."""
        content = self.reference(content, output)
        # If the reference geometry does not reproduce the output's exactly, every
        # pixel metric below would compare different framings. Resizing to paper over
        # that would hide the problem, so it fails loudly instead.
        if content.size != output.size:
            raise ValueError(
                f"the content reference is {content.size} but the output is "
                f"{output.size}; the output was not produced by src.nst.load_tensor "
                f"with size={min(output.size)}, so the two cannot be compared pixelwise"
            )
        return {
            "clip_content_sim": self.clip.similarity(output, content),
            "ssim_content": ssim(content, output),
            "edge_iou_content": edge_agreement(content, output),
            "clip_style_sim": self.clip.similarity(output, style),
            "gram_heldout_dist": self.gram.distance(output, style),
            "colour_emd_style": colour_emd(output, style),
            "tv_ratio": tv_ratio(output, content),
        }


#: +1 = higher is better, -1 = lower is better, 0 = report only, no win/loss meaning.
#: Used so a paired win count cannot silently score a lower-is-better metric backwards.
METRIC_BETTER: dict[str, int] = {
    "clip_content_sim": +1,
    "ssim_content": +1,
    "edge_iou_content": +1,
    "clip_style_sim": +1,
    "gram_heldout_dist": -1,
    "colour_emd_style": -1,
    "tv_ratio": 0,
    "seconds": 0,
    "content_loss": 0,
    "style_loss": 0,
    "search_objective_target_prob": 0,
}

METRIC_DIRECTION = {
    "clip_content_sim": "higher is better (content preserved)",
    "ssim_content": "higher is better (structure preserved)",
    "edge_iou_content": "higher is better (edges preserved)",
    "clip_style_sim": "higher is better (looks like the painting)",
    "gram_heldout_dist": "lower is better (texture statistics match the painting)",
    "colour_emd_style": "lower is better (palette matches the painting)",
    "tv_ratio": "closer to the baseline's value is better; much larger means noisier",
}

assert all(name in VGG19_LAYERS for name in HELDOUT_STYLE_LAYERS)
