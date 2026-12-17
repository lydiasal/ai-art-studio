"""MPS capability smoke test: the operations Parts 1-3 depend on.

Run: ./.venv/bin/python tests/smoke_mps.py
Prints a PASS/FAIL line per capability. No training, no downloads beyond weights.
"""
from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # for `src.curator`

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str):
    def deco(fn):
        t0 = time.time()
        try:
            note = fn() or ""
            RESULTS.append((name, True, f"{note} [{time.time() - t0:.1f}s]"))
        except Exception as exc:  # noqa: BLE001
            RESULTS.append((name, False, f"{type(exc).__name__}: {exc}"))
            traceback.print_exc()
        return fn

    return deco


DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


@check("mps available")
def _():
    return f"device={DEV}, built={torch.backends.mps.is_built()}"


@check("resnet18 fwd+bwd on mps")
def _():
    from torchvision.models import ResNet18_Weights, resnet18

    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).to(DEV)
    x = torch.randn(8, 3, 224, 224, device=DEV)
    y = m(x)
    y.sum().backward()
    return f"out={tuple(y.shape)}"


@check("vgg19 features fwd + hooks on mps")
def _():
    from torchvision.models import VGG19_Weights, vgg19

    feats = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features.to(DEV).eval()
    for p in feats.parameters():
        p.requires_grad_(False)
    grabbed: dict[int, torch.Tensor] = {}

    handles = []
    for idx in (1, 6, 11, 20, 29):
        handles.append(
            feats[idx].register_forward_hook(
                lambda _m, _i, out, idx=idx: grabbed.__setitem__(idx, out)
            )
        )
    x = torch.randn(1, 3, 256, 256, device=DEV)
    feats(x)
    for h in handles:
        h.remove()
    return "hooked " + ",".join(f"{k}:{tuple(v.shape)[1]}c" for k, v in sorted(grabbed.items()))


@check("gram matrix + grad wrt input pixels on mps")
def _():
    from torchvision.models import VGG19_Weights, vgg19

    feats = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features.to(DEV).eval()
    for p in feats.parameters():
        p.requires_grad_(False)
    img = torch.rand(1, 3, 192, 192, device=DEV, requires_grad=True)
    out = feats[:12](img)
    b, c, h, w = out.shape
    f = out.view(c, h * w)
    gram = f @ f.t() / (c * h * w)
    loss = gram.pow(2).sum()
    loss.backward()
    gnorm = img.grad.norm().item()
    assert gnorm > 0, "zero gradient to pixels"
    return f"grad_norm={gnorm:.4g}"


@check("LBFGS optimizes pixels on mps")
def _():
    target = torch.rand(1, 3, 64, 64, device=DEV)
    img = torch.rand(1, 3, 64, 64, device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS([img], max_iter=20, line_search_fn="strong_wolfe")
    start = torch.nn.functional.mse_loss(img, target).item()

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(img, target)
        loss.backward()
        return loss

    opt.step(closure)
    end = torch.nn.functional.mse_loss(img, target).item()
    assert end < start, f"LBFGS did not reduce loss ({start:.4g} -> {end:.4g})"
    return f"mse {start:.3g} -> {end:.3g}"


@check("Adam optimizes pixels on mps")
def _():
    target = torch.rand(1, 3, 64, 64, device=DEV)
    img = torch.rand(1, 3, 64, 64, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([img], lr=0.05)
    start = torch.nn.functional.mse_loss(img, target).item()
    for _ in range(50):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(img, target)
        loss.backward()
        opt.step()
    end = torch.nn.functional.mse_loss(img, target).item()
    assert end < start
    return f"mse {start:.3g} -> {end:.3g}"


@check("float64 fallback behaviour")
def _():
    try:
        torch.randn(4, dtype=torch.float64, device=DEV).sum().item()
        return "float64 accepted on mps"
    except Exception as exc:  # noqa: BLE001
        return f"float64 NOT supported on mps ({type(exc).__name__}) - keep everything float32"


@check("open_clip with the curator's CLIP model encodes image+text on mps")
def _():
    import open_clip
    from PIL import Image

    from src.curator import CLIP_MODEL, CLIP_PRETRAINED

    model, _, preprocess = open_clip.create_model_and_transforms(CLIP_MODEL, pretrained=CLIP_PRETRAINED)
    model = model.to(DEV).eval()
    tok = open_clip.get_tokenizer(CLIP_MODEL)
    img = preprocess(Image.open("materials/styles/vangogh-bedroom.jpg").convert("RGB")).unsqueeze(0).to(DEV)
    txt = tok(["a painting with warm yellow flat colour", "a dark gloomy seascape"]).to(DEV)
    with torch.no_grad():
        ie = model.encode_image(img)
        te = model.encode_text(txt)
        ie = ie / ie.norm(dim=-1, keepdim=True)
        te = te / te.norm(dim=-1, keepdim=True)
        sim = (ie @ te.t()).squeeze(0)
    assert sim[0] > sim[1], f"sanity check failed: {sim.tolist()}"
    return f"sims={[round(v, 4) for v in sim.tolist()]}"


@check("vgg19 NST step timing at 384px")
def _():
    from torchvision.models import VGG19_Weights, vgg19

    feats = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:30].to(DEV).eval()
    for p in feats.parameters():
        p.requires_grad_(False)
    img = torch.rand(1, 3, 384, 384, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([img], lr=0.02)
    # warm up
    for _ in range(3):
        opt.zero_grad()
        feats(img).pow(2).mean().backward()
        opt.step()
    torch.mps.synchronize() if DEV.type == "mps" else None
    t0 = time.time()
    n = 20
    for _ in range(n):
        opt.zero_grad()
        feats(img).pow(2).mean().backward()
        opt.step()
    torch.mps.synchronize() if DEV.type == "mps" else None
    per = (time.time() - t0) / n
    return f"{per * 1000:.0f} ms/step -> 300 steps ~= {per * 300:.1f}s"


if __name__ == "__main__":
    print()
    width = max(len(n) for n, _, _ in RESULTS)
    for name, ok, note in RESULTS:
        print(f"{'PASS' if ok else 'FAIL'}  {name.ljust(width)}  {note}")
    failed = [n for n, ok, _ in RESULTS if not ok]
    print()
    print(f"{len(RESULTS) - len(failed)}/{len(RESULTS)} passed" + (f" — FAILED: {failed}" if failed else ""))
    raise SystemExit(1 if failed else 0)
