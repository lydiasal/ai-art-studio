"""Test suite for the AI Art Studio project.

Deliberately dependency-free: it runs without pytest. Run it with

    ./.venv/bin/python tests/run_tests.py            # everything
    ./.venv/bin/python tests/run_tests.py nst data   # only matching groups

Groups
  math      Gram matrices, ranking metrics, image metrics — pure correctness
  nst       the style-transfer implementation (hooks, convergence, determinism)
  data      splits, duplicate grouping, class distribution
  model     freezing / unfreezing behaviour of the analyzer
  engine    the ArtEngine API contract the fixed UI depends on
  app       the Streamlit app, driven headlessly end to end
Tests whose checkpoints or data do not exist yet (a Git LFS pointer file counts as
missing) report SKIP rather than failing.
"""
from __future__ import annotations

import math
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

CKPT = ROOT / "student" / "checkpoints"
TESTS: list[tuple[str, str, callable]] = []


def test(group: str):
    def deco(fn):
        TESTS.append((group, fn.__name__, fn))
        return fn
    return deco


class Skip(Exception):
    pass


def _have(name: str) -> bool:
    """True if student/checkpoints/<name> exists and is not a Git LFS pointer stub."""
    p = CKPT / name
    if not p.is_file():
        return False
    with open(p, "rb") as f:
        return not f.read(40).startswith(b"version https://git-lfs")


def approx(a: float, b: float, tol: float = 1e-5) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def _demo_image(seed: int = 0, size: int = 128) -> Image.Image:
    """A synthetic photo-like image: smooth colour blobs plus hard edges."""
    from PIL import ImageDraw, ImageFilter

    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, size=(size // 8, size // 8, 3), dtype=np.uint8)
    img = Image.fromarray(base).resize((size, size), Image.Resampling.BICUBIC)
    img = img.filter(ImageFilter.GaussianBlur(2))
    draw = ImageDraw.Draw(img)
    for _ in range(6):
        x0, y0 = rng.integers(0, size - 10, 2)
        x1, y1 = x0 + rng.integers(8, size // 2), y0 + rng.integers(8, size // 2)
        colour = tuple(int(v) for v in rng.integers(0, 255, 3))
        draw.rectangle([int(x0), int(y0), int(min(x1, size - 1)), int(min(y1, size - 1))],
                       outline=colour, width=2)
    return img


def _real_photo() -> Image.Image:
    """A genuine photograph, for metrics that need real image statistics."""
    for folder in (ROOT / "data" / "dev_content", ROOT / "eval" / "content20"):
        files = sorted(p for p in folder.glob("*")
                       if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if files:
            with Image.open(files[0]) as im:
                return im.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
    raise Skip("no photographs available")


# ======================================================================
# math
# ======================================================================

@test("math")
def gram_matrix_is_symmetric_and_scale_normalised():
    from src.nst import gram_matrix

    feat = torch.randn(1, 8, 5, 7)
    g = gram_matrix(feat)
    assert g.shape == (8, 8), g.shape
    assert torch.allclose(g, g.t(), atol=1e-6), "Gram matrix must be symmetric"
    # Normalising by C*H*W keeps the magnitude comparable across layer sizes.
    big = torch.cat([feat, feat], dim=2).repeat(1, 1, 1, 2)  # 4x the spatial elements
    g_big = gram_matrix(big)
    ratio = float(g_big.abs().mean() / g.abs().mean())
    assert 0.5 < ratio < 2.0, f"Gram scale drifted with resolution: ratio={ratio:.3f}"


@test("math")
def gram_matrix_detects_channel_correlation():
    from src.nst import gram_matrix

    # For constant unit features every inner product is H*W, and the
    # normalisation divides by C*H*W, so every entry is 1/C.
    a = torch.ones(1, 2, 4, 4)
    g = gram_matrix(a)
    assert torch.allclose(g, torch.full((2, 2), 0.5), atol=1e-6), g

    # Anti-correlated channels give a zero off-diagonal.
    b = torch.zeros(1, 2, 2, 2)
    b[0, 0, 0, :] = 1.0
    b[0, 1, 1, :] = 1.0
    g2 = gram_matrix(b)
    assert approx(float(g2[0, 1]), 0.0), g2
    assert float(g2[0, 0]) > 0 and float(g2[1, 1]) > 0, g2


@test("math")
def ranking_metrics_match_hand_computed_values():
    from src.curator import rank_metrics

    order = ["a", "b", "c", "d", "e"]
    rel = {"c": 2, "e": 1}
    m = rank_metrics(order, rel, k=5)
    assert m["p_at_1"] == 0.0
    assert approx(m["p_at_5"], 2 / 5)
    assert approx(m["mrr"], 1 / 3)
    # DCG = 2/log2(3+1) + 1/log2(5+1) ; ideal = 2/log2(2) + 1/log2(3)
    dcg = 2 / math.log2(4) + 1 / math.log2(6)
    idcg = 2 / math.log2(2) + 1 / math.log2(3)
    assert approx(m["ndcg_at_5"], dcg / idcg, tol=1e-6), (m["ndcg_at_5"], dcg / idcg)
    # AP = (1/3 + 2/5) / 2
    assert approx(m["ap"], (1 / 3 + 2 / 5) / 2)


@test("math")
def ranking_metrics_are_perfect_for_the_ideal_order():
    from src.curator import rank_metrics

    m = rank_metrics(["a", "b", "c"], {"a": 2, "b": 1}, k=3)
    assert m["p_at_1"] == 1.0
    assert approx(m["ndcg_at_5"], 1.0)
    assert approx(m["mrr"], 1.0)
    assert approx(m["ap"], 1.0)


@test("math")
def image_metrics_are_exact_on_identical_images():
    from src.metrics_style import colour_emd, edge_agreement, ssim, tv_ratio

    img = _real_photo()
    assert approx(ssim(img, img), 1.0, tol=1e-3), ssim(img, img)
    assert approx(colour_emd(img, img), 0.0, tol=1e-9)
    assert approx(tv_ratio(img, img), 1.0, tol=1e-6)
    assert approx(edge_agreement(img, img), 1.0, tol=1e-9)
    # A real photograph must actually produce edges, otherwise the metric is vacuous.
    import cv2

    edges = cv2.Canny(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY), 80, 180)
    assert (edges > 0).sum() > 50, "test photograph has no detectable edges"


@test("math")
def image_metrics_degrade_for_a_blurred_copy():
    from PIL import ImageFilter

    from src.metrics_style import edge_agreement, ssim, tv_ratio

    img = _real_photo()
    blurred = img.filter(ImageFilter.GaussianBlur(4))
    assert ssim(img, blurred) < 0.95, f"SSIM should drop for a blurred image, got {ssim(img, blurred):.4f}"
    assert tv_ratio(blurred, img) < 1.0, "blurring must reduce total variation"
    assert edge_agreement(img, blurred) < 0.9, "blurring must destroy some edges"


@test("math")
def ssim_behaves_like_ssim():
    """Properties any correct SSIM must have, since scikit-image is not available
    to compare against: bounded, symmetric, 1 only for identical images, and
    monotonically decreasing as noise is added."""
    from src.metrics_style import ssim

    base = _real_photo()
    arr = np.asarray(base, dtype=np.float32)
    rng = np.random.default_rng(3)
    scores = []
    for sigma in (0, 4, 12, 30, 60):
        noisy = np.clip(arr + rng.normal(0, sigma, arr.shape), 0, 255).astype(np.uint8)
        scores.append(ssim(base, Image.fromarray(noisy)))
    assert approx(scores[0], 1.0, tol=1e-3), scores[0]
    assert all(-1.0 <= s <= 1.0 + 1e-6 for s in scores), scores
    assert all(a > b for a, b in zip(scores, scores[1:])), \
        f"SSIM must fall monotonically as noise grows, got {[round(s, 4) for s in scores]}"
    # Symmetry.
    other = Image.fromarray(np.clip(arr + rng.normal(0, 20, arr.shape), 0, 255).astype(np.uint8))
    assert approx(ssim(base, other), ssim(other, base), tol=1e-4)


@test("math")
def colour_emd_is_a_wasserstein_distance():
    """Check the hand-rolled 1-D earth-mover distance against closed-form cases."""
    from src.metrics_style import colour_emd

    size = (64, 64)
    black = Image.new("RGB", size, (0, 0, 0))
    white = Image.new("RGB", size, (255, 255, 255))
    mid = Image.new("RGB", size, (128, 128, 128))
    assert approx(colour_emd(black, black), 0.0, tol=1e-9)
    far = colour_emd(black, white)
    near = colour_emd(black, mid)
    # Two constant images sit at single histogram bins, so the distance is the gap
    # between those bins in normalised units; black-to-white must be about twice
    # black-to-mid, and both must be symmetric.
    assert far > near > 0, (far, near)
    assert approx(far, 2 * near, tol=0.05), (far, near)
    assert approx(colour_emd(black, white), colour_emd(white, black), tol=1e-9)
    # The maximum possible value is 1 (all mass moved across the whole range).
    assert far <= 1.0 + 1e-6, far


@test("math")
def heldout_gram_layers_are_disjoint_from_the_objective():
    from src.enhance import LAYER_PROFILES
    from src.metrics_style import HELDOUT_STYLE_LAYERS
    from src.nst import DEFAULT_CONTENT_LAYER, DEFAULT_STYLE_LAYERS

    objective = set(DEFAULT_STYLE_LAYERS) | {DEFAULT_CONTENT_LAYER}
    for weights in LAYER_PROFILES.values():
        objective |= set(weights)
    overlap = objective & set(HELDOUT_STYLE_LAYERS)
    assert not overlap, f"the 'held-out' Gram layers are in the objective: {overlap}"


@test("math")
def content_metrics_score_one_for_an_untouched_photo():
    """Regression test: the content reference must use the generator's geometry.

    The generator resizes the short side and crops the long one. Comparing the
    output against the *full* photograph resized to the output's shape compares a
    cropped image with a squashed one, which scored SSIM 0.44 for an untouched
    image before this was fixed.
    """
    from src.device import pick_device
    from src.metrics_style import StyleMetrics
    from src.nst import load_tensor, to_pil

    device = pick_device()
    metrics = StyleMetrics(device, size=192)
    content = _real_photo().resize((480, 1040))  # a tall photo, like a phone picture
    style = Image.open(ROOT / "materials" / "styles" / "vangogh-poets-garden.jpg")
    untouched = to_pil(load_tensor(content, 192, device))
    r = metrics.evaluate(untouched, content, style)
    assert r["ssim_content"] > 0.99, r["ssim_content"]
    assert r["edge_iou_content"] > 0.99, r["edge_iou_content"]
    assert r["clip_content_sim"] > 0.99, r["clip_content_sim"]
    assert abs(r["tv_ratio"] - 1.0) < 0.01, r["tv_ratio"]


@test("math")
def engine_open_set_score_matches_the_calibration_script():
    """Whichever score the calibration selects, the engine must compute the same number."""
    sys.path.insert(0, str(ROOT / "student"))
    from engine import ArtEngine

    from src.calibrate_ood import compute_scores

    torch.manual_seed(5)
    breed = torch.randn(7, 37)
    species = torch.randn(7, 2)
    reference = compute_scores(breed, species)
    for name, column in reference.items():
        for i in range(breed.shape[0]):
            mine = ArtEngine._ood_score(breed[i], species[i], {"score_name": name})
            assert approx(mine, float(column[i]), tol=1e-5), (name, i, mine, column[i])
    # The legacy "msp" alias must still resolve.
    assert approx(ArtEngine._ood_score(breed[0], species[0], {"score": "msp"}),
                  float(reference["msp_breed"][0]), tol=1e-6)
    # An unknown score must fail loudly rather than silently accept everything.
    try:
        ArtEngine._ood_score(breed[0], species[0], {"score_name": "nonsense"})
    except ValueError:
        return
    raise AssertionError("an unknown open-set score must raise ValueError")


@test("math")
def ood_auroc_matches_known_cases():
    from src.calibrate_ood import auroc, threshold_at_tpr

    assert approx(auroc(np.array([1.0, 2.0, 3.0]), np.array([-1.0, 0.0])), 1.0)
    assert approx(auroc(np.array([0.0]), np.array([1.0])), 0.0)
    assert approx(auroc(np.array([1.0, 1.0]), np.array([1.0, 1.0])), 0.5)
    pos = np.arange(100, dtype=float)
    thr = threshold_at_tpr(pos, 0.95)
    assert approx(float((pos >= thr).mean()), 0.95, tol=0.02)


# ======================================================================
# nst
# ======================================================================

@test("nst")
def hooks_fire_for_exactly_the_requested_layers():
    from src.nst import VGGFeatures

    wanted = ["conv1_1", "conv3_1", "conv4_2"]
    vgg = VGGFeatures(wanted, device=torch.device("cpu"), avg_pool=True)
    out = vgg(torch.rand(1, 3, 64, 64))
    assert set(out) == set(wanted), set(out)
    assert out["conv1_1"].shape[1] == 64
    assert out["conv3_1"].shape[1] == 256
    vgg.close()


@test("nst")
def backbone_is_frozen_but_pixels_receive_gradient():
    from src.nst import VGGFeatures

    vgg = VGGFeatures(["conv2_1"], device=torch.device("cpu"))
    assert all(not p.requires_grad for p in vgg.features.parameters()), \
        "VGG weights must stay frozen"
    assert not vgg.features.training, "VGG must be in eval mode"
    img = torch.rand(1, 3, 64, 64, requires_grad=True)
    vgg(img)["conv2_1"].pow(2).mean().backward()
    assert img.grad is not None and float(img.grad.abs().sum()) > 0
    vgg.close()


@test("nst")
def avg_pool_variant_replaces_every_max_pool():
    from src.nst import VGGFeatures

    vgg = VGGFeatures(["conv5_1"], device=torch.device("cpu"), avg_pool=True)
    assert not any(isinstance(m, torch.nn.MaxPool2d) for m in vgg.features), \
        "avg_pool=True must leave no MaxPool2d behind"
    vgg.close()


@test("nst")
def unknown_layer_names_are_rejected():
    from src.nst import VGGFeatures

    try:
        VGGFeatures(["conv9_9"], device=torch.device("cpu"))
    except ValueError:
        return
    raise AssertionError("an unknown layer name should raise ValueError")


@test("nst")
def optimisation_reduces_both_losses_and_stays_in_range():
    from src.device import pick_device
    from src.nst import StyleConfig, StyleTransfer

    device = pick_device()
    transfer = StyleTransfer(device)
    content = _demo_image(3, 96)
    style = Image.open(ROOT / "materials" / "styles" / "vangogh-bedroom.jpg")
    cfg = StyleConfig(steps=30, size=96, style_weight=1e6, optimizer="adam", lr=0.03)
    out = transfer.paint(content, style, cfg, log_every=10)
    history = out["history"]
    assert len(history) >= 2
    assert history[-1]["total"] < history[0]["total"], history
    arr = np.asarray(out["image"])
    assert arr.min() >= 0 and arr.max() <= 255
    assert out["image"].size == (96, 96)


@test("nst")
def zero_style_weight_keeps_the_content_image():
    from src.device import pick_device
    from src.nst import StyleConfig, StyleTransfer

    transfer = StyleTransfer(pick_device())
    content = _demo_image(4, 96)
    style = Image.open(ROOT / "materials" / "styles" / "seurat-grande-jatte.jpg")
    cfg = StyleConfig(steps=20, size=96, content_weight=1.0, style_weight=0.0,
                      optimizer="adam", lr=0.02, init="content")
    out = transfer.paint(content, style, cfg)
    diff = np.abs(np.asarray(out["image"], dtype=np.float32)
                  - np.asarray(content.resize((96, 96)), dtype=np.float32)).mean()
    assert diff < 25, f"with no style loss the image should barely move, moved {diff:.1f}"


@test("nst")
def same_seed_gives_a_repeatable_result():
    from src.device import pick_device
    from src.nst import StyleConfig, StyleTransfer

    transfer = StyleTransfer(pick_device())
    content = _demo_image(5, 96)
    style = Image.open(ROOT / "materials" / "styles" / "cezanne-basket-of-apples.jpg")
    cfg = StyleConfig(steps=15, size=96, optimizer="adam", lr=0.02, seed=99)
    a = np.asarray(transfer.paint(content, style, cfg)["image"], dtype=np.float32)
    b = np.asarray(transfer.paint(content, style, cfg)["image"], dtype=np.float32)
    mad = float(np.abs(a - b).mean())
    # MPS kernels are not bit-exact, so allow a small tolerance but no drift.
    assert mad < 1.5, f"same seed drifted by {mad:.3f} grey levels"


@test("nst")
def loading_preserves_aspect_ratio_within_the_cap():
    from src.nst import load_tensor

    device = torch.device("cpu")
    tall = Image.new("RGB", (945, 2048))
    wide = Image.new("RGB", (2048, 945))
    square = Image.new("RGB", (800, 800))
    for img, expect_portrait in ((tall, True), (wide, False)):
        t = load_tensor(img, 384, device, max_aspect=1.6)
        h, w = t.shape[2], t.shape[3]
        assert min(h, w) == 384, (h, w)
        assert max(h, w) == int(round(384 * 1.6)), (h, w)
        assert (h > w) is expect_portrait, (h, w, expect_portrait)
    t = load_tensor(square, 384, device)
    assert t.shape[2] == t.shape[3] == 384, t.shape
    # A mildly non-square image must not be cropped at all.
    mild = Image.new("RGB", (500, 400))
    t = load_tensor(mild, 200, device, max_aspect=1.6)
    assert (t.shape[2], t.shape[3]) == (200, 250), t.shape


@test("nst")
def style_image_shape_does_not_have_to_match_the_content():
    from src.device import pick_device
    from src.nst import StyleConfig, StyleTransfer

    transfer = StyleTransfer(pick_device())
    content = Image.new("RGB", (400, 900), (120, 90, 60))
    style = Image.open(ROOT / "materials" / "styles" / "gauguin-mahana-no-atua.jpg")
    cfg = StyleConfig(steps=8, size=96, optimizer="adam")
    out = transfer.paint(content, style, cfg)
    # The output keeps the content's orientation, not the style's.
    assert out["image"].height > out["image"].width, out["image"].size


@test("nst")
def style_config_round_trips_through_its_dict():
    from src.nst import StyleConfig

    cfg = StyleConfig(steps=7, style_weight=1234.0, content_layer="conv3_2")
    again = StyleConfig(**cfg.as_dict())
    assert again.as_dict() == cfg.as_dict()
    assert cfg.replace(steps=9).steps == 9 and cfg.steps == 7


# ======================================================================
# data
# ======================================================================

@test("data")
def splits_are_disjoint_and_cover_every_class():
    from src import data_pets

    if not (ROOT / "data" / "pets_splits.json").is_file():
        raise Skip("run `python -m src.data_pets` first")
    s = data_pets.build_splits()
    assert set(s.train).isdisjoint(s.val), "train and val overlap"
    assert len(s.train) + len(s.val) == 3680, (len(s.train), len(s.val))
    assert len(s.test) == 3669
    train_labels = set(data_pets.PetsSplit("train", data_pets.eval_transform(32), s).labels())
    val_labels = set(data_pets.PetsSplit("val", data_pets.eval_transform(32), s).labels())
    assert len(train_labels) == len(val_labels) == 37, (len(train_labels), len(val_labels))


@test("data")
def duplicate_groups_merges_identical_hashes():
    from src import data_pets

    hashes = ["0" * 64, "0" * 64, "1" * 64]
    groups = data_pets.duplicate_groups(hashes)
    assert groups[0] == groups[1], "identical hashes must be grouped"
    assert groups[2] != groups[0], "a different hash must be its own group"


@test("data")
def recorded_stats_match_the_actual_splits():
    from src import data_pets

    stats_file = ROOT / "reports" / "pets_dataset_stats.json"
    if not stats_file.is_file():
        raise Skip("run `python -m src.data_pets` first")
    if not (ROOT / "data" / "pets_splits.json").is_file():
        # build_splits() would recompute the split and write a new data/pets_splits.json
        raise Skip("no data/pets_splits.json; recomputing it here would write a new split file")
    import json

    stats = json.loads(stats_file.read_text())
    s = data_pets.build_splits()
    assert stats["splits"]["train"]["n_images"] == len(s.train)
    assert stats["splits"]["val"]["n_images"] == len(s.val)
    assert stats["splits"]["test"]["n_images"] == len(s.test)
    for which in ("train", "val", "test"):
        dist = stats["class_distribution"][which]
        assert sum(dist.values()) == stats["splits"][which]["n_images"]


@test("data")
def breed_to_species_table_is_complete():
    from src import data_pets

    if not (ROOT / "data" / "pets_splits.json").is_file():
        raise Skip("dataset not prepared")
    table = data_pets.breed_to_species()
    assert table.shape == (37,)
    assert set(table.tolist()) == {0, 1}
    assert int((table == 0).sum()) == 12, f"Oxford-IIIT Pet has 12 cat breeds, got {int((table == 0).sum())}"


@test("data")
def evaluation_photos_are_never_training_data():
    """The 20 personal photos must not appear in any training source."""
    import json

    from src.style_classifier import _photo_sources

    eval_paths = {p.resolve() for p in (ROOT / "eval" / "content20").glob("*") if p.is_file()}
    if not eval_paths:
        raise Skip("no evaluation photos present")
    if not (ROOT / "data" / "pets_splits.json").is_file():
        raise Skip("dataset not prepared")
    negatives = {p.resolve() for p in _photo_sources(n_pets=20, n_places=20)}
    assert negatives.isdisjoint(eval_paths), "an evaluation photo is used as a training negative"
    manifest = ROOT / "eval" / "content20_manifest.json"
    if manifest.is_file():
        rows = json.loads(manifest.read_text())
        assert len(rows) == 20, f"expected 20 frozen evaluation photos, found {len(rows)}"
        assert len({r["sha1"] for r in rows}) == 20, "duplicate photos in the evaluation set"


@test("data")
def development_content_is_disjoint_from_the_evaluation_photos():
    import json

    dev = ROOT / "data" / "dev_content"
    if not dev.is_dir():
        raise Skip("development content not built")
    import hashlib

    def digests(folder: Path) -> set[str]:
        return {hashlib.sha1(p.read_bytes()).hexdigest()
                for p in folder.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")}

    overlap = digests(dev) & digests(ROOT / "eval" / "content20")
    assert not overlap, f"development and evaluation content share {len(overlap)} files"
    prov = dev / "PROVENANCE.json"
    assert prov.is_file(), "the development set must record where its photos came from"
    assert json.loads(prov.read_text())["files"], "empty provenance record"


@test("data")
def feature_b_queries_are_well_formed():
    import json

    from src.curator import load_gallery

    data = json.loads((ROOT / "eval" / "feature_b_queries.json").read_text())
    queries = data["queries"]
    files = {item["file"] for item in load_gallery()}
    assert len(queries) >= 20, f"only {len(queries)} queries"
    ids = [q["id"] for q in queries]
    assert len(set(ids)) == len(ids), "duplicate query ids"
    for q in queries:
        assert q["split"] in ("dev", "test", "final"), q
        assert q["text"].strip(), q
        assert q["rel"], f"{q['id']} has no relevant painting"
        for file, grade in q["rel"].items():
            assert file in files, f"{q['id']} judges unknown painting {file}"
            assert grade in (1, 2), f"{q['id']} has grade {grade}; only 1 and 2 are stored"
    counts = {s: sum(1 for q in queries if q["split"] == s)
              for s in ("dev", "test", "final")}
    assert all(v >= 10 for v in counts.values()), counts
    texts = [q["text"].strip().lower() for q in queries]
    assert len(set(texts)) == len(texts), "duplicate query text across splits"


# ======================================================================
# model
# ======================================================================

@test("model")
def unfreeze_zero_trains_only_the_head():
    from src.models import Analyzer

    m = Analyzer(backbone="resnet18", unfreeze=0)
    assert all(not p.requires_grad for p in m.backbone.parameters())
    assert all(p.requires_grad for p in m.breed_head.parameters())
    groups = m.param_groups(1e-3)
    assert len(groups) == 1 and groups[0]["name"] == "head"


@test("model")
def unfreeze_one_trains_layer4_only():
    from src.models import Analyzer

    m = Analyzer(backbone="resnet18", unfreeze=1)
    assert all(p.requires_grad for p in m.backbone.layer4.parameters())
    assert all(not p.requires_grad for p in m.backbone.layer3.parameters())
    assert all(not p.requires_grad for p in m.backbone.conv1.parameters())
    assert len(m.param_groups(1e-3)) == 2


@test("model")
def frozen_batchnorm_stays_in_eval_mode_during_training():
    from src.models import Analyzer

    m = Analyzer(backbone="resnet18", unfreeze=1).train()
    assert not m.backbone.bn1.training, "stem BatchNorm must not update running stats"
    assert not m.backbone.layer1[0].bn1.training, "frozen stage BatchNorm must stay in eval"
    assert m.backbone.layer4[0].bn1.training, "the unfrozen stage should train normally"


@test("model")
def hierarchical_model_returns_both_levels():
    from src.models import Analyzer

    m = Analyzer(backbone="resnet18", hierarchical=True, unfreeze=1).eval()
    out = m(torch.rand(2, 3, 64, 64))
    assert out["breed"].shape == (2, 37)
    assert out["species"].shape == (2, 2)
    flat = Analyzer(backbone="resnet18", hierarchical=False).eval()
    assert "species" not in flat(torch.rand(1, 3, 64, 64))


@test("model")
def candidate_set_is_the_documented_nine_and_spans_the_whole_range():
    from src.enhance import LAYER_PROFILES, EnhancementPolicy
    from src.nst import StyleConfig

    policy = EnhancementPolicy()
    base = StyleConfig(style_weight=1e6)
    cands = policy.candidates(base)
    assert len(cands) == 9, len(cands)
    names = [n for n, _ in cands]
    assert names[0] == "uniformx1", "the baseline configuration must come first"
    assert len(set(names)) == 9, names
    weights = {c.style_weight for _, c in cands}
    assert weights == {2.5e5, 1e6, 4e6}, weights
    # The profiles are meant to redistribute style weight across layers rather than
    # change its total. They are close but not exactly equal: uniform sums to 5.0
    # while fine and coarse sum to 5.25, so changing profile also raises the total
    # style strength by 5%. That is small next to the 16x span of the multipliers and
    # is recorded as a known confound rather than silently fixed, because the policy
    # was already frozen and the evaluation run against it.
    totals = {name: sum(w.values()) for name, w in LAYER_PROFILES.items()}
    spread = (max(totals.values()) - min(totals.values())) / min(totals.values())
    assert spread < 0.10, f"profiles differ in total weight by {spread:.0%}: {totals}"
    # Any prefix spans profiles, so a reduced trial budget is still informative.
    assert len({n.split("x")[0] for n in names[:3]}) == 3, names[:3]


@test("model")
def enhancement_returns_the_candidate_with_the_best_objective():
    from src.device import pick_device
    from src.enhance import Enhancer, StylePolicy
    from src.nst import StyleTransfer
    from src.style_classifier import StyleScorer

    if not _have("style_classifier.pt") or \
            not _have("style_policy.json"):
        raise Skip("style classifier or frozen policy missing")
    policy = StylePolicy.load()
    device = pick_device()
    enhancer = Enhancer(StyleTransfer(device, avg_pool=policy.baseline.avg_pool),
                        StyleScorer(device), policy)
    # A cheap configuration: the search logic is what is under test, not image quality.
    cheap = policy.baseline.replace(steps=6, size=96)
    content = _demo_image(21, 128)
    style_file = "vangogh-bedroom.jpg"
    style = Image.open(ROOT / "materials" / "styles" / style_file)
    out = enhancer.enhance(content, style, style_file, cfg=cheap, trials=4)

    assert len(out["trace"]) == 4, out["trace"]
    best = max(out["trace"], key=lambda r: r["objective"])
    assert out["candidate"] == best["candidate"], (out["candidate"], best["candidate"])
    assert approx(out["objective"], best["objective"])
    # The objective really is log p(target) + mu * ssim, computed on the returned image.
    expected = math.log(max(best["target_prob"], 1e-9)) \
        + policy.enhancement.mu_ssim * best["ssim_content"]
    assert approx(out["objective"], expected, tol=1e-6), (out["objective"], expected)
    # There is no screening stage any more, so the returned image is a full-budget paint.
    assert out["steps"] == cheap.steps
    assert isinstance(out["image"], Image.Image)
    for row in out["trace"]:
        assert 0.0 <= row["target_prob"] <= 1.0, row
        assert -1.0 <= row["ssim_content"] <= 1.0, row


@test("model")
def style_scorer_prefers_the_real_painting_over_a_photograph():
    from src.device import pick_device
    from src.style_classifier import StyleScorer

    if not _have("style_classifier.pt"):
        raise Skip("style classifier not trained yet")
    scorer = StyleScorer(pick_device())
    painting_file = "vangogh-bedroom.jpg"
    painting = Image.open(ROOT / "materials" / "styles" / painting_file)
    photos = sorted((ROOT / "data" / "dev_content").glob("dev_*"))
    if not photos:
        raise Skip("no development photos")
    on_painting = scorer.score(painting, painting_file)
    on_photo = scorer.score(Image.open(photos[0]), painting_file)
    assert on_painting["target_prob"] > on_photo["target_prob"], (on_painting, on_photo)
    assert on_photo["photo_prob"] > on_painting["photo_prob"], (on_painting, on_photo)


# ======================================================================
# engine
# ======================================================================

def _engine():
    sys.path.insert(0, str(ROOT / "student"))
    from engine import ArtEngine

    return ArtEngine()


@test("engine")
def engine_constructs_and_exposes_the_gallery():
    eng = _engine()
    assert len(eng.styles) >= 20, f"the gallery needs at least 20 paintings, has {len(eng.styles)}"
    assert set(eng.style_by_file) == {s["file"] for s in eng.styles}
    for item in eng.styles:
        assert Path(item["path"]).is_file(), item["path"]
    assert isinstance(eng.describe_device(), str) and eng.describe_device() != "not set"


@test("engine")
def style_policy_has_every_key_the_sidebar_reads():
    eng = _engine()
    policy = eng.style_policy
    for key in ("status", "baseline", "enhancement"):
        assert key in policy, key
    for key in ("steps", "size", "content_weight", "style_weight", "content_layer",
                "style_layer_weights", "optimizer"):
        assert key in policy["baseline"], key
    for key in ("name", "uses_search", "trials"):
        assert key in policy["enhancement"], key
    if policy["status"] == "frozen":
        base = policy["baseline"]
        assert isinstance(base["steps"], int) and base["steps"] > 0
        assert float(base["style_weight"]) > 0
        assert base["content_layer"] in __import__("src.nst", fromlist=["x"]).VGG19_LAYERS


@test("engine")
def model_card_names_a_part_three_feature():
    eng = _engine()
    card = eng.model_card()
    assert set(card) >= {"subject", "style", "features"}
    assert isinstance(card["features"], dict)
    if _have("curator.pt"):
        assert card["features"], "Part 3 needs at least one feature listed in the model card"
        assert "B" in card["features"]


@test("engine")
def analyze_subject_returns_the_documented_shape():
    eng = _engine()
    if not _have("analyzer_final.pt"):
        raise Skip("analyzer not trained yet")
    pets = sorted((ROOT / "data" / "oxford_pet" / "oxford-iiit-pet" / "images").glob("*.jpg"))
    if not pets:
        raise Skip("pet images unavailable")
    result = eng.analyze_subject(Image.open(pets[0]))
    assert isinstance(result["label"], str) and result["label"]
    assert result["detail"]
    if not result.get("rejected"):
        assert 0.0 <= float(result["confidence"]) <= 1.0
        levels = [h["level"] for h in result["hierarchy"]]
        assert levels == ["species", "breed"], levels
        assert all(0.0 <= float(h["confidence"]) <= 1.0 for h in result["hierarchy"])
        assert all(0.0 <= v <= 1.0 for v in result["scores"].values())


@test("engine")
def analyze_subject_rejects_a_photo_that_is_not_a_pet():
    eng = _engine()
    if not _have("analyzer_final.pt") or not _have("ood.json"):
        raise Skip("analyzer or open-set threshold missing")
    if not eng.ood.get("enabled"):
        raise Skip("open-set rejection disabled")
    landscape = ROOT / "data" / "dev_content" / "dev_waterfall.jpg"
    if not landscape.is_file():
        raise Skip("no development landscape photo")
    result = eng.analyze_subject(Image.open(landscape))
    assert result.get("rejected") is True, result
    assert result["reason"], "a rejection must explain itself"
    assert result["confidence"] is None


@test("engine")
def stylize_returns_an_image_and_the_weights_it_was_given():
    eng = _engine()
    if eng.style_policy["status"] != "frozen":
        raise Skip("no frozen style policy yet")
    content = _demo_image(6, 128)
    style = Image.open(ROOT / "materials" / "styles" / "vangogh-bedroom.jpg")
    seen: list[tuple[int, int]] = []
    out = eng.stylize(content, style, steps=12, content_weight=1.0, style_weight=5e5,
                      size=128, progress=lambda s, t: seen.append((s, t)), style_name="The Bedroom")
    for key in ("image", "style_name", "content_weight", "style_weight", "steps", "size",
                "seconds", "content_loss", "style_loss", "optimizer"):
        assert key in out, key
    assert isinstance(out["image"], Image.Image)
    assert out["content_weight"] == 1.0 and out["style_weight"] == 5e5
    assert out["steps"] == 12 and out["size"] == 128
    assert seen and seen[-1][0] <= seen[-1][1], seen[-1]


@test("engine")
def generate_baseline_and_enhanced_both_return_a_mode():
    eng = _engine()
    if eng.style_policy["status"] != "frozen" or not _have("style_classifier.pt"):
        raise Skip("frozen policy or style classifier missing")
    content = _demo_image(7, 128)
    item = eng.style_by_file["vangogh-bedroom.jpg"]
    style = Image.open(item["path"])
    base = eng.generate(content, style, mode="baseline", steps=10, size=128,
                        style_name=item["title"])
    assert base["mode"] == "baseline" and base["fallback_reason"] == ""
    assert isinstance(base["image"], Image.Image)
    enh = eng.generate(content, style, mode="enhanced", steps=10, size=128,
                       style_name=item["title"], trials=2)
    assert enh["mode"] in ("enhanced", "baseline_fallback"), enh["mode"]
    assert isinstance(enh["image"], Image.Image)
    if enh["mode"] == "enhanced":
        assert enh["trials"] == 2
        assert 0.0 <= float(enh["target_prob"]) <= 1.0


@test("engine")
def generate_falls_back_instead_of_crashing_on_an_unknown_painting():
    eng = _engine()
    if eng.style_policy["status"] != "frozen":
        raise Skip("no frozen style policy yet")
    content = _demo_image(8, 128)
    style = _demo_image(9, 128)  # not a gallery painting
    out = eng.generate(content, style, mode="enhanced", steps=8, size=128,
                       style_name="Not A Real Painting")
    assert out["mode"] == "baseline_fallback", out["mode"]
    assert out["fallback_reason"], "a fallback must say why"
    assert isinstance(out["image"], Image.Image)


@test("engine")
def match_style_ranks_gallery_files_and_rejects_an_empty_prompt():
    eng = _engine()
    if not _have("curator.pt"):
        raise Skip("curator not trained yet")
    try:
        eng.match_style("   ")
    except ValueError:
        pass
    else:
        raise AssertionError("an empty prompt must raise ValueError")
    out = eng.match_style("a dark gloomy nightclub crowded with people", k=5)
    assert out["prompt"] and out["method"]
    assert 1 <= len(out["ranked"]) <= 5
    scores = [r["score"] for r in out["ranked"]]
    assert scores == sorted(scores, reverse=True), "ranked list must be sorted best first"
    for row in out["ranked"]:
        assert row["file"] in eng.style_by_file, row["file"]
        assert row["title"] and row["artist"]


@test("engine")
def unimplemented_features_raise_not_implemented():
    eng = _engine()
    for call in (lambda: eng.match_vibe("hi"),
                 lambda: eng.advise_styles(_demo_image(10, 64)),
                 lambda: eng.encode_image(_demo_image(11, 64), {}),
                 lambda: eng.custom_feature(_demo_image(12, 64), "note")):
        try:
            call()
        except NotImplementedError:
            continue
        raise AssertionError("features we did not implement must raise NotImplementedError "
                             "so the UI shows a placeholder instead of crashing")


# ======================================================================
# app (headless Streamlit)
# ======================================================================

@test("app")
def streamlit_app_starts_and_renders_every_tab():
    try:
        from streamlit.testing.v1 import AppTest
    except Exception as exc:  # noqa: BLE001
        raise Skip(f"streamlit AppTest unavailable: {exc}")
    at = AppTest.from_file(str(ROOT / "student" / "app.py"), default_timeout=300)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert any("AI Art Studio" in t.value for t in at.title), [t.value for t in at.title]
    # The sidebar must be able to draw from style_policy without a trained model.
    labels = [w.label for w in at.sidebar.number_input] + [w.label for w in at.sidebar.selectbox]
    assert any("Steps" in str(l) for l in labels), labels


@test("app")
def streamlit_app_runs_the_subject_tab_end_to_end():
    try:
        from streamlit.testing.v1 import AppTest
    except Exception as exc:  # noqa: BLE001
        raise Skip(f"streamlit AppTest unavailable: {exc}")
    if not _have("analyzer_final.pt"):
        raise Skip("analyzer not trained yet")
    # materials/content supplies the "Use a sample photo" button the test clicks.
    samples = sorted((ROOT / "materials" / "content").glob("*"))
    if not any(p.suffix.lower() in (".jpg", ".jpeg", ".png") for p in samples):
        raise Skip("no sample photos in materials/content")
    at = AppTest.from_file(str(ROOT / "student" / "app.py"), default_timeout=600)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    sample_buttons = [b for b in at.button if "sample photo" in str(b.label)]
    assert sample_buttons, [b.label for b in at.button]
    sample_buttons[0].click().run()
    assert not at.exception, [str(e) for e in at.exception]
    analyze = [b for b in at.button if "Analyze subject" in str(b.label)]
    assert analyze, [b.label for b in at.button]
    analyze[0].click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert at.metric, "the Subject tab should show a predicted-subject metric"
    assert at.metric[0].label == "Predicted subject"
    assert at.metric[0].value, "the metric must have a value"


@test("app")
def streamlit_app_runs_the_curator_feature_end_to_end():
    try:
        from streamlit.testing.v1 import AppTest
    except Exception as exc:  # noqa: BLE001
        raise Skip(f"streamlit AppTest unavailable: {exc}")
    if not _have("curator.pt"):
        raise Skip("curator not trained yet")
    at = AppTest.from_file(str(ROOT / "student" / "app.py"), default_timeout=600)
    at.run()
    at.sidebar.radio[0].set_value("B").run()
    assert not at.exception, [str(e) for e in at.exception]
    text_inputs = [t for t in at.text_input if "feel like" in str(t.label)]
    assert text_inputs, [t.label for t in at.text_input]
    text_inputs[0].set_value("a dark gloomy nightclub").run()
    find = [b for b in at.button if "Find paintings" in str(b.label)]
    assert find, [b.label for b in at.button]
    find[0].click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert at.radio, "the ranked paintings should offer a choice"


# ======================================================================
# runner
# ======================================================================

def main() -> int:
    wanted = set(sys.argv[1:])
    rows = [(g, n, f) for g, n, f in TESTS if not wanted or g in wanted]
    width = max(len(n) for _, n, _ in rows) if rows else 10
    passed = failed = skipped = 0
    failures: list[tuple[str, str]] = []
    current_group = None
    for group, name, fn in rows:
        if group != current_group:
            print(f"\n[{group}]")
            current_group = group
        t0 = time.time()
        try:
            fn()
        except Skip as exc:
            skipped += 1
            print(f"  SKIP  {name.ljust(width)}  {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            failures.append((name, traceback.format_exc()))
            print(f"  FAIL  {name.ljust(width)}  {type(exc).__name__}: {exc}")
        else:
            passed += 1
            print(f"  ok    {name.ljust(width)}  {time.time() - t0:.2f}s")
    print(f"\n{passed} passed, {failed} failed, {skipped} skipped")
    for name, tb in failures:
        print(f"\n--- {name} ---\n{tb}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
