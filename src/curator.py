"""Part 3, Feature B — Semantic Curator: rank the 20 paintings for a text description.

Baseline
--------
A pretrained CLIP dual-encoder. The query is embedded as-is and scored by cosine
similarity against the paintings' image embeddings. Nothing is trained.

Improvement candidates (compared in run_feature_b.py)
-----------------------------------------------------
1. `prompt ensembling` — the query is placed into several natural-language
   templates and the resulting text embeddings are averaged, which removes some
   of the sensitivity to how the user phrases the request.
2. `tag blend` — the painting's tag text is mixed into the score with one
   weight; this is the frozen configuration (weight 0.1). Caveat: the queries
   were written with the tags visible (report §3.5).
3. two trained rankers — a 4-weight fusion and a 512-weight diagonal head,
   both with a pairwise hinge loss; both were rejected by cross-validation and
   are kept as ablations.

run_feature_b.py saves the chosen configuration to
student/checkpoints/curator.pt and the engine loads it. The test split was
scored once under an earlier, flawed protocol; the final split is the clean
held-out split (report §3.3).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
STYLES = ROOT / "materials" / "styles"
QUERY_FILE = ROOT / "eval" / "feature_b_queries.json"
CKPT = ROOT / "student" / "checkpoints" / "curator.pt"

CLIP_MODEL = "ViT-B-32-quickgelu"
CLIP_PRETRAINED = "openai"

# Templates for prompt ensembling. {q} is the user's description.
TEMPLATES: tuple[str, ...] = (
    "{q}",
    "a painting of {q}",
    "a post-impressionist oil painting of {q}",
    "an artwork showing {q}",
    "a painting characterised by {q}",
    "{q}, painted in oil on canvas",
)


# ----------------------------------------------------------------------
# CLIP wrapper
# ----------------------------------------------------------------------

class Clip:
    def __init__(self, device: torch.device):
        import open_clip

        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            CLIP_MODEL, pretrained=CLIP_PRETRAINED
        )
        self.model = self.model.to(device).eval()
        self.tokenizer = open_clip.get_tokenizer(CLIP_MODEL)

    @torch.no_grad()
    def embed_images(self, paths: list[Path]) -> torch.Tensor:
        batch = torch.stack([
            self.preprocess(Image.open(p).convert("RGB")) for p in paths
        ]).to(self.device)
        emb = self.model.encode_image(batch).float()
        return F.normalize(emb, dim=-1)

    @torch.no_grad()
    def embed_texts(self, texts: list[str]) -> torch.Tensor:
        tokens = self.tokenizer(texts).to(self.device)
        emb = self.model.encode_text(tokens).float()
        return F.normalize(emb, dim=-1)

    def embed_query(self, query: str, ensemble: bool) -> torch.Tensor:
        texts = [t.format(q=query) for t in TEMPLATES] if ensemble else [query]
        emb = self.embed_texts(texts)
        return F.normalize(emb.mean(0, keepdim=True), dim=-1)


# ----------------------------------------------------------------------
# Gallery + queries
# ----------------------------------------------------------------------

def load_gallery() -> list[dict]:
    manifest = json.loads((STYLES / "manifest.json").read_text())
    for item in manifest:
        item["path"] = str(STYLES / item["file"])
    return manifest


def load_queries() -> list[dict]:
    return json.loads(QUERY_FILE.read_text())["queries"]


def tag_sentence(item: dict) -> str:
    """One text description of a painting built only from its gallery metadata."""
    return f"{item['title']} by {item['artist']}: " + ", ".join(item["tags"])


# ----------------------------------------------------------------------
# Ranking metrics
# ----------------------------------------------------------------------

def dcg(gains: list[float]) -> float:
    return float(sum(g / np.log2(i + 2) for i, g in enumerate(gains)))


def rank_metrics(order: list[str], rel: dict[str, int], k: int = 5) -> dict[str, float]:
    """order: filenames best-first. rel: filename -> graded relevance (2/1), missing = 0."""
    gains = [rel.get(f, 0) for f in order]
    ideal = sorted(rel.values(), reverse=True) + [0] * len(order)
    hits = [1.0 if g > 0 else 0.0 for g in gains]
    n_rel = sum(1 for v in rel.values() if v > 0)
    first = next((i + 1 for i, g in enumerate(gains) if g > 0), None)
    # Average precision over the full ranking.
    ap, found = 0.0, 0
    for i, g in enumerate(gains):
        if g > 0:
            found += 1
            ap += found / (i + 1)
    return {
        "p_at_1": hits[0],
        "p_at_5": float(np.mean(hits[:k])),
        "r_at_5": float(sum(hits[:k]) / n_rel) if n_rel else 0.0,
        "ndcg_at_5": dcg(gains[:k]) / dcg(ideal[:k]) if dcg(ideal[:k]) > 0 else 0.0,
        "mrr": 1.0 / first if first else 0.0,
        "ap": ap / n_rel if n_rel else 0.0,
        "top1_grade": float(gains[0]),
    }


def aggregate(per_query: list[dict[str, float]]) -> dict[str, float]:
    keys = per_query[0].keys()
    return {k: float(np.mean([q[k] for q in per_query])) for k in keys}


# ----------------------------------------------------------------------
# The ranker
# ----------------------------------------------------------------------

#: Per-(query, painting) similarity features the lightweight ranker combines.
FEATURE_NAMES: tuple[str, ...] = ("img_bare", "img_ensemble", "tag_text", "title_text")


@dataclass
class CuratorConfig:
    ensemble: bool = True
    tag_weight: float = 0.0        # 0 disables the fixed-weight tag blend
    use_head: bool = False         # 512-parameter diagonal re-weighting (ablation)
    use_fusion: bool = False       # 4-parameter learned feature fusion
    name: str = "baseline"

    def as_dict(self) -> dict:
        return {"ensemble": self.ensemble, "tag_weight": self.tag_weight,
                "use_head": self.use_head, "use_fusion": self.use_fusion,
                "name": self.name}


class Curator:
    """Scores the gallery for a query under a given configuration."""

    def __init__(self, clip: Clip, gallery: list[dict] | None = None,
                 head: torch.Tensor | None = None,
                 fusion: torch.Tensor | None = None):
        self.clip = clip
        self.gallery = gallery or load_gallery()
        self.files = [it["file"] for it in self.gallery]
        self.image_emb = clip.embed_images([Path(it["path"]) for it in self.gallery])
        self.tag_emb = clip.embed_texts([tag_sentence(it) for it in self.gallery])
        self.title_emb = clip.embed_texts([f"{it['title']} by {it['artist']}" for it in self.gallery])
        self.head = head        # log-scale diagonal weights, shape (D,)
        self.fusion = fusion    # feature-fusion weights, shape (len(FEATURE_NAMES),)
        self._query_cache: dict[tuple[str, bool], torch.Tensor] = {}

    # -- embeddings -----------------------------------------------------

    def query_embedding(self, query: str, ensemble: bool) -> torch.Tensor:
        key = (query, ensemble)
        if key not in self._query_cache:
            self._query_cache[key] = self.clip.embed_query(query, ensemble)
        return self._query_cache[key]

    def _weighted(self, a: torch.Tensor, b: torch.Tensor,
                  head: torch.Tensor | None) -> torch.Tensor:
        """Cosine similarity, optionally after a learned diagonal re-weighting."""
        if head is None:
            return a @ b.t()
        w = torch.exp(head).to(a.device)
        return F.normalize(a * w, dim=-1) @ F.normalize(b * w, dim=-1).t()

    # -- the 4 features the lightweight ranker uses ---------------------

    def feature_matrix(self, query: str) -> torch.Tensor:
        """(n_paintings, len(FEATURE_NAMES)), standardised within this query.

        Standardising per query means the learned weights describe how to *combine*
        evidence rather than having to absorb each query's overall similarity scale,
        which is what lets four parameters generalise from twenty queries.
        """
        q_bare = self.query_embedding(query, False)
        q_ens = self.query_embedding(query, True)
        cols = [
            (q_bare @ self.image_emb.t()).squeeze(0),
            (q_ens @ self.image_emb.t()).squeeze(0),
            (q_ens @ self.tag_emb.t()).squeeze(0),
            (q_ens @ self.title_emb.t()).squeeze(0),
        ]
        x = torch.stack(cols, dim=1)
        return (x - x.mean(0, keepdim=True)) / x.std(0, keepdim=True).clamp_min(1e-6)

    # -- scoring --------------------------------------------------------

    def scores(self, query: str, cfg: CuratorConfig) -> torch.Tensor:
        if cfg.use_fusion:
            if self.fusion is None:
                raise RuntimeError("fusion weights were never fitted")
            return self.feature_matrix(query) @ self.fusion.to(self.image_emb.device)
        head = self.head if cfg.use_head else None
        q = self.query_embedding(query, cfg.ensemble)
        s = self._weighted(q, self.image_emb, head).squeeze(0)
        if cfg.tag_weight:
            s = (1 - cfg.tag_weight) * s \
                + cfg.tag_weight * self._weighted(q, self.tag_emb, head).squeeze(0)
        return s

    def rank(self, query: str, cfg: CuratorConfig, k: int | None = None) -> list[dict]:
        s = self.scores(query, cfg)
        order = torch.argsort(s, descending=True).tolist()
        if k:
            order = order[:k]
        return [{**self.gallery[i], "score": float(s[i])} for i in order]

    def evaluate(self, queries: list[dict], cfg: CuratorConfig) -> tuple[dict, list[dict]]:
        rows, metrics = [], []
        for q in queries:
            ranked = self.rank(q["text"], cfg)
            order = [r["file"] for r in ranked]
            m = rank_metrics(order, q["rel"])
            metrics.append(m)
            rows.append({"id": q["id"], "text": q["text"], "split": q["split"],
                         "top5": order[:5], **m})
        return aggregate(metrics), rows


# ----------------------------------------------------------------------
# Training the lightweight ranking head (DEV queries only)
# ----------------------------------------------------------------------

def _pairs(curator: Curator, queries: list[dict]) -> tuple[list[int], list[int], list[int]]:
    """All (query, relevant, irrelevant) index triples for a pairwise ranking loss."""
    qi_list, pos_list, neg_list = [], [], []
    for qi, q in enumerate(queries):
        pos = [i for i, f in enumerate(curator.files) if q["rel"].get(f, 0) > 0]
        neg = [i for i, f in enumerate(curator.files) if q["rel"].get(f, 0) == 0]
        for p in pos:
            for n in neg:
                qi_list.append(qi)
                pos_list.append(p)
                neg_list.append(n)
    return qi_list, pos_list, neg_list


def train_fusion(curator: Curator, queries: list[dict], weight_decay: float = 0.1,
                 epochs: int = 400, lr: float = 0.05, margin: float = 0.5,
                 seed: int = 1337) -> torch.Tensor:
    """Fit the 4 fusion weights with a pairwise hinge loss. No early stopping,
    so the fit does not peek at any evaluation metric; capacity is controlled by
    the weight decay alone, which is chosen by cross-validation."""
    torch.manual_seed(seed)
    device = curator.image_emb.device
    feats = torch.stack([curator.feature_matrix(q["text"]) for q in queries])  # (Q, N, F)
    qi, pos, neg = _pairs(curator, queries)
    if not qi:
        return torch.zeros(len(FEATURE_NAMES), device=device)
    qi_t = torch.tensor(qi, device=device)
    pos_t = torch.tensor(pos, device=device)
    neg_t = torch.tensor(neg, device=device)

    w = torch.zeros(len(FEATURE_NAMES), device=device, requires_grad=True)
    with torch.no_grad():
        w += 0.5  # start from an equal, positive blend
    opt = torch.optim.Adam([w], lr=lr)
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        scores = feats @ w                       # (Q, N)
        s_pos = scores[qi_t, pos_t]
        s_neg = scores[qi_t, neg_t]
        loss = F.relu(margin - (s_pos - s_neg)).mean() + weight_decay * w.pow(2).sum()
        loss.backward()
        opt.step()
    return w.detach()


def cross_validate(curator: Curator, queries: list[dict], build, cfg: CuratorConfig,
                   folds: int = 5, seed: int = 1337) -> dict:
    """k-fold CV over the development queries.

    `build(train_queries)` fits whatever the configuration needs, installing it on
    the curator. Metrics are only ever computed on the held-out fold, so a
    configuration that memorises its training queries cannot win the comparison.

    The curator's fitted state (`head`, `fusion`) is snapshotted before each fold
    and restored afterwards, and again when the loop ends. Without that, the last
    fold's parameters would stay installed and leak into whatever is evaluated
    next — which is a silent wrong answer rather than an error.
    """
    import numpy as _np

    if folds > len(queries):
        raise ValueError(f"{folds} folds but only {len(queries)} queries")
    order = _np.random.default_rng(seed).permutation(len(queries))
    chunks = _np.array_split(order, folds)
    outer_state = (curator.head, curator.fusion)
    per_fold = []
    try:
        for f in range(folds):
            test_idx = set(int(i) for i in chunks[f])
            train_q = [q for i, q in enumerate(queries) if i not in test_idx]
            test_q = [q for i, q in enumerate(queries) if i in test_idx]
            if not test_q:
                raise ValueError(f"fold {f} is empty")
            before = (curator.head, curator.fusion)
            build(train_q)
            m, _ = curator.evaluate(test_q, cfg)
            per_fold.append(m)
            curator.head, curator.fusion = before
    finally:
        curator.head, curator.fusion = outer_state
    keys = per_fold[0].keys()
    return {k: float(_np.mean([f[k] for f in per_fold])) for k in keys} | {
        "cv_folds": folds,
        "ndcg_at_5_std": float(_np.std([f["ndcg_at_5"] for f in per_fold], ddof=1)),
    }


def train_head(clip: Clip, curator: Curator, dev_queries: list[dict],
               cfg: CuratorConfig, epochs: int = 300, lr: float = 0.05,
               weight_decay: float = 0.02, margin: float = 0.05,
               seed: int = 1337) -> tuple[torch.Tensor, dict]:
    """Pairwise hinge ranking loss on a diagonal re-weighting of CLIP space.
    Fits on the queries it is given (16 per CV fold, or all 20 dev queries for the
    in-sample refit). Every 10 epochs it scores those same training queries and keeps
    the best snapshot. That is a training-score snapshot, not early stopping on
    validation data. Held-out queries are never used."""
    torch.manual_seed(seed)
    device = clip.device
    dim = curator.image_emb.shape[1]
    head = torch.zeros(dim, device=device, requires_grad=True)
    opt = torch.optim.Adam([head], lr=lr, weight_decay=0.0)

    # Pre-embed dev queries once.
    q_emb = torch.cat([clip.embed_query(q["text"], cfg.ensemble) for q in dev_queries])
    files = curator.files
    pos_idx, neg_idx = [], []
    for qi, q in enumerate(dev_queries):
        pos = [i for i, f in enumerate(files) if q["rel"].get(f, 0) > 0]
        neg = [i for i, f in enumerate(files) if q["rel"].get(f, 0) == 0]
        for p in pos:
            for n in neg:
                pos_idx.append((qi, p))
                neg_idx.append((qi, n))
    pq = torch.tensor([a for a, _ in pos_idx], device=device)
    pp = torch.tensor([b for _, b in pos_idx], device=device)
    nq = torch.tensor([a for a, _ in neg_idx], device=device)
    nn_ = torch.tensor([b for _, b in neg_idx], device=device)

    img = curator.image_emb
    best = {"ndcg_at_5": -1.0, "epoch": -1}
    best_head = head.detach().clone()
    history = []

    for epoch in range(1, epochs + 1):
        opt.zero_grad(set_to_none=True)
        w = torch.exp(head)
        qw = F.normalize(q_emb * w, dim=-1)
        iw = F.normalize(img * w, dim=-1)
        sim = qw @ iw.t()
        s_pos = sim[pq, pp]
        s_neg = sim[nq, nn_]
        loss = F.relu(margin - (s_pos - s_neg)).mean() + weight_decay * head.pow(2).mean()
        loss.backward()
        opt.step()

        if epoch % 10 == 0 or epoch == epochs:
            curator.head = head.detach()
            dev_cfg = CuratorConfig(**{**cfg.as_dict(), "use_head": True,
                                        "use_fusion": False})
            m, _ = curator.evaluate(dev_queries, dev_cfg)
            history.append({"epoch": epoch, "loss": float(loss.detach()), **m})
            if m["ndcg_at_5"] > best["ndcg_at_5"]:
                best = {"ndcg_at_5": m["ndcg_at_5"], "epoch": epoch}
                best_head = head.detach().clone()
    curator.head = best_head
    return best_head, {"best": best, "history": history,
                       "n_pairs": len(pos_idx), "n_dev_queries": len(dev_queries),
                       "hyperparams": {"lr": lr, "weight_decay": weight_decay,
                                       "margin": margin, "epochs": epochs}}
