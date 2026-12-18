"""Generate every figure the report needs, from the JSON results in reports/.

The W&B dashboards hold the same per-epoch numbers, but the assignment asks for
the curves to be *in* the PDF, so they are re-plotted here from the recorded
history. Figures land in reports/figures/.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
CKPT = ROOT / "student" / "checkpoints"

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9,
    "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
    "axes.spines.right": False, "figure.autolayout": True,
})
BASE_C, ENH_C = "#8c8c8c", "#8c3a2f"


def _load(name: str) -> dict | None:
    path = REPORTS / name
    return json.loads(path.read_text()) if path.is_file() else None


def _save(fig, name: str) -> str:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}")
    return name


# ----------------------------------------------------------------------
# Part 1
# ----------------------------------------------------------------------

def training_curves() -> None:
    runs = [("analyzer_baseline_result.json", "frozen backbone (baseline)", BASE_C),
            ("analyzer_finetune_result.json", "fine-tuned (flat 37-way)", "#2f6f8c"),
            ("analyzer_final_result.json", "fine-tuned + hierarchy (app model, extension)", ENH_C)]
    loaded = [(label, colour, _load(name)) for name, label, colour in runs]
    loaded = [(l, c, d) for l, c, d in loaded if d]
    if not loaded:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for label, colour, data in loaded:
        hist = data["history"]
        ep = [h["epoch"] for h in hist]
        axes[0].plot(ep, [h["train/loss"] for h in hist], "--", color=colour, alpha=0.7,
                     label=f"{label} — train")
        axes[0].plot(ep, [h["val/loss"] for h in hist], "-", color=colour,
                     label=f"{label} — val")
        axes[1].plot(ep, [h["train/breed_acc"] for h in hist], "--", color=colour, alpha=0.7)
        axes[1].plot(ep, [h["val/breed_acc"] for h in hist], "-", color=colour, label=label)
    axes[0].set(xlabel="epoch", ylabel="cross-entropy loss",
                title="Loss (baseline includes label smoothing;\nhierarchical includes the species term)")
    axes[1].set(xlabel="epoch", ylabel="top-1 accuracy", title="Breed accuracy")
    axes[0].legend(fontsize=6)
    axes[1].legend(fontsize=6, loc="lower right")
    _save(fig, "part1_training_curves.png")


def test_comparison() -> None:
    names = [("analyzer_baseline_result.json", "frozen\nbaseline"),
             ("analyzer_finetune_result.json", "fine-tuned\nflat"),
             ("analyzer_final_result.json", "fine-tuned\n+ hierarchy")]
    rows = [(label, _load(f)) for f, label in names]
    rows = [(l, d) for l, d in rows if d and d.get("test")]
    if not rows:
        return
    metrics = ["breed_acc", "breed_macro_f1", "breed_top5"]
    pretty = ["top-1", "macro-F1", "top-5"]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    width = 0.8 / len(rows)
    x = np.arange(len(metrics))
    for i, (label, data) in enumerate(rows):
        vals = [data["test"][m] for m in metrics]
        bars = ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=label)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}",
                    ha="center", fontsize=7)
    ax.set(xticks=x, xticklabels=pretty, ylim=(0.8, 1.02),
           ylabel="score on the held-out test set (3669 images)",
           title="Part 1 — same held-out test set")
    ax.legend(fontsize=7)
    _save(fig, "part1_test_comparison.png")


def optuna_figures() -> None:
    data = _load("optuna_analyzer.json")
    if not data:
        return
    trials = [t for t in data["trials"] if t["value"] is not None]
    if not trials:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    values = [t["value"] for t in trials]
    # Optuna also stores a value for a pruned trial (its last report), so split by state:
    # each trial is drawn once, and "best so far" counts completed trials only.
    done = [t for t in trials if t["state"] == "COMPLETE"]
    axes[0].scatter([t["number"] for t in done], [t["value"] for t in done], s=18,
                    color=ENH_C, label=f"completed ({len(done)})")
    axes[0].plot([t["number"] for t in done], np.maximum.accumulate([t["value"] for t in done]),
                 color="#2f6f8c", label="best so far (completed)")
    pruned = [t for t in trials if t["state"] == "PRUNED"]
    if pruned:
        axes[0].scatter([t["number"] for t in pruned], [t["value"] for t in pruned],
                        marker="x", s=16, color="#999999",
                        label=f"pruned ({len(pruned)}, at last value)")
    axes[0].set(xlabel="trial", ylabel="validation top-1", title="Optuna search history")
    axes[0].legend(fontsize=7, loc="lower right")

    lrs = [t["params"]["head_lr"] for t in trials]
    sc = axes[1].scatter(lrs, values, s=20, c=[t["params"]["unfreeze"] for t in trials],
                         cmap="coolwarm")
    axes[1].set(xscale="log", xlabel="head learning rate", ylabel="validation top-1",
                title="Head LR vs score (colour = unfrozen stages)")
    axes[1].legend(*sc.legend_elements(), title="unfrozen stages", fontsize=7, title_fontsize=7)
    _save(fig, "part1_optuna.png")


def per_class_delta() -> None:
    base = CKPT / "analyzer_baseline_test_logits.pt"
    fine = CKPT / "analyzer_finetune_test_logits.pt"  # the flat model in the §1.3 table
    if not (base.is_file() and fine.is_file()):
        return
    b = torch.load(base, map_location="cpu", weights_only=False)
    f = torch.load(fine, map_location="cpu", weights_only=False)
    names = json.loads((ROOT / "data" / "pets_splits.json").read_text())["breed_names"]
    y = b["breed_y"]
    pb, pf = b["breed_logits"].argmax(-1), f["breed_logits"].argmax(-1)
    rows = []
    for c in range(len(names)):
        mask = y == c
        if not mask.any():
            continue
        rows.append((names[c], float((pb[mask] == c).float().mean()),
                     float((pf[mask] == c).float().mean())))
    rows.sort(key=lambda r: r[2] - r[1])
    labels = [r[0].replace("_", " ") for r in rows]
    delta = [r[2] - r[1] for r in rows]
    fig, ax = plt.subplots(figsize=(6.5, 7.5))
    colours = [ENH_C if d > 0 else "#4a6fa5" for d in delta]
    ax.barh(range(len(rows)), delta, color=colours)
    ax.set(yticks=range(len(rows)), yticklabels=labels,
           xlabel="fine-tuned minus frozen baseline (per-class accuracy)",
           title="Part 1 — where fine-tuning helped and hurt")
    ax.tick_params(axis="y", labelsize=6)
    ax.axvline(0, color="black", lw=0.8)
    _save(fig, "part1_per_class_delta.png")

    # confusion crops: the breeds the baseline confused most
    conf = np.zeros((len(names), len(names)), dtype=int)
    for t, p in zip(y.tolist(), pb.tolist()):
        conf[t, p] += 1
    off = conf.copy()
    np.fill_diagonal(off, 0)
    worst = np.dstack(np.unravel_index(np.argsort(off.ravel())[::-1][:12], off.shape))[0]
    keep = sorted({int(i) for pair in worst for i in pair})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    for ax, pred, title in ((axes[0], pb, "frozen baseline"), (axes[1], pf, "fine-tuned")):
        m = np.zeros((len(keep), len(keep)), dtype=float)
        for t, p in zip(y.tolist(), pred.tolist()):
            if t in keep and p in keep:
                m[keep.index(t), keep.index(p)] += 1
        m = m / np.maximum(1, m.sum(1, keepdims=True))
        im = ax.imshow(m, cmap="magma", vmin=0, vmax=1)
        ax.set(xticks=range(len(keep)), yticks=range(len(keep)),
               xticklabels=[names[i].replace("_", " ") for i in keep],
               yticklabels=[names[i].replace("_", " ") for i in keep],
               title=f"{title} — most confused breeds")
        ax.tick_params(axis="x", rotation=90, labelsize=6)
        ax.tick_params(axis="y", labelsize=6)
        ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.7, label="row-normalised rate")
    _save(fig, "part1_confusion_crops.png")


def ood_figures() -> None:
    data = _load("ood_calibration.json")
    if not data:
        return
    sel = data["selection"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    names = list(sel)
    aurocs = [sel[n]["auroc_val_vs_calib"] for n in names]
    colours = [ENH_C if n == data["selected"]["score"] else BASE_C for n in names]
    axes[0].barh(range(len(names)), aurocs, color=colours)
    axes[0].set(yticks=range(len(names)), yticklabels=names, xlim=(0.5, 1.0),
                xlabel="AUROC (validation pets vs Places365 subset A)",
                title="Open-set scores compared")
    for i, v in enumerate(aurocs):
        axes[0].text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=7)

    held = data["heldout"]
    labels = [k for k in held if k != "always_accept"]
    fprs = [held[k].get("fpr", np.nan) for k in labels]
    tprs = [held[k].get("tpr", np.nan) for k in labels]
    x = np.arange(len(labels))
    axes[1].bar(x - 0.2, tprs, 0.4, label="TPR (pets kept)", color="#2f6f8c")
    axes[1].bar(x + 0.2, fprs, 0.4, label="FPR (non-pets wrongly accepted)", color=ENH_C)
    # "baseline_msp_breed" is the softmax score of the same model, not the frozen baseline.
    shown = {"baseline_msp_breed_places_subset_b": "MSP, same\nmodel\n(Places B)"}
    axes[1].set(xticks=x, xticklabels=[shown.get(l, l.replace("_", "\n")) for l in labels],
                ylim=(0, 1.05), title="Held-out open-set operating point")
    axes[1].tick_params(axis="x", labelsize=6)
    axes[1].legend(fontsize=7)
    _save(fig, "part1_ood.png")

    personal = data.get("personal_photos") or []
    if personal:
        fig, ax = plt.subplots(figsize=(7, 3))
        scores = [p["score"] for p in personal]
        colours = [ENH_C if p["rejected"] else "#2f6f8c" for p in personal]
        ax.bar(range(len(personal)), scores, color=colours)
        ax.axhline(data["selected"]["threshold"], color="black", ls="--", lw=1,
                   label="rejection threshold")
        ax.set(xticks=range(len(personal)),
               xticklabels=[p["file"].replace("content_", "").split(".")[0] for p in personal],
               ylabel=data["selected"]["score"], title="The 20 personal photos (qualitative)")
        ax.legend(fontsize=7)
        _save(fig, "part1_ood_personal.png")


# ----------------------------------------------------------------------
# Part 2
# ----------------------------------------------------------------------

def style_weight_figure() -> None:
    data = _load("style_baseline_grid.json")
    if not data:
        return
    runs = data["runs"]
    weights = sorted({r["style_weight"] for r in runs})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for key, ax, label in (("clip_content_sim", axes[0], "CLIP similarity to the photo"),
                           ("clip_style_sim", axes[1], "CLIP similarity to the painting")):
        if key not in runs[0]:
            continue
        for pair in sorted({(r["content"], r["style"]) for r in runs}):
            ys = [np.mean([r[key] for r in runs
                           if r["style_weight"] == w and r["content"] == pair[0]
                           and r["style"] == pair[1]]) for w in weights]
            ax.plot(weights, ys, marker="o", ms=3, lw=1, alpha=0.8,
                    label=pair[0].replace("dev_", ""))
        ax.set(xscale="log", xlabel="style weight", ylabel=label)
    axes[1].legend(fontsize=6, ncol=2)
    fig.suptitle("Part 2 — effect of the style weight on the development set", fontsize=9)
    _save(fig, "part2_style_weight.png")


def eval20_figures() -> None:
    data = _load("eval20_results.json")
    if not data:
        return
    summary = data["summary"]
    # Only the quality metrics: the objective's own terms and the timings are not
    # comparisons, and drawing them the same way would invite reading them as such.
    keys = [k for k, v in summary.items() if v.get("sign_test")]
    primary = {"clip_content_sim", "colour_emd_style"}
    cols = min(3, len(keys)) or 1
    nrows = (len(keys) + cols - 1) // cols
    fig, axes = plt.subplots(nrows, cols, figsize=(3.4 * cols, 3.1 * nrows), squeeze=False)
    for ax, key in zip(axes.ravel(), keys):
        row = summary[key]
        pairs = data["pairs"]
        b = [pr["baseline"][key] for pr in pairs]
        e = [pr["enhanced"][key] for pr in pairs]
        for bv, evv in zip(b, e):
            ax.plot([0, 1], [bv, evv], color="#bbbbbb", lw=0.8, zorder=1)
        ax.scatter([0] * len(b), b, s=14, color=BASE_C, zorder=2, label="baseline")
        ax.scatter([1] * len(e), e, s=14, color=ENH_C, zorder=2, label="enhanced")
        st = row["sign_test"]
        ax.set(xticks=[0, 1], xticklabels=["base", "enh"], xlim=(-0.3, 1.3))
        ax.set_title(f"{key}\n({row['better_when']} is better)", fontsize=8,
                     color=ENH_C if key in primary else "black",
                     fontweight="bold" if key in primary else "normal")
        ax.set_xlabel(f"better on {row['improved_on_n_images']}/{len(pairs)}, "
                      f"p={st['p_value']:.3f}", fontsize=7)
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
    fig.suptitle("Part 2 — paired comparison on the 20 personal photographs. "
                 "Bold titles are the two measures nominated in advance as primary.",
                 fontsize=9)
    _save(fig, "part2_eval20_metrics.png")

    counts = data["chosen_candidate_counts"]
    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    names = sorted(counts, key=lambda k: -counts[k])
    ax.bar(names, [counts[n] for n in names], color=ENH_C)
    ax.set(ylabel="images", title="Which candidate the search chose (20 images)")
    ax.tick_params(axis="x", rotation=30, labelsize=7)
    _save(fig, "part2_candidate_choices.png")


def screening_figure() -> None:
    """The two measured failures that forced the enhancement's redesign."""
    data = _load("enhance_tuning.json")
    screenval = _load("screening_validation.json")
    if not data:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))

    # Left: no cheap screening scheme picks the full run's winner.
    if screenval:
        schemes = screenval["schemes"]
        labels = [s.replace("_", "\n") for s in schemes]
        rho = [v["mean_spearman"] for v in schemes.values()]
        agree = [v["mean_top1_agreement"] for v in schemes.values()]
        x = np.arange(len(labels))
        axes[0].bar(x - 0.2, rho, 0.4, label="rank correlation with the full run",
                    color=BASE_C)
        axes[0].bar(x + 0.2, agree, 0.4, label="picks the same winner", color=ENH_C)
        axes[0].axhline(1 / 9, color="black", ls=":", lw=1, label="chance (1 of 9)")
        axes[0].set(xticks=x, xticklabels=labels, ylim=(0, 1.05),
                    title="Failure 1: screening does not predict the full run")
        axes[0].tick_params(axis="x", labelsize=6)
        axes[0].legend(fontsize=6.5, loc="upper right")

    # Right: with a relative content term the search picks one multiplier for every image.
    sel = data["lambda_selection"]
    lams = [float(k) for k in sel]
    distinct = [len(set(v["picks"])) for v in sel.values()]
    mults = [len({p.split("x")[1] for p in v["picks"]}) for v in sel.values()]
    axes[1].plot(lams, distinct, marker="o", color=BASE_C,
                 label="distinct candidates chosen across 6 pairs")
    axes[1].plot(lams, mults, marker="s", color=ENH_C,
                 label="distinct style-weight multipliers chosen")
    ref = (_load("human_candidate_picks.json") or {}).get("picks", {})
    if ref:  # R-03: the reference picks' own disclosure says who made them; the label does not
        n_ref = len({p.split("x")[1] for p in ref.values()})
        axes[1].axhline(n_ref, color="black", ls=":", lw=1,
                        label=f"reference picks ({n_ref} different multipliers)")
    axes[1].set(xlabel="λ in the relative-content objective", ylim=(0, 4),
                yticks=[0, 1, 2, 3, 4],
                title="Failure 2: a relative content term cannot adapt per image")
    axes[1].legend(fontsize=6.5)
    _save(fig, "part2_enhancement_failures.png")


def objective_tradeoff_figure() -> None:
    """The trade-off the final objective balances, on the development pairs."""
    data = _load("enhance_tuning.json")
    if not data:
        return
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    markers = ["o", "s", "^", "D", "v", "P"]
    for marker, pair in zip(markers, data["pairs"]):
        probs = [r["full_target_prob"] for r in pair["candidates"]]
        ssims = [r["ssim_content"] for r in pair["candidates"]]
        ax.scatter(ssims, probs, s=26, marker=marker, alpha=0.85,
                   label=pair["content"].replace("dev_", ""))
    ax.set(xlabel="SSIM against the content photograph (structure kept)",
           ylabel="p(target painting) from the style classifier",
           title="What the search trades off")
    ax.legend(fontsize=6.5, title="development pair", title_fontsize=6.5)
    _save(fig, "part2_objective_tradeoff.png")


# ----------------------------------------------------------------------
# Part 3
# ----------------------------------------------------------------------

def feature_b_figures() -> None:
    data = _load("feature_b_results.json")
    if not data:
        return
    cv = data["dev_cv"]
    final = data.get("heldout", {}).get("final_all_candidates", {})
    names = [n for n in ("baseline", "prompt_ensemble", "ensemble_tag_blend",
                         "fusion_ranker", "diagonal_head_512") if n in cv or n in final]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    x = np.arange(len(names))
    cv_vals = [cv.get(n, {}).get("ndcg_at_5", np.nan) for n in names]
    fin_vals = [final.get(n, {}).get("ndcg_at_5", np.nan) for n in names]
    folds = next(iter(cv.values())).get("cv_folds", 5)
    ax.bar(x - 0.2, cv_vals, 0.4, label=f"dev ({folds}-fold CV if trained, else dev mean)",
           color=BASE_C)
    ax.bar(x + 0.2, fin_vals, 0.4, label="held-out 'final' split", color=ENH_C)
    insample = data.get("grids", {}).get("diagonal_head_in_sample_vs_cv")
    if insample and "diagonal_head_512" in names:
        i = names.index("diagonal_head_512")
        ax.scatter([i - 0.2], [insample["in_sample_dev_ndcg_at_5"]], marker="*", s=120,
                   color="#d4a017", zorder=3,
                   label="diagonal head, in-sample dev fit (saved run)")
    ax.set(xticks=x, xticklabels=[n.replace("_", "\n") for n in names],
           ylabel="nDCG@5", ylim=(0, 1.05), title="Part 3 — Feature B, nDCG@5")
    ax.tick_params(axis="x", labelsize=7)
    ax.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))  # outside the bars
    _save(fig, "part3_feature_b.png")

    held = data.get("heldout", {})
    splits = [s for s in ("test", "final") if s in held]
    if splits:
        metrics = ["p_at_1", "p_at_5", "ndcg_at_5", "mrr", "ap"]
        fig, axes = plt.subplots(1, len(splits), figsize=(5 * len(splits), 3.2), squeeze=False)
        for ax, split in zip(axes[0], splits):
            b = [held[split]["baseline"][m] for m in metrics]
            e = [held[split]["improved"][m] for m in metrics]
            x = np.arange(len(metrics))
            ax.bar(x - 0.2, b, 0.4, label="raw CLIP", color=BASE_C)
            ax.bar(x + 0.2, e, 0.4, label="improved", color=ENH_C)
            ax.set(xticks=x, xticklabels=metrics, ylim=(0, 1.05),
                   title=f"'{split}' split (20 queries)")
            ax.tick_params(axis="x", rotation=25, labelsize=7)
            ax.legend(fontsize=7)
        fig.suptitle("Part 3 — held-out comparison", fontsize=9)
        _save(fig, "part3_heldout.png")


def dataset_figure() -> None:
    data = _load("pets_dataset_stats.json")
    if not data:
        return
    dist = data["class_distribution"]
    names = sorted(dist["train"], key=lambda n: -dist["train"][n])
    fig, ax = plt.subplots(figsize=(7, 5.5))
    bottom = np.zeros(len(names))
    for split, colour in (("train", "#2f6f8c"), ("val", "#7fa8bf"), ("test", ENH_C)):
        vals = np.array([dist[split][n] for n in names], dtype=float)
        ax.barh(range(len(names)), vals, left=bottom, color=colour, label=split)
        bottom += vals
    ax.set(yticks=range(len(names)), yticklabels=[n.replace("_", " ") for n in names],
           xlabel="images", title="Oxford-IIIT Pet — class distribution by split")
    ax.tick_params(axis="y", labelsize=6)
    ax.legend(fontsize=7)
    _save(fig, "part1_class_distribution.png")


def main() -> None:
    print("figures:")
    for fn in (dataset_figure, training_curves, test_comparison, optuna_figures,
               per_class_delta, ood_figures, style_weight_figure, screening_figure,
               objective_tradeoff_figure, eval20_figures, feature_b_figures):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            print(f"  !! {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"written to {FIG}")


if __name__ == "__main__":
    main()
