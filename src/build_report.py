"""Assemble the project report from the JSON results in reports/.

Produces
  reports/REPORT.md    the report in Markdown
  reports/REPORT.html  the same report, self-contained (figures embedded as
                       base64), which a browser can print straight to the PDF
                       the assignment asks for.

Most numbers are read from the JSON results; a few are written into the text of
src/build_report.py.
"""
from __future__ import annotations

import base64
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
MD = REPORTS / "REPORT.md"
HTML = REPORTS / "REPORT.html"


def load(name: str):
    path = REPORTS / name
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:  # noqa: BLE001
        return None


# "baseline" in this key means the plain softmax score on the same (hierarchical) model,
# not the frozen baseline of §1.2 (calibrate_ood.py), so it is shown as:
OOD_LABELS = {"baseline_msp_breed_places_subset_b": "MSP, same model (Places B)"}


def pct(v, digits: int = 1) -> str:
    return "n/a" if v is None else f"{float(v) * 100:.{digits}f}%"


def num(v, digits: int = 4) -> str:
    """Fixed-point normally, but scientific notation for values that would round to zero."""
    if v is None:
        return "n/a"
    value = float(v)
    if value != 0 and abs(value) < 10 ** -digits:
        return f"{value:.3g}"
    return f"{value:.{digits}f}"


def pow10(w) -> str:
    """A power of ten as 10 with a superscript exponent (1e6 -> 10⁶); other values as :g."""
    import math
    e = round(math.log10(float(w))) if float(w) > 0 else None
    if e is None or 10.0 ** e != float(w):
        return f"{float(w):g}"
    return "10" + str(e).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


def _search_patience():
    """Early-stopping patience of the Optuna trials. It is not saved in optuna_analyzer.json,
    so it is read from the TrainConfig(...) call in suggest() in src/tune_analyzer.py."""
    import ast
    tree = ast.parse((ROOT / "src" / "tune_analyzer.py").read_text())
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and fn.name == "suggest":
            for node in ast.walk(fn):
                for kw in getattr(node, "keywords", []):
                    if kw.arg == "patience" and isinstance(kw.value, ast.Constant):
                        return kw.value.value
    return None


class Doc:
    def __init__(self) -> None:
        self.parts: list[str] = []
        self.figures: list[str] = []

    def add(self, text: str = "") -> None:
        self.parts.append(text)

    def h(self, level: int, text: str) -> None:
        self.add(f"\n{'#' * level} {text}\n")

    def table(self, headers: list[str], rows: list[list[str]]) -> None:
        if not rows:
            self.add("_no data_")
            return
        self.add("| " + " | ".join(headers) + " |")
        self.add("|" + "|".join([" --- "] * len(headers)) + "|")
        for row in rows:
            self.add("| " + " | ".join(str(c) for c in row) + " |")
        self.add()

    def figure(self, filename: str, caption: str) -> None:
        if not (FIG / filename).is_file():
            return
        self.figures.append(filename)
        self.add(f"\n![{caption}](figures/{filename})")
        self.add(f"\n*{caption}*\n")

    def missing(self, what: str, how: str) -> None:
        self.add(f"> **Not produced yet:** {what}. Run `{how}`.\n")


# ======================================================================

def read_cover():
    """The team's names, optional IDs, Moodle group and submission date, from the untracked
    cover.json (see cover.example.json). None if the file is missing, unreadable or still has
    placeholders. An empty or missing "id" prints the name alone."""
    try:
        cover = json.loads((ROOT / "cover.json").read_text())
        members = cover["members"]
        fields = [cover["group"], cover["submitted"]] + [m["name"] for m in members]
        fields += [m["id"] for m in members if m.get("id")]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not members or any(not str(v).strip() or "<" in str(v) for v in fields):
        return None
    return cover


NUMBER_WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()


def number_word(n: int) -> str:
    return NUMBER_WORDS[n] if 0 <= n < len(NUMBER_WORDS) else str(n)


def sign_test_threshold(ev: dict) -> tuple[int, float]:
    """How many sign tests the 20-photo evaluation ran, and the 0.05 level corrected for all of
    them (Bonferroni: 0.05 divided by the number of tests)."""
    n_tests = sum(bool(v.get("sign_test")) for v in ev["summary"].values())
    return n_tests, 0.05 / n_tests


def eval20_effects(ev: dict) -> dict:
    """The three effects the introduction and §2.8 state, read from eval20_results.json."""
    n_tests, alpha = sign_test_threshold(ev)
    s = ev["summary"]
    out = {"n_pairs": len(ev["pairs"]), "n_tests": n_tests, "alpha": alpha,
           "factor": round(ev["compute"]["extra_cost_factor"])}
    for key, name in (("edge", "edge_iou_content"), ("content", "clip_content_sim"),
                      ("colour", "colour_emd_style")):
        p = s[name]["sign_test"]["p_value"]
        out[key] = {"better": s[name]["improved_on_n_images"], "p": p,
                    "corrected": "significant" if p < alpha else "not significant"}
    return out


def eval20_headline(ev) -> str:
    """The introduction's one-paragraph summary of the Part-2 result."""
    if not ev:
        return ("Its result on the held-out photographs is not produced yet "
                "(run `python -m src.run_eval20`).")
    e = eval20_effects(ev)
    n = e["n_pairs"]
    return (
        f"The enhancement is a **trade-off rather than an improvement**. On the {n} held-out "
        f"photographs it keeps slightly more of the photograph's edges (a secondary measure: "
        f"better on {e['edge']['better']} of {n}, p = {e['edge']['p']:.2f}, "
        f"{e['edge']['corrected']} after correcting for {number_word(e['n_tests'])} tests), "
        f"shows no change on the primary content measure (better on "
        f"{e['content']['better']} of {n}), and makes the colours "
        f"{'significantly ' if e['colour']['corrected'] == 'significant' else ''}less like the "
        f"painting's (better on only {e['colour']['better']} of {n}, "
        f"p = {e['colour']['p']:.4f}), at {number_word(e['factor'])} times the computation. "
        f"§2.8 proposes a cause in the objective's own construction."
    )


def part0(doc: Doc) -> None:
    doc.add(f"# AI Art Studio — Introduction to Deep Learning, final project\n")
    doc.add("Tel Aviv University · Introduction to Deep Learning, 2026–27 · Final project\n")
    cover = read_cover()
    if cover:
        doc.add(f"Team (Moodle group {cover['group']}): "
                + ", ".join(m["name"] + (f" ({m['id']})" if m.get("id") else "")
                            for m in cover["members"]) + "\n")
        doc.add(f"Submitted {cover['submitted']}\n")
    else:
        doc.missing("the team's names (cover.json)", "create cover.json")
    doc.add(f"*Built from the code on {date.today().isoformat()}*\n")
    doc.h(2, "What was built")
    env = load("eval20_results.json")
    doc.add(
        "Three models behind the AI Art Studio app, plugged into the assignment's "
        "unmodified Streamlit UI through the `ArtEngine` class:\n\n"
        "1. **Smart Subject Analyzer** — a 37-class cat and dog breed classifier on "
        "Oxford-IIIT Pet, compared as a frozen-backbone baseline against an "
        "Optuna-tuned fine-tuned model on the same held-out test set. The extension "
        "combines hierarchical classification (species → breed) with **open-set "
        "rejection**, so an uploaded photo that is not a pet is refused instead of "
        "being given a breed.\n"
        "2. **Generative Engine** — Gatys neural style transfer implemented from "
        "scratch with PyTorch forward hooks on VGG-19, a baseline chosen by visual "
        "inspection on a separate development set, and a classifier-guided "
        "enhancement that searches a fixed candidate set per image. "
        + eval20_headline(env) + "\n"
        "3. **Feature B, Semantic Curator** — CLIP text-to-painting retrieval over the "
        "20-painting gallery, with an improvement evaluated against raw CLIP on "
        "held-out queries.\n"
    )
    device = (env or {}).get("compute", {}).get("device")
    doc.add(
        "Everything was trained and evaluated on a single Apple Silicon laptop using "
        f"the PyTorch **MPS** backend{f' ({device})' if device else ''}; there was no "
        "CUDA GPU. MPS does not support float64, so all computation is float32. Only "
        "packages from the course environment were used, which is why the perceptual "
        "metrics in Part 2 are implemented directly rather than taken from "
        "`scikit-image` or `torchmetrics`.\n"
    )
    reuse_table(doc)


def gallery():
    """The 20 course paintings, from the starter kit's manifest (R-10)."""
    import re
    from collections import Counter
    paintings = json.loads((ROOT / "materials" / "styles" / "manifest.json").read_text())

    def surname(artist: str) -> str:
        words = artist.split()
        return " ".join(words[-2:]) if len(words) > 1 and words[-2] == "van" else words[-1]

    counts = Counter(surname(p["artist"]) for p in paintings)
    years = [int(y) for p in paintings for y in re.findall(r"\d{4}", p["date"])]
    names = [f"{a} ({n})" if n > 1 else a for a, n in counts.most_common()]
    by = ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0]
    return len(paintings), by, min(years), max(years)


def reuse_table(doc: Doc) -> None:
    """What we reused and what we built (R-10). One table; §2.1 and §3.1 point back to it."""
    n_paint = gallery()[0]
    fb = load("feature_b_results.json") or {}
    clip_name = fb.get("setup", {}).get("clip_model", "CLIP").split(" /")[0]
    n_queries = len(json.loads((ROOT / "eval" / "feature_b_queries.json").read_text())["queries"])
    doc.h(2, "What we reused and what we built")
    doc.table(
        ["part", "reused", "built and evaluated in this project"],
        [["1",
          "Oxford-IIIT Pet and its official test split (Parkhi et al., 2012); ResNet-18 "
          "(He et al., 2016) with ImageNet weights (Deng et al., 2009) from torchvision; "
          "Optuna (Akiba et al., 2019); Weights & Biases (Biewald, 2020); the MSP, max-logit "
          "and energy scores (Hendrycks & Gimpel, 2017; Hendrycks et al., 2022; Liu et al., "
          "2020); Places365 (Zhou et al., 2018) and Flowers102 (Nilsback & Zisserman, 2008) "
          "images as non-pet sets",
          "the splits with duplicate grouping, the frozen baseline, fine-tuning and its Optuna "
          "search, the species head, the choice of open-set score and its threshold"],
         ["2",
          "Gatys et al.'s method (Gatys, Ecker & Bethge, 2016); VGG-19 (Simonyan & Zisserman, "
          f"2015) with ImageNet weights from torchvision; the {n_paint} course paintings (Art "
          "Institute of Chicago open access, CC0); Places365 validation photos for the "
          "development set; ResNet-18 ImageNet weights and the Part 1 model class for the "
          "style classifier",
          "the hook-based style transfer, the baseline tuning, the "
          f"{n_paint + 1}-way style classifier, the candidate search and its objective, the "
          "evaluation"],
         ["3",
          f"CLIP `{clip_name}` with OpenAI weights (Radford et al., 2021), through `open_clip` "
          f"(Ilharco et al., 2021), not fine-tuned; the same {n_paint} paintings; the "
          "gallery's titles, artists and tags (course manifest, unchanged)",
          f"the {n_queries} queries and relevance grades, the prompt ensemble, the tag blend, "
          "the trained rankers, the evaluation"],
         ["App",
          "the course's `app.py` (unmodified) and the `ArtEngine` method contracts",
          "`student/engine.py`"]])
    doc.add(
        "AI tools were used during the project, as the course allows; all numbers in this "
        "report come from the code and saved results in this repository.\n"
    )


def species_scores_between(ood: dict) -> bool:
    """True if both species-based rejection scores beat softmax (msp_breed) on the selection
    AUROC but lose to max-logit, and the shipped score uses the breed head only."""
    sel = ood.get("selection", {})
    sp = [sel[k]["auroc_val_vs_calib"] for k in ("msp_species", "hierarchy_prod") if k in sel]
    return (len(sp) == 2 and "msp_breed" in sel and "maxlogit_breed" in sel
            and all(sel["msp_breed"]["auroc_val_vs_calib"] < a
                    < sel["maxlogit_breed"]["auroc_val_vs_calib"] for a in sp)
            and ood.get("selected", {}).get("score", "").endswith("_breed"))


def part1(doc: Doc) -> None:
    doc.h(2, "Part 1 — Smart Subject Analyzer")
    stats = load("pets_dataset_stats.json")
    base = load("analyzer_baseline_result.json")
    fine = load("analyzer_finetune_result.json")
    final = load("analyzer_final_result.json")
    optuna = load("optuna_analyzer.json")
    analysis = load("part1_analysis.json")
    ood = load("ood_calibration.json")

    doc.h(3, "1.1 Dataset, splits and transforms")
    if not stats:
        doc.missing("the dataset record", "python -m src.data_pets")
    else:
        meta = stats["meta"]
        doc.add(f"**Source.** {meta['source']}  \n**Licence.** {meta['licence']}\n")
        tr = stats["splits"]["train"]
        doc.add(
            "The dataset was chosen because it is fine-grained enough to leave real "
            f"room for fine-tuning — {tr['n_classes']} visually similar cat and dog breeds "
            f"with about {tr['n_images'] / tr['n_classes']:.0f} training images each — and "
            "because torchvision exposes both a breed "
            "label and a species label for every image, so the two levels of the "
            "hierarchy come from **one** source. That matters: if each level came from "
            "a different dataset, a classifier could score well by recognising which "
            "dataset an image came from rather than what is in it.\n"
        )
        doc.table(
            ["split", "images", "classes", "cats", "dogs", "min / max per class"],
            [[s, d["n_images"], d["n_classes"], d["species"]["cat"], d["species"]["dog"],
              f"{d['min_class']} / {d['max_class']}"]
             for s, d in stats["splits"].items()],
        )
        dd = meta["dedup"]
        dup = load("duplicates_check.json")  # written by src/check_duplicates.py
        tvd = dup["trainval"] if dup else {}
        doc.add(
            f"**Keeping related images together.** The assignment requires duplicates and "
            f"related versions of the same image to stay in one split. Rather than assume "
            f"the dataset has none, every training/validation image was fingerprinted with "
            f"an 8×8 difference hash. Pairs within a Hamming distance of 4 that share at "
            f"least one 16-bit block of the hash (blocks shared by more than 400 images are "
            f"skipped{', but none was that large' if tvd.get('buckets_over_400_skipped') == 0 else ''}) "
            f"were merged into groups with union-find. That found "
            f"**{dd['groups_with_more_than_one_image']} groups "
            f"covering {dd['images_in_multi_image_groups']} images**. "
            + (f"The block shortcut compares every pair up to distance 3 but can miss pairs at "
               f"exactly distance 4. An all-pairs check over all {dup['images']['total']:,} "
               f"images (`src/check_duplicates.py`) found that it missed "
               f"{tvd['pairs_missed_by_block_shortcut'] or 'none'} of the "
               f"{tvd['all_pairs']['pairs']} near-duplicate pairs inside trainval. "
               if dup else "") +
            f"Splitting is then done "
            f"over groups, never over individual images, so no near-duplicate pair straddles "
            f"the train/validation boundary. The official `test` split is left exactly as "
            f"published. It is never used for training or tuning. It is scored only after a "
            f"model and its settings are fixed: once per saved model, and by the open-set "
            f"calibration script for §1.5.\n"
        )
        if dup:
            tt, acc = dup["trainval_test"], dup["test_accuracy_without_duplicates"]
            dist = [f"{n} with identical hashes" if d == "0" else f"{n} at distance {d}"
                    for d, n in tt["test_images_by_smallest_distance"].items() if n]
            models = (("analyzer_baseline", "baseline"), ("analyzer_finetune", "fine-tuned"),
                      ("analyzer_final", "hierarchical"))
            moves = [f"{pct(acc[m]['all'], 2)} to {pct(acc[m]['without_duplicates'], 2)} ({label})"
                     for m, label in models]
            order = [sorted((m for m, _ in models), key=lambda m: acc[m][k])
                     for k in ("all", "without_duplicates")]
            n_ok = {acc[m]["correct_on_duplicates"] for m, _ in models}
            right = (f"(each model gets {n_ok.pop()} of the {acc['n_removed']} right) "
                     if len(n_ok) == 1 else "")
            doc.add(
                f"The split code never compared the test split with trainval. The same "
                f"all-pairs check finds **{tt['test_images_with_copy_in_trainval']} test images "
                f"with a near-identical copy in trainval** ({', '.join(dist)}). Removing them "
                f"{right}changes test accuracy from {moves[0]}, {moves[1]} and {moves[2]}"
                + (", so the order of the models does not change" if order[0] == order[1] else "")
                + ". We did not re-split, because that would mean retraining.\n"
            )
        else:
            doc.add("The official test split was not part of this duplicate check.\n")
        # The transforms are train_transform / eval_transform in src/data_pets.py;
        # which strength each model used is read from its saved config.
        aug = {k: (d or {}).get("config", {}).get("aug", "?")
               for k, d in (("base", base), ("fine", fine), ("final", final))}
        size = (fine or {}).get("config", {}).get("image_size", 224)
        chosen = (optuna or {}).get("best_params", {}).get("aug", aug["fine"])
        doc.add(
            f"**Transforms.** Training, both strengths: random resized crop to {size} px "
            f"(scale 0.65–1.0) and horizontal flip, then ImageNet normalisation. The "
            f"'standard' strength adds colour jitter (0.25, 0.25, 0.25, 0.04), ±12° rotation "
            f"and random erasing (p = 0.25). The frozen baseline used '{aug['base']}'. "
            f"Optuna searched the strength and chose '{chosen}'"
            + (" (crop and flip only)" if chosen == "light" else "")
            + (", and both fine-tuned models use it" if aug["fine"] == aug["final"] == chosen
               else f"; the flat fine-tuned model used '{aug['fine']}' and the hierarchical "
                    f"one '{aug['final']}'")
            + f". Evaluation: resize the short side to {int(size * 1.14)} px ({size} × 1.14), "
            f"centre crop {size} px, ImageNet normalisation.\n"
        )
        doc.figure("part1_class_distribution.png",
                   "Class distribution of Oxford-IIIT Pet across the three splits.")

    doc.h(3, "1.2 Baseline and fine-tuned model")
    doc.add(
        "Both models share a ResNet-18 backbone (He et al., 2016) pretrained on ImageNet "
        "(Deng et al., 2009).\n\n"
        "* **Baseline** — the backbone is completely frozen and only the classification "
        "head is trained. One detail decides whether the comparison means anything: a frozen "
        "backbone's BatchNorm layers are kept in `eval` mode, so their running statistics "
        "cannot keep adapting to the pet images. Without that, the \"frozen\" baseline "
        "quietly keeps learning and the comparison is not a comparison.\n"
        "* **Fine-tuned** — the last residual stage (or the last two, which Optuna chose "
        "between) is unfrozen and trained together with the head, with a lower learning "
        "rate for the backbone than for the head.\n"
    )
    if base and fine and final:
        # How each model was trained, read from the config saved with its result.
        cb, cf, ch = base["config"], fine["config"], final["config"]
        doc.add(
            f"**How the models were trained.** All three use cross-entropy, AdamW, "
            f"{cf['warmup_epochs']} warm-up epoch then a {cf['scheduler']} learning-rate "
            f"schedule, and keep the epoch with the best validation accuracy (early stopping). "
            f"The two retrained fine-tuned models ran up to {cf['epochs']} epochs with "
            f"patience {cf['patience']}"
            + (f", longer than the {optuna['epochs_per_trial']}-epoch search trials"
               if optuna else "")
            + f". The hierarchical model reuses the flat model's best settings and adds a "
            f"species cross-entropy term with weight {ch['species_loss_weight']:g}; it was "
            f"not tuned separately.\n"
        )
        stages = {0: "head only", 1: "layer4 + head", 2: "layer3–4 + head"}
        sig = lambda x: f"{x:.3g}"  # noqa: E731
        settings = [
            ("trained part", lambda c: stages.get(c["unfreeze"], f"{c['unfreeze']} stages + head")
             .replace("head", "both heads" if c["hierarchical"] else "head")),
            ("head", lambda c: "dropout + linear" if not c["head_hidden"]
             else f"dropout + {c['head_hidden']}-unit hidden layer + linear"),
            ("epochs (max) / patience", lambda c: f"{c['epochs']} / {c['patience']}"),
            ("head lr / backbone lr", lambda c: f"{sig(c['head_lr'])} / "
             + (sig(c["backbone_lr"]) if c["unfreeze"] else "— (frozen)")),
            ("batch size", lambda c: c["batch_size"]),
            ("weight decay", lambda c: sig(c["weight_decay"])),
            ("dropout", lambda c: sig(c["dropout"])),
            ("label smoothing", lambda c: f"{c['label_smoothing']:g}"),
            ("augmentation", lambda c: c["aug"]),
            ("loss", lambda c: "breed CE" + (f" + {c['species_loss_weight']:g} × species CE"
                                             if c["hierarchical"] else "")),
        ]
        doc.table(["setting", "frozen baseline", "fine-tuned, flat", "fine-tuned + hierarchy"],
                  [[name] + [fn(c) for c in (cb, cf, ch)] for name, fn in settings])
    rows = []
    for label, data in (("frozen backbone (baseline)", base),
                        ("fine-tuned, flat 37-way", fine),
                        ("fine-tuned + hierarchy (app model, extension)", final)):
        if not data:
            continue
        best, test = data.get("best", {}), data.get("test", {})
        rows.append([label, pct(best.get("val_breed_acc")), pct(test.get("breed_acc")),
                     pct(test.get("breed_macro_f1")), pct(test.get("breed_top5")),
                     f"{data.get('minutes', 0):.1f} min"])
    doc.table(["model", "val top-1", "test top-1", "test macro-F1", "test top-5", "train time"],
              rows)
    if not rows:
        doc.missing("the Part-1 training runs",
                    "python -m src.train_analyzer --preset baseline --save-as analyzer_baseline")
    doc.add(
        "**Weights & Biases.** The training code logs each run's full configuration and its "
        "per-epoch training and validation metrics to the W&B project "
        "`ai-art-studio-analyzer` (`wandb.init` in `src/train_analyzer.py` and "
        "`src/style_classifier.py`): the frozen baseline, each Optuna trial, both retrained "
        "finalists and the Part-2 style classifier. It runs either logged in or with "
        "`WANDB_MODE=offline`. The run folders are not part of this repository. The curves "
        "below are re-plotted from the per-epoch history saved in each model's result file "
        "in `reports/`, so this report does not depend on the W&B dashboard.\n"
    )
    doc.figure("part1_training_curves.png",
               "Training and validation curves for every Part-1 model: dashed lines are "
               "training, solid are validation. Re-plotted from the per-epoch history in "
               "the saved result files.")
    doc.figure("part1_test_comparison.png",
               "The graded comparison: all models on the same held-out test set of 3669 images.")

    if base and fine and final:
        n_val = ((stats or {}).get("splits", {}).get("val") or {}).get("n_images")
        gap_val = fine["best"]["val_breed_acc"] - final["best"]["val_breed_acc"]
        doc.add(
            f"**Which model is \"the\" fine-tuned model.** The assignment says to select the "
            f"final configuration on validation and then compare it with the baseline on the "
            f"test set. Validation prefers the flat 37-way fine-tuned model "
            + (f"by {round(gap_val * n_val)} of {n_val} images " if n_val else "")
            + f"({pct(fine['best']['val_breed_acc'])} vs {pct(final['best']['val_breed_acc'])}); "
            f"we followed the rule and use the flat model in the graded comparison. The "
            f"hierarchical model is the extension and is reported in §1.5. The app loads it; "
            f"it adds the species level to the app's answer. It costs "
            f"{(fine['test']['breed_acc'] - final['test']['breed_acc']) * 100:.2f} points of "
            f"test breed accuracy against the flat model.\n"
        )

    if analysis:
        er = analysis["error_reduction"]
        mc = analysis["mcnemar"]
        models = analysis.get("models", {})
        b_name = models.get("baseline", "analyzer_baseline")
        f_name = models.get("finetuned", "analyzer_finetune")
        doc.h(3, "1.3 Is the improvement real, and where does it come from?")
        doc.add(
            f"The headline gap is {pct(analysis['accuracy'].get(b_name))} → "
            f"{pct(analysis['accuracy'].get(f_name))} top-1, which sounds small. "
            f"Stated as error rather than accuracy it is less modest: {er['statement']}.\n"
        )
        doc.add(
            f"Because both models were evaluated on the *same* images, the right test is "
            f"McNemar's on the paired predictions, not a two-proportion test. Of the "
            f"{mc['discordant_pairs']} images where exactly one of the two models is right, "
            f"the fine-tuned "
            f"model is right on **{mc['only_finetuned_correct']}** and the baseline on "
            f"**{mc['only_baseline_correct']}** (exact two-sided p = "
            f"{mc['p_value_exact']:.3g}).\n"
        )
        doc.add(
            "The per-class picture matters more than the average. Fine-tuning is not "
            "uniformly better: it wins on the classes the frozen features handle worst and "
            "loses a little on a few it already handled well.\n"
        )
        overlap = analysis.get("imagenet_overlap", {})
        groups = overlap.get("groups", {})
        if groups:
            doc.add(
                "\n**Why the headline gap is modest.** "
                "A frozen ImageNet backbone is unusually strong on this task for a reason "
                "worth confronting rather than hiding: ImageNet-1k itself contains many cat "
                "and dog breeds. Of the 37 Oxford-IIIT Pet breeds, "
                f"**{overlap['mapping_check']['n_with_imagenet_class']} have their own "
                f"ImageNet-1k class** and "
                f"{overlap['mapping_check']['n_without']} do not. Splitting the test set "
                "along that line separates \"the features were already built for this\" from "
                "\"the model had to learn something new\":\n"
            )
            doc.table(
                ["test subset", "breeds", "images", "baseline", "fine-tuned", "Δ",
                 "errors removed", "McNemar p"],
                [[k.replace("_", " "), v["n_breeds"], v["n_images"], pct(v["baseline_acc"]),
                  pct(v["finetuned_acc"]), f"{v['delta'] * 100:+.1f} pt",
                  pct(v.get("relative_error_reduction"), 0),
                  f"{v['mcnemar']['p_value_exact']:.3g}"]
                 for k, v in groups.items()],
            )
            has_in = groups.get("has_imagenet_class", {})
            no_in = groups.get("no_imagenet_class", {})
            if has_in and no_in:
                # Net extra correct test images = only-fine-tuned-right minus only-baseline-right.
                def net(g):
                    return g["mcnemar"]["only_finetuned_correct"] - g["mcnemar"]["only_baseline_correct"]
                n_no, n_all = net(no_in), net(has_in) + net(no_in)
                top5 = analysis.get("largest_gains", [])[:5]
                top5_in = sum(1 for r in top5 if r["has_imagenet_class"])
                # The two judgement calls in the typed mapping, and what moving them does.
                mapping = overlap.get("mapping", {})
                calls = [b for b, c in mapping.items()
                         if c in ("American Staffordshire terrier", "Egyptian cat")]
                n_moved = round(sum(r["delta"] * r["n"] for r in analysis["per_class"]
                                    if r["breed"].replace(" ", "_") in calls))
                n_no_alt = n_no + n_moved
                calls_txt = ", ".join(f"{b.replace('_', ' ')} → '{mapping[b]}'" for b in calls)
                doc.add(
                    f"That is the explanation. Where ImageNet-1k already has the breed as a "
                    f"class, fine-tuning changes nothing that survives a significance test "
                    f"({has_in['delta'] * 100:+.1f} pt, p = "
                    f"{has_in['mcnemar']['p_value_exact']:.3g}) — the frozen features were "
                    f"already built for that job. Where it does not, fine-tuning gains "
                    f"{no_in['delta'] * 100:+.1f} pt (p = "
                    f"{no_in['mcnemar']['p_value_exact']:.3g}). Most of the benefit comes "
                    f"from the breeds the pretrained network had never been asked to "
                    f"separate: {n_no} of the {n_all} net extra correct test images "
                    f"({pct(n_no / n_all, 0)}), although {top5_in} of the {len(top5)} largest "
                    f"per-class gains are ImageNet breeds. This split rests on our own "
                    f"breed-to-class mapping with {len(calls)} judgement calls ({calls_txt}). "
                    f"Counting those as 'no class' would put "
                    + (f"all {n_all}" if n_no_alt == n_all else f"{n_no_alt} of the {n_all}")
                    + f" in the no-class group. {pct(has_in['n_images'] / analysis['test_set_size'], 0)} "
                    f"of the test set ({has_in['n_images']} of {analysis['test_set_size']} "
                    f"images) is made of breeds ImageNet already has, which is why the "
                    f"average gain is modest.\n"
                )
        gains = analysis.get("largest_gains", [])[:5]
        losses = analysis.get("largest_losses", [])[:5]
        if gains:
            doc.table(["breed", "baseline", "fine-tuned", "Δ", "in ImageNet-1k?"],
                      [[r["breed"].replace("_", " "), pct(r["baseline_acc"]),
                        pct(r["finetuned_acc"]), f"{r['delta'] * 100:+.1f} pt",
                        "yes" if r["has_imagenet_class"] else "no"]
                       for r in gains + losses])
        doc.figure("part1_per_class_delta.png",
                   "Per-class accuracy change from freezing to fine-tuning. Fine-tuning is "
                   "not uniformly better — the classes it hurts are part of the result.")
        doc.figure("part1_confusion_crops.png",
                   "The breeds the frozen baseline confuses most, before and after "
                   "fine-tuning.")
        conf = analysis.get("top_confusions", [])[:8]
        if conf:
            doc.table(["true breed", "predicted as", "baseline errors", "fine-tuned errors"],
                      [[c["true"].replace("_", " "), c["predicted"].replace("_", " "),
                        c["baseline_count"], c["finetuned_count"]] for c in conf])
        if optuna and base and fine:
            bc, fc = base["config"], fine["config"]
            by_aug: dict = {}
            for t in optuna["trials"]:
                if t["state"] == "COMPLETE":
                    by_aug.setdefault(t["params"]["aug"], []).append(t)
            fa, ba = fc["aug"], bc["aug"]
            if fa != ba and fa in by_aug and ba in by_aug:
                mf, mb = (sum(t["value"] for t in by_aug[a]) / len(by_aug[a]) for a in (fa, ba))
                # are the two groups matched? (which trials, and their label smoothing)
                startup = optuna["pruner"].partition("n_startup_trials=")[2].split(",")[0]
                first = (sorted(t["number"] for t in by_aug[ba]) == list(range(len(by_aug[ba])))
                         and startup.isdigit() and len(by_aug[ba]) <= int(startup))  # never pruned
                ls_b = {t["params"]["label_smoothing"] for t in by_aug[ba]}
                unmatched = (
                    f" The two groups are not matched: the {len(by_aug[ba])} {ba} trials are the "
                    f"search's first {len(by_aug[ba])} (random, never pruned), and all used label "
                    f"smoothing {ls_b.pop()}, so this is a hint, not a controlled comparison."
                    if first and len(ls_b) == 1 else "")

                def smooth(c):
                    return (f"label smoothing {c['label_smoothing']}" if c["label_smoothing"]
                            else "no label smoothing")
                stages = {1: "layer4", 2: "layer3 and layer4"}.get(fc["unfreeze"], "the backbone")
                doc.add(
                    f"**Limitation.** The baseline used fixed settings ({ba} augmentation, "
                    f"{smooth(bc)}), while the fine-tuned model's settings were chosen by "
                    f"{optuna['n_trials']} Optuna trials and use {fa} augmentation and "
                    f"{smooth(fc)}. In the search, the completed trials with {fa} augmentation "
                    f"averaged {(mf - mb) * 100:.1f} points higher validation accuracy than the "
                    f"completed ones with {ba} augmentation ({pct(mf, 2)} against {pct(mb, 2)}; "
                    f"{len(by_aug[fa])} and {len(by_aug[ba])} trials).{unmatched} So part of the "
                    f"measured gain may come from these settings rather than from unfreezing "
                    f"{stages}. A baseline trained with the same augmentation and label smoothing "
                    f"would separate the two. "
                    f"We did not run it.\n"
                )

    doc.h(3, "1.4 Optuna search")
    if not optuna:
        doc.missing("the Optuna study", "python -m src.tune_analyzer --trials 30")
    else:
        # Count by state: the JSON's n_completed also counts pruned trials (they keep a value).
        states = [t["state"] for t in optuna["trials"]]
        patience = _search_patience()
        doc.add(
            f"**Objective.** {optuna['objective']}  \n"
            f"**Sampler.** {optuna['sampler']}  \n**Pruner.** {optuna['pruner']}  \n"
            f"**Budget.** {optuna['n_trials']} trials of at most {optuna['epochs_per_trial']} "
            f"epochs"
            + (f", with early stopping after {patience} epochs without improvement"
               if patience else "")
            + f". {states.count('COMPLETE')} completed and {states.count('PRUNED')} were "
            f"stopped by the median pruner.\n"
        )
        doc.table(["hyperparameter", "search range", "selected"],
                  [[k, v, (lambda x: f"{x:.3g}" if isinstance(x, float) else x)(
                      optuna["best_params"].get(k, "—"))]
                   for k, v in optuna["search_space"].items()])
        doc.add(f"Best validation top-1 during the search: **{pct(optuna['best_value'])}**. "
                "The final configuration was selected on validation only; the test set was "
                "not consulted at any point in the search.\n")
        doc.figure("part1_optuna.png", "Optuna search history and the effect of the head "
                                       "learning rate.")

    doc.h(3, "1.5 Extension — hierarchical classification with open-set rejection")
    doc.add(
        "The menu offers hierarchical classification, and the dataset supplies the "
        "hierarchy for free, but measuring it alone would have been uninformative: the "
        "species level is already solved. The species implied by the predicted breed is "
        f"already correct on {pct((fine or {}).get('best', {}).get('val_species_acc_from_breed'))} "
        "of validation images, so a species head has almost nothing left "
        "to win. Rather than present a table of non-results, the extension was combined "
        "with the problem the app actually has.\n\n"
        "The app accepts any photograph. A closed-set classifier must answer "
        "\"Abyssinian\" to a picture of a waterfall, because it has no way to say "
        "\"none of my 37 classes\". The extension therefore adds a third decision above "
        "the hierarchy:\n\n"
        "> **not a pet** → **which species** → **which breed**\n"
    )
    if final:
        doc.add(
            f"**How the hierarchical model is built.** It shares the backbone and adds a "
            f"second linear head for cat/dog, trained jointly with loss = breed CE + "
            f"{final['config']['species_loss_weight']:g} × species CE.\n"
        )
    hier = load("part1_analysis_hierarchical.json")
    if hier:
        er = hier["error_reduction"]
        mc = hier["mcnemar"]
        gap_test = fine["test"]["breed_acc"] - final["test"]["breed_acc"] if fine and final else None
        doc.add(
            f"**The hierarchical model itself.** On the same test set it reaches "
            f"{pct(hier['accuracy'].get('analyzer_final'))} breed top-1 against the "
            f"baseline's {pct(hier['accuracy'].get('analyzer_baseline'))} "
            f"({er['relative_error_reduction'] * 100:.0f}% of the errors removed, McNemar "
            f"p = {mc['p_value_exact']:.3g}), a little below the flat fine-tuned model"
            + (f" ({gap_test * 100:.2f} points, about {round(gap_test * hier['test_set_size'])} "
               f"test images; one run of each, so we cannot say whether the species loss "
               f"causes the gap)" if gap_test is not None else "")
            + ". What it adds is the species level in the app's answer. The rejection rule "
            "does not use it (see below).\n"
        )
    if hier and "hierarchy" in hier:
        h = hier["hierarchy"]
        doc.table(["quantity", "value"],
                  [["species accuracy, explicit head", pct(h["species_acc_explicit_head"])],
                   ["species accuracy, implied by the predicted breed",
                    pct(h["species_acc_implied_by_breed"])],
                   ["agreement between the two", pct(h["consistency_head_vs_breed"])],
                   ["breed accuracy when the species head is right",
                    pct(h["breed_acc_when_species_head_correct"])],
                   ["breed accuracy when the species head is wrong ("
                    f"{round((1 - h['species_acc_explicit_head']) * hier['test_set_size'])} images)",
                    pct(h["breed_acc_when_species_head_wrong"])]])
        doc.add(
            "The explicit species head barely differs from simply mapping the predicted "
            "breed to its parent, which is the finding: on this dataset the second "
            "head does not earn its place as a *classifier*."
            + (" We also tested it as a second opinion for rejection. The two scores that use "
               "it beat the softmax score but not max-logit, so the shipped rule uses the breed "
               "head only.\n" if ood and species_scores_between(ood) else "\n")
        )
    if not ood:
        doc.missing("the open-set calibration", "python -m src.calibrate_ood")
    else:
        proto = ood["protocol"]
        doc.add(
            f"**Protocol.** In-distribution: {proto['in_distribution_selection']} for "
            f"choosing, {proto['in_distribution_heldout']} for reporting. "
            f"Out-of-distribution: {proto['ood_calibration']} for choosing, "
            f"{proto['ood_heldout']} for reporting. The threshold is set so that "
            f"{pct(proto['target_tpr'], 0)} of *validation* pet photos are accepted. "
            f"{proto['note']}. The non-pet images come from Places365 (Zhou et al., 2018) "
            f"and Flowers102 (Nilsback & Zisserman, 2008).\n"
        )
        doc.add(
            "The threshold file `ood.json` changed after the Part 2 evaluation (between the "
            "last two freeze records). The current file takes an actual validation score as "
            "the threshold (`method=\"lower\"`). The regeneration also re-scored the 20 "
            "personal photos; the script scores them only after the score and threshold are "
            "fixed.\n"
        )
        doc.add(
            "*Why these five scores, and why the softmax one is the weakest.* A softmax "
            "throws away the overall magnitude of the logits: it is invariant to adding a "
            "constant to all of them and, more importantly, a confidently-wrong input can "
            "produce one large logit relative to the others and so a high maximum "
            "probability (the maximum softmax probability, MSP; Hendrycks & Gimpel, 2017). "
            "The quantity that actually distinguishes \"this looks like "
            "something I was trained on\" is the *size* of the evidence, not its "
            "distribution across classes. Max-logit (Hendrycks et al., 2022) keeps that "
            "magnitude directly; the negative energy `logsumexp(logits)` keeps it in a "
            "smoother form: it is the log of the unnormalised density a softmax classifier "
            "implicitly assigns to the input, so up to a constant (the log normaliser) it "
            "ranks inputs by that density (Liu et al., 2020). That is why it is a principled "
            "out-of-distribution score rather than a heuristic. The two hierarchy-based "
            "scores are included because the species head gives a second, coarser opinion: "
            "if an image is not even confidently a cat or a dog, the breed prediction "
            "deserves less trust.\n"
        )
        doc.table(["rejection score", "AUROC (selection)", "threshold", "TPR", "FPR"],
                  [[k, num(v["auroc_val_vs_calib"]), num(v["threshold_at_95tpr"]),
                    pct(v["calib_tpr"]), pct(v["calib_fpr"])]
                   for k, v in ood["selection"].items()])
        doc.add(f"**Selected:** `{ood['selected']['score']}` at threshold "
                f"{num(ood['selected']['threshold'])}.\n")
        sel = ood["selection"]
        chosen = sel[ood["selected"]["score"]]
        low = min(sel, key=lambda k: sel[k]["calib_fpr"])
        doc.add(
            "The rule picks the score with the highest AUROC on the selection data (validation "
            "pets against Places365 subset A), so it uses no held-out data."
            + (f" `{low}` would have given a lower false-accept rate on the calibration data "
               f"at this operating point ({pct(sel[low]['calib_fpr'])} against "
               f"{pct(chosen['calib_fpr'])}), but a slightly lower AUROC."
               if low != ood["selected"]["score"] else "") + "\n"
        )
        held = {k: v for k, v in ood["heldout"].items() if k != "always_accept"}
        doc.table(["held-out evaluation", "AUROC", "TPR (pets kept)",
                   "FPR (non-pets accepted)"],
                  [[OOD_LABELS.get(k, k.replace("_", " ")), num(v.get("auroc")), pct(v.get("tpr")),
                    pct(v.get("fpr"))] for k, v in held.items()])
        test_tpr = ood["heldout"]["places_subset_b"]["tpr"]
        n_test = stats["splits"]["test"]["n_images"] if stats else None
        doc.add(
            f"On the test split the same threshold keeps only {pct(test_tpr)} of pet photos"
            + (f" ({round((1 - test_tpr) * n_test)} of {n_test} refused)" if n_test else "")
            + f", below the {pct(proto['target_tpr'], 0)} target. This is probably because the "
            f"validation split also picked the epoch and the model, so its pets look slightly "
            f"more confident than unseen ones, and a threshold set there is a little too "
            f"strict. This is the extension's main cost.\n"
        )
        doc.add(
            "`always_accept`, the behaviour of an ordinary closed-set classifier, is the "
            "baseline: it keeps 100% of pets and also accepts 100% of non-pets, so its "
            "AUROC is 0.5 by construction and it is not listed in the table above. "
            "Flowers102 is reported separately on purpose — it is a source the threshold "
            "was never calibrated against, so it is the real generalisation claim. Both "
            "held-out sources are far from pets (scenes and flowers). Apart from the parrot "
            "photos among the personal photos below, which are checked only qualitatively, we "
            "did not test other animals, which are probably the most likely false accepts in "
            "practice.\n"
        )
        doc.figure("part1_ood.png", "Open-set rejection: the five scores compared, and the "
                                    "held-out operating point.")
        personal = ood.get("personal_photos") or []
        if personal:
            n_rej = sum(1 for p in personal if p["rejected"])
            accepted = [p for p in personal if not p["rejected"]]
            ranked = sorted(personal, key=lambda p: -p["score"])
            thr = ood["selected"]["threshold"]
            doc.add(
                f"Finally, a qualitative check that never influenced any choice: the 20 "
                f"personal photos used for Part 2. **{n_rej} of {len(personal)}** are "
                f"rejected as not-a-pet. The set contains landscapes, buildings, people, a "
                f"still life and three photographs of a parrot, none of which is one of the "
                f"37 breeds, so most of those rejections are correct. The two interesting "
                f"cases are the two photographs that do contain a cat or a dog:\n"
            )
            doc.table(["photo", "what it shows", "score", "threshold", "outcome"],
                      [[r["file"], desc, num(r["score"], 3), num(thr, 3),
                        "rejected" if r["rejected"] else "accepted"]
                       for r, desc in ((ranked[0], "a small dog filling the frame"),
                                       (ranked[1], "a person holding a cat, the cat "
                                                   "partly behind a cushion"))])
            doc.add(
                f"The dog is accepted and classified; the cat is rejected, missing the "
                f"threshold by {thr - ranked[1]['score']:.3f}. That is the one real error on "
                f"this set, and it is the expected kind: the photograph is dominated by a "
                f"person, with the animal small and partly occluded, which is exactly the "
                f"regime a classifier trained on Oxford-IIIT Pet's centred animal portraits "
                f"has not seen. It also illustrates the cost of the operating point — "
                f"choosing a threshold that keeps {pct(proto['target_tpr'], 0)} of validation pet "
                f"photographs ({pct(ood['heldout']['places_subset_b']['tpr'])} on test) necessarily "
                f"rejects some cluttered ones.\n"
            )
            doc.figure("part1_ood_personal.png",
                       "The rejection score on the 20 personal photos against the "
                       "validation-calibrated threshold (qualitative only).")


def part2(doc: Doc) -> None:
    doc.h(2, "Part 2 — Generative Engine")
    grid = load("style_baseline_grid.json")
    optcmp = load("optimizer_comparison.json")
    clf = load("style_classifier.json")
    tuning = load("enhance_tuning.json")
    ev = load("eval20_results.json")
    policy_file = ROOT / "student" / "checkpoints" / "style_policy.json"
    policy = json.loads(policy_file.read_text()) if policy_file.is_file() else None

    doc.h(3, "2.1 Implementation")
    doc.add(
        "What Part 2 reused and what it built is listed in \"What we reused and what we "
        "built\" at the start of the report.\n\n"
        "Gatys, Ecker and Bethge's method (Gatys, Ecker & Bethge, 2016), written from "
        "scratch, on VGG-19 (Simonyan & Zisserman, 2015).\n\n"
        "* **Activations via hooks.** A frozen VGG-19 is wrapped in a module that "
        "registers a `forward_hook` on each named convolution and collects its output "
        "during a single forward pass, rather than slicing the network into pieces. One "
        "pass yields every activation the losses need, and the hooks are removable, so "
        "the same instance serves different layer configurations.\n"
        "* **Content loss.** Mean squared error between the activations of the generated "
        "image and the content photo at `conv4_2`.\n"
        "* **Style loss.** For each style layer, the Gram matrix `G = F Fᵀ / (C·H·W)` of "
        "the activations is compared by mean squared error with the painting's. "
        "The mean squared error then averages over the C×C entries of the Gram matrix. "
        "Compared with the per-layer loss in Gatys et al. (and the lecture), each layer's "
        "term here therefore carries an extra factor 4/C². So, compared with that formula, "
        "the two 512-channel layers (`conv4_1`, `conv5_1`) get 64 times less weight than "
        "`conv1_1`, which has 64 channels. We did not measure the actual per-layer loss "
        "sizes. This is part of the frozen method.\n\n"
        "  *Why a Gram matrix is a reasonable description of style.* Entry `G[i,j]` is the "
        "average co-activation of feature maps `i` and `j` over all spatial positions. "
        "Averaging over position is the key step: it discards *where* each feature fired "
        "and keeps only *how often features fire together*. What survives is a second-order "
        "summary of the texture — which strokes, edges and colours co-occur — with the "
        "layout thrown away, which is close to what we mean informally by a painter's "
        "handling. Matching Gram matrices is matching the second moments of the "
        "feature distribution, so this is a moment-matching objective between two "
        "distributions of patches rather than a comparison of two pictures. It also "
        "explains both of the method's characteristic failures: it cannot tell a painting's "
        "composition from its brushwork, so it transfers neither reliably, and because "
        "early layers respond mostly to colour and fine strokes while deep layers respond "
        "to larger forms, *which* layers are weighted decides what kind of style comes "
        "across. This is our explanation for this project's Part-2 result (§2.8).\n"
        "* **What is optimised.** Only the pixels of the generated image. Every VGG-19 "
        "parameter has `requires_grad=False` and the network stays in `eval` mode; a unit "
        "test asserts both, and another asserts that gradient reaches the input pixels.\n"
        "* **Pooling.** Max-pooling is replaced by average pooling, which Gatys et al. "
        "report gives slightly more pleasing results.\n"
    )

    doc.h(3, "2.2 Choosing the optimiser — a problem worth reporting")
    if not optcmp:
        doc.missing("the optimiser comparison", "python -m src.compare_optimizers")
    else:
        top = max(r["style_weight"] for r in optcmp["runs"])
        top_cl = {(r["optimizer"], r["content"]): r["content_loss"] for r in optcmp["runs"] if r["style_weight"] == top}
        top_pairs = sorted({c for _, c in top_cl}); n_lb_more = sum(top_cl["lbfgs", c] > top_cl["adam", c] for c in top_pairs)
        lb_cl, ad_cl = (sum(top_cl[o, c] for c in top_pairs) / len(top_pairs) for o in ("lbfgs", "adam"))
        # R-04: the pair with the most L-BFGS violations, and its weights, from the saved runs
        viol = optcmp["verdict"]["lbfgs"]["violations"]
        worst = max({v["content"] for v in viol}, key=lambda c: sum(v["content"] == c for v in viol)) if viol else None
        w_from = min(v["from_weight"] for v in viol if v["content"] == worst) if viol else None
        w_to = sorted({v["to_weight"] for v in viol if v["content"] == worst}) if viol else []
        doc.add(
            "L-BFGS is the usual choice for this method. "
            "On the development set it did something that should not happen: for some pairs, "
            "a *larger* style weight gave a *larger* final style loss. "
            + (f"On the {worst.removeprefix('dev_')} photo this is easy to see in the figure "
               f"below: the L-BFGS images at {' and '.join(pow10(w) for w in w_to)} look almost "
               f"like the original photo, while the one at {pow10(w_from)} has clearly taken on "
               f"the painting's colours. " if worst else "")
            + "A larger "
            "weight cannot make the objective's own style term worse, so this had to be the "
            "optimiser, not the loss.\n\n"
            "We did not log the line search, so we cannot say exactly why. "
            + (f"The logged losses do not show a stall: at the largest weight L-BFGS's logged "
               f"content loss is on average larger than Adam's ({num(lb_cl, 3)} against "
               f"{num(ad_cl, 3)}; larger on {n_lb_more} of the {len(top_pairs)} pairs). " if lb_cl > ad_cl else
               f"At the largest weight L-BFGS's mean logged content loss is {num(lb_cl, 3)}, "
               f"against Adam's {num(ad_cl, 3)}. ")
            + "Two features of our set-up may contribute: we run one L-BFGS iteration per "
            "step and clamp the pixels to [0, 1] after each step outside the optimiser, which "
            "invalidates L-BFGS's curvature memory. The losses we log are also those of the "
            "last loss evaluation, which for L-BFGS may be a line-search trial point rather "
            "than the final image. The two optimisers were compared directly on the same "
            "pairs, step count and resolution:\n"
        )
        doc.table(["content photo", "optimiser", "style weight", "content loss",
                   "style loss", "seconds"],
                  [[r["content"].replace("dev_", ""), r["optimizer"], f"{r['style_weight']:g}",
                    num(r["content_loss"], 5), f"{r['style_loss']:.3g}", f"{r['seconds']:.0f}"]
                   for r in optcmp["runs"]])
        for opt, v in optcmp["verdict"].items():
            doc.add(f"* **{opt}** — monotonic in the style weight: "
                    f"**{'yes' if v['monotonic_in_style_weight'] else 'no'}** "
                    f"({len(v['violations'])} violations), "
                    f"{v['mean_seconds_per_image']:.0f} s per image.")
        vd = optcmp["verdict"]
        if vd["adam"]["monotonic_in_style_weight"] and not vd["lbfgs"]["monotonic_in_style_weight"]:
            doc.add(f"\nAdam is used for the baseline because, in this set-up, its achieved "
                    f"style loss falls as the style weight rises, while L-BFGS's does not; "
                    f"L-BFGS is also "
                    f"{'slower' if vd['lbfgs']['mean_seconds_per_image'] > vd['adam']['mean_seconds_per_image'] else 'no faster'}"
                    f" per image here ({vd['lbfgs']['mean_seconds_per_image']:.0f} s against "
                    f"{vd['adam']['mean_seconds_per_image']:.0f} s).\n")
        doc.figure("optimizer_comparison.jpg",
                   "The same pairs under both optimisers. L-BFGS loses stylisation at the "
                   "largest style weight instead of gaining it.")

    doc.h(3, "2.3 Tuning the baseline by visual inspection")
    import ast  # the number of photos build_dev_content.py builds is read from its WANTED list
    from collections import Counter
    pairs = grid["dev_pairs"] if grid else []
    built = next(len(n.value.elts) for n in ast.parse(
        (ROOT / "src" / "build_dev_content.py").read_text()).body
        if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "WANTED")
    n_gallery = len(json.loads((ROOT / "materials" / "styles" / "manifest.json").read_text()))
    sizes = [(m["width"], m["height"]) for m in
             json.loads((ROOT / "eval" / "content20_manifest.json").read_text())]
    (common_w, common_h), n_common = Counter(sizes).most_common(1)[0]
    short = sorted(min(wh) for wh in sizes)
    # R-06: the three choices the final photos influenced, read from the submitted code
    nst_tree = ast.parse((ROOT / "src" / "nst.py").read_text())
    load_fn = next(n for n in nst_tree.body if isinstance(n, ast.FunctionDef) and n.name == "load_tensor")
    max_aspect = ast.literal_eval(load_fn.args.defaults[-1])
    ev_tree = ast.parse((ROOT / "src" / "run_eval20.py").read_text())
    assignment = next(ast.literal_eval(n.value) for n in ev_tree.body
                      if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "ASSIGNMENT")
    n_shared = sum(p[1] in set(assignment.values()) for p in pairs)
    doc.add(
        f"The development set is **{len(pairs)} fixed (photo, painting) pairs**. The photos "
        f"are Places365 validation scenes "
        f"({', '.join(p[0].removeprefix('dev_') for p in pairs)}), one per category, chosen "
        f"with a fixed seed by `src/build_dev_content.py` (which builds {built} such photos; "
        f"the other {built - len(pairs)} were never used). They cover "
        f"{len({p[1] for p in pairs})} of the {n_gallery} paintings. The development "
        f"set exists so that the {len(sizes)} personal photos are not used for tuning: no script in this "
        f"repository trains or tunes a model or setting on them. Three choices did take "
        f"them into account, and they apply equally to the baseline and the enhancement. "
        f"The development categories were picked to resemble the kinds of scene in the "
        f"final photos (`src/build_dev_content.py`), and {n_shared} of the {len(pairs)} "
        f"development pairs use the same painting as a final photo of a similar subject. "
        f"The aspect-ratio cap in `load_tensor` (the long side is at most {max_aspect:g} "
        f"times the short side) was set with their {common_w}×{common_h} phone format in "
        f"mind (`src/nst.py`). And each final photo is paired with a painting of a related "
        f"subject (`src/run_eval20.py`).\n"
    )
    doc.add(
        "One limitation of using Places365, recorded here: its "
        "validation images are distributed at 256 px, so rendering them at 384 px "
        f"upsamples them slightly, while the personal photographs are {short[0]} to "
        f"{short[-1]} px on the short side, which is the side resized to "
        f"{policy['baseline']['size'] if policy else 'the working size'} "
        f"({'most' if n_common > len(sizes) / 2 else 'many'} are {common_w}×{common_h} phone "
        f"images), and are downsampled instead. The development images therefore carry "
        f"a little less high-frequency detail than the evaluation ones.\n"
    )
    if grid:
        weights = sorted(grid["style_weights"])
        chosen_w = policy["baseline"]["style_weight"] if policy else None
        doc.add(f"The style weight was swept over {', '.join(pow10(w) for w in weights)} on "
                f"{len(grid['dev_pairs'])} fixed pairs, and "
                f"{pow10(chosen_w) if chosen_w else 'the baseline weight'} was chosen by visual "
                f"inspection of the development sweep.\n")
        doc.figure("part2_style_weight.png",
                   "Measured effect of the style weight on the development set: similarity "
                   "to the photo falls and similarity to the painting rises.")
        lower = [w for w in weights if chosen_w and w < chosen_w]
        higher = [w for w in weights if chosen_w and w > chosen_w]
        if chosen_w in weights and lower and higher:
            doc.add(
                f"What the strips show (one is below; all {len(grid['dev_pairs'])} are in "
                f"`reports/figures/style_grid/`): at {' and '.join(pow10(w) for w in lower)} the "
                f"photo's colours shift towards the painting's, with only a little brush texture. "
                f"At {pow10(chosen_w)} the painting's colours and brushstrokes are clearly "
                f"visible, and the scene is still easy to recognise. At "
                f"{' and '.join(pow10(w) for w in higher)} the texture takes over, and fine "
                f"details, such as the church's rose window below, start to break up.\n"
            )
            painting = next(m for m in json.loads(
                (ROOT / "materials" / "styles" / "manifest.json").read_text())
                if m["file"] == "cezanne-bay-of-marseille.jpg")
            doc.figure("style_grid/strip_dev_church__cezanne-bay-of-marseille_adam.jpg",
                       f"One development pair (the church photo and {painting['artist']}'s "
                       f"\"{painting['title']}\") across the "
                       f"{len(weights)} style weights ({pow10(weights[0])} to {pow10(weights[-1])}, "
                       f"left to right after the photo and the painting). The chosen weight is "
                       f"{pow10(chosen_w)}.")
    else:
        doc.missing("the visual-inspection grid", "python -m src.tune_style grid --metrics")
    if policy:
        b = policy["baseline"]
        doc.table(["setting", "value"],
                  [["resolution", f"{b['size']} px (short side resized, centre cropped)"],
                   ["optimisation steps", b["steps"]],
                   ["optimiser", f"{b['optimizer']} (lr {b.get('lr') or 'default'})"],
                   ["initialisation", b.get("init")],
                   ["content layer", b["content_layer"]],
                   ["style layers", ", ".join(b["style_layer_weights"])],
                   ["content weight", f"{b['content_weight']:g}"],
                   ["style weight", f"{b['style_weight']:g}"],
                   ["pooling", "average" if b.get("avg_pool", True) else "max"],
                   ["seed", b.get("seed")]])
        doc.add("This is the single shared baseline: it is identical for every content "
                "photo and every painting.\n")
    else:
        doc.missing("the frozen baseline", "python -m src.tune_style freeze ...")

    doc.h(3, "2.4 The classifier and how it improves the pipeline")
    if not clf:
        doc.missing("the style classifier", "python -m src.style_classifier --epochs 6")
    else:
        best = clf["best"]
        # R-14: the classifier's data, model and training settings, read from its code
        import ast
        import re
        sc_src = (ROOT / "src" / "style_classifier.py").read_text()
        sc_tree = ast.parse(sc_src)
        sc_const = {n.targets[0].id: ast.literal_eval(n.value) for n in sc_tree.body
                    if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                    and isinstance(n.value, ast.Constant)}

        def sc_defaults(func, cls=None):
            body = sc_tree.body
            if cls:
                body = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == cls).body
            fn = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == func)
            args = fn.args.args[len(fn.args.args) - len(fn.args.defaults):]
            return {a.arg: ast.literal_eval(d) for a, d in zip(args, fn.args.defaults)
                    if isinstance(d, ast.Constant)}

        tr = sc_defaults("train")
        view = sc_defaults("__init__", "StyleScorer")
        size = sc_defaults("__init__", "CropDataset")["size"]
        smoothing = float(re.search(r"label_smoothing=([0-9.]+)", sc_src).group(1))
        crop_max = float(re.search(r"frac = rng\.uniform\([0-9.]+, ([0-9.]+)\)", sc_src).group(1))
        grid_n, val_tiles = sc_const["GRID"], sc_const["VAL_TILES_PER_PAINTING"]
        doc.add(
            f"**Task.** {clf['task']}.\n\n"
            f"**Training data.** Random crops of the 20 paintings "
            f"({sc_const['CROPS_PER_PAINTING']} per painting), plus a 21st 'photograph' class "
            f"made of crops of ordinary photographs, including Oxford-IIIT Pet training "
            f"images. The development photos and the 20 evaluation photos are excluded; "
            f"`src/style_classifier.py` asserts this when it builds the crops.\n\n"
            f"**Model and training.** The classifier reuses the Part 1 model class: an "
            f"ImageNet-pretrained ResNet-18 with a new 21-way head, fine-tuned with only its "
            f"last block (`layer4`) unfrozen. AdamW (learning rate {tr['lr']:g} for the head, "
            f"{tr['backbone_lr']:g} for the backbone), cross-entropy with label smoothing "
            f"{smoothing:g}, batch {tr['batch_size']}, {len(clf['history'])} epochs, {size} px "
            f"crops with horizontal flips and mild colour jitter; training took about "
            f"{round(clf['minutes'])} minutes. To score a stylised output, it averages the "
            f"softmax over {view['crops']} fixed crops (the centre and the four corners, each "
            f"{pct(view['crop_frac'], 0)} of the image's side).\n\n"
            f"**Splits.** With only 20 paintings, crops of the same painting would leak "
            f"between train and validation, so each painting is cut into a {grid_n}×{grid_n} "
            f"grid of tiles and {val_tiles} tiles per painting are reserved for validation. A "
            f"crop belongs to the split of the tile its centre falls in. This does not fully "
            f"separate the splits: a crop can be up to {pct(crop_max, 0)} of the painting's "
            f"side while a tile is {pct(1 / grid_n, 0)}, so training crops centred next to a "
            f"validation tile overlap it, and much of the validation tiles' area is also seen "
            f"in training. The same split also chose the best epoch. The validation accuracy "
            f"below is therefore optimistic; we state this as a limitation.\n\n"
            f"**Validation performance.** {pct(best['val_acc'], 2)} accuracy "
            f"(best of {len(clf['history'])} epochs, at epoch {best['epoch']}), "
            f"with {pct(best['val_photo_recall'], 2)} recall on the photograph "
            "class. This task is easy, and saying so matters: the number is not evidence "
            "that the enhancement works, only that the classifier distinguishes "
            "these particular paintings from photographs, which is exactly the signal the "
            "search needs.\n\n"
            "**Role in the pipeline.** For a given content photograph and target painting, "
            "the enhancement paints a fixed set of nine candidates and scores each with\n\n"
            "> `J = log p(target painting | output) + μ · SSIM(output, content photo)`\n\n"
            "The first term is the classifier asking \"has this actually taken on that "
            "painting's character, rather than staying a photograph?\". The second is what "
            "stops the search from destroying the photograph to satisfy the first. The "
            "candidate with the highest `J` is returned.\n"
        )
    if policy:
        enh = policy.get("enhancement", {})
        doc.table(["candidate axis", "values"],
                  [["style-weight multiplier", ", ".join(f"×{m:g}" for m in enh.get("multipliers", []))],
                   ["per-layer style profile", ", ".join(enh.get("profiles", []))],
                   ["candidates per image", enh.get("max_candidates")],
                   ["μ (weight on SSIM in the objective)", enh.get("mu_ssim")],
                   ["screening", enh.get("screening", "none")]])
        profiles = enh.get("layer_profiles", {})
        if profiles:
            layers = list(next(iter(profiles.values())).keys())
            doc.table(["profile"] + layers + ["total"],
                      [[name] + [f"{profiles[name][l]:g}" for l in layers]
                       + [f"{sum(profiles[name].values()):g}"] for name in profiles])
            totals = {n: sum(w.values()) for n, w in profiles.items()}
            mults = enh.get("multipliers") or [1]
            if max(totals.values()) != min(totals.values()):
                doc.add(
                    f"A known confound, noticed after the policy was frozen and recorded "
                    f"in `tests/run_tests.py`: "
                    f"the profiles were meant to redistribute style weight across layers "
                    f"without changing its total, and they nearly do — "
                    f"{', '.join(f'{n} = {t:g}' for n, t in totals.items())}. Switching from "
                    f"`uniform` to either of the others therefore also raises the total "
                    f"style strength by "
                    f"{(max(totals.values()) / min(totals.values()) - 1) * 100:.0f}%. That is "
                    f"small beside the {max(mults) / min(mults):g}-fold span of the "
                    f"multipliers, and we did not test whether it contributes to the "
                    f"differences reported below. It was left in place rather than breaking "
                    f"the freeze to fix it; the profiles should be normalised in a future "
                    f"version.\n"
                )

    doc.h(3, "2.5 Two things that did not work, and what replaced them")
    if not tuning:
        doc.missing("the enhancement tuning", "python -m src.tune_enhance render --style-weight ...")
    else:
        screening = tuning["screening_validity"]
        doc.add(
            "The enhancement described above is the second design. The first one was "
            "measured on the development set before the final evaluation was run, and two "
            "parts of it failed those measurements. Both are reported "
            "because the measurements are the reason the final design looks the way it does.\n"
        )
        doc.add(
            "**Failure 1: the short screening run did not predict the full run.** To keep "
            "the cost down, the first design painted each candidate for 100 of the 300 steps, "
            "ranked them, and repainted only the winner in full. That is only sound if the "
            "short run ranks candidates the way the full run would, so every candidate was "
            "painted at both budgets on all six development pairs and the two rankings "
            "compared:\n"
        )
        doc.table(["λ in the ranking objective", "rank correlation, short vs full",
                   "worst pair", "same winner chosen"],
                  [[k, num(v["mean_spearman_screen_vs_full"], 3), num(v["min_spearman"], 3),
                    pct(v["top1_agreement"], 0)] for k, v in screening.items()])
        doc.add(
            "The rank correlation looks reassuring, but the only thing the search actually "
            "uses is the winner, and the short run picked a different winner about half the "
            "time. A likely reason is that a larger style weight converges more slowly, so "
            "a snapshot taken a third of the way through flatters the weaker candidates "
            "(no per-step loss curves were saved to confirm this).\n"
        )
        screenval = load("screening_validation.json")
        if screenval:
            doc.add(
                "The obvious repair is to let every candidate converge but at a smaller "
                "resolution, which costs a similar number of pixel-steps (we did not time "
                "it). Gram matrices are normalised per "
                "spatial position, so in principle the style term should transfer across "
                "resolution. It does not transfer well enough:\n"
            )
            doc.table(["screening scheme", "mean rank correlation with the full run",
                       "mean agreement on the winner", "best over λ"],
                      [[name.replace("_", " "), num(v["mean_spearman"], 3),
                        pct(v["mean_top1_agreement"], 0),
                        pct(max(r["top1_agreement"] for r in v["per_lambda"].values()), 0)]
                       for name, v in screenval["schemes"].items()])
            doc.add(
                "None of the three cheap schemes picks the full run's winner reliably "
                "(measured with the first objective; we did not repeat it for the final SSIM "
                "objective), so the screening stage was removed rather than kept as a shortcut that does "
                "not stand in for what it replaces. Every candidate is now painted at the "
                "full settings, which costs about nine times the baseline and is reported as "
                "such in §2.6.\n"
            )
        else:
            doc.add(
                "The screening stage was therefore removed rather than kept as a shortcut "
                "that does not stand in for what it replaces. Every candidate is now painted "
                "at the full settings.\n"
            )
        sel = tuning["lambda_selection"]
        # R-03: everything the λ and μ sentences below state is computed here from submitted files.
        import math
        mult = lambda cand: cand.split("x")[1]  # noqa: E731
        dev_pairs = tuning["pairs"]
        n_dev, n_cand = len(dev_pairs), len(dev_pairs[0]["candidates"])
        lam_mults = {k: len({mult(c) for c in v["picks"]}) for k, v in sel.items()}
        n_one = sum(m == 1 for m in lam_mults.values())
        most_mults = max(lam_mults.values())
        ref_file = load("human_candidate_picks.json") or {}
        ref = ref_file.get("picks", {})
        enh = (policy or {}).get("enhancement", {})
        m_chance = len(enh.get("multipliers", [])) or 3
        mu = enh.get("mu_ssim")
        keys = [p["content"] + "__" + Path(p["style"]).stem for p in dev_pairs]
        lam_agree = sum(mult(c) == mult(ref[k]) for c, k in
                        zip(sel[str(tuning["chosen_lambda"])]["picks"], keys)) if ref else None

        def ssim_picks(m):
            return [max(p["candidates"], key=lambda r: math.log(max(r["full_target_prob"], 1e-9))
                        + m * r["ssim_content"])["candidate"] for p in dev_pairs]

        def agreement(picks):
            return (sum(mult(c) == mult(ref[k]) for c, k in zip(picks, keys)),
                    sum(c == ref[k] for c, k in zip(picks, keys)))
        doc.add(
            "**Failure 2: a content penalty relative to each image's own baseline cannot "
            "adapt per image.** The first objective was "
            "`log p(target) − λ · (content distance / that image's baseline content "
            "distance)`. Normalising by the image's own baseline was meant to make λ "
            "dimensionless, and it does — but it also divides out exactly the signal the "
            "search needs. \"How much detail did this lose\" becomes relative to the image "
            "rather than absolute, so the same candidate wins everywhere:\n"
        )
        doc.table(["λ", "Δ CLIP content similarity", "Δ CLIP style similarity",
                   "distinct candidates chosen across the 6 dev pairs"],
                  [[k, f"{v['delta_clip_content_vs_baseline']:+.4f}",
                    f"{v['delta_clip_style_vs_baseline']:+.4f}",
                    ", ".join(sorted(set(v["picks"])))] for k, v in sel.items()])
        lam_text = (
            f"At {n_one} of the {len(sel)} λ values the search chose one style-weight "
            f"multiplier for all {n_dev} pairs, and at the other {len(sel) - n_one} it mixed "
            f"only {most_mults}: the per-image search had nearly degenerated into a global "
            f"style-weight setting. ")
        if ref:
            lam_text += (
                f"On the same {n_cand} candidates per pair, the reference picks in "
                f"`reports/human_candidate_picks.json` use "
                f"{len({mult(c) for c in ref.values()})} different multipliers. Agreement "
                f"between the automatic "
                f"choice (at the chosen λ = {tuning['chosen_lambda']:g}) and those picks was "
                f"{'no better than' if lam_agree / n_dev <= 1 / m_chance else 'above'} chance "
                f"({lam_agree} of {n_dev} pairs on the multiplier, with a 1-in-{m_chance} "
                f"chance per pair).")
        mu_text = ("Replacing the relative term with **absolute SSIM** against the content "
                   "photograph fixes this. We expected SSIM to be comparable across images: a "
                   "photograph full of fine detail should lose structural similarity faster, and "
                   "so be penalised earlier. ")
        if ref and mu is not None:
            chosen = ssim_picks(mu)
            a_mult, a_exact = agreement(chosen)
            tail = sum(math.comb(n_dev, k) * (1 / m_chance) ** k * (1 - 1 / m_chance) ** (n_dev - k)
                       for k in range(a_mult, n_dev + 1))
            grid = range(0, 33)  # whole-number μ from 0 to 32
            runs = {m: ssim_picks(m) for m in grid}
            same = [m for m in grid if runs[m] == chosen]
            lo = hi = int(mu)
            while lo - 1 in same:
                lo -= 1
            while hi + 1 in same:
                hi += 1
            mult_agree = {m: agreement(runs[m])[0] for m in grid}
            chance_n = n_dev / m_chance
            below, cur = (), []
            for m in range(0, lo):
                cur = cur + [m] if mult_agree[m] <= chance_n else []
                if len(cur) > len(below):
                    below = tuple(cur)
            mu_text += (
                f"With `J = log p(target) + μ·SSIM` and μ = {mu:g}, the search produces a "
                f"genuine spread of per-image choices "
                f"({len({mult(c) for c in chosen})} different multipliers across the {n_dev} "
                f"pairs) and agrees with the reference picks on the style-weight multiplier on "
                f"{a_mult} of {n_dev} development pairs, but "
                + (f"never on the exact candidate (0 of {n_dev}). " if a_exact == 0 else
                   f"on the exact candidate on only {a_exact} of {n_dev}. ")
                + (f"That is not significantly above chance (about 1 in {round(1 / tail)} by "
                   f"luck, with a 1-in-{m_chance} chance per pair), "
                   if tail > 0.05 else f"By chance alone that would happen with probability "
                   f"{tail:.3f} (a 1-in-{m_chance} chance per pair), ")
                + f"and it comes from the same {n_dev} development pairs, so it is not an "
                f"independent check of μ. The saved files do not record how μ = {mu:g} was "
                f"chosen, and no saved script sweeps it. Recomputing the objective on the saved "
                f"development runs for every whole-number μ from {grid[0]} to {grid[-1]} gives "
                f"exactly the same picks for μ = {lo} to {hi}"
                + (f", and agreement on the multiplier of at most {int(chance_n)} of {n_dev} "
                   f"(the chance rate) for μ = {below[0]} to {below[-1]}" if below else "")
                + f". With {n_dev} development pairs this is weak support, so we state it as a "
                f"limitation, not a tuned optimum.")
        doc.add(lam_text + "\n\n" + mu_text + "\n\n"
            + "One consequence for the evaluation: SSIM is now **part of the search "
            "objective**, so it can no longer serve as evidence of quality. The primary "
            "content measure in §2.6 is therefore CLIP image-to-image similarity, computed "
            "with a completely different network, and SSIM is reported only as the objective "
            "term it has become.\n"
        )
        doc.figure("part2_enhancement_failures.png",
                   "The two measurements that forced the redesign. Left: no cheap screening "
                   "scheme reliably picks the full run's winner. Right: with a content "
                   f"penalty relative to each image's own baseline, the search chooses at "
                   f"most {most_mults} style-weight multipliers across the {n_dev} images, and "
                   f"only one at {n_one} of the {len(sel)} λ values.")
        doc.figure("part2_objective_tradeoff.png",
                   "Each marker is one of the nine candidates for one development pair. "
                   "Within a pair, more painting-likeness costs structure; across pairs the "
                   "whole cloud sits at a different absolute SSIM, which is the signal an "
                   "absolute content term can use and a relative one divides away.")

    doc.h(3, "2.6 Final evaluation on 20 personal photographs")
    n_photos = len(json.loads((ROOT / "eval" / "content20_manifest.json").read_text()))
    doc.add(f"The {n_photos} photos are our own, used with the consent of everyone shown.\n")
    if not ev:
        doc.missing("the final evaluation", "python -m src.run_eval20")
        return
    proto = ev["protocol"]
    comp = ev["compute"]
    # R-13: the freeze records, read from reports/FREEZE*.json
    freeze = {name: load(name) or {} for name in
              ("FREEZE_before_eval_attempt1.json", "FREEZE_before_eval.json",
               "FREEZE_after_analysis.json", "FREEZE_after_review_fixes.json")}
    n_frozen_files = len(freeze["FREEZE_before_eval.json"].get("files", {}))
    doc.add(
        f"**What was frozen, and when.** The baseline, the style classifier, μ and the "
        f"candidate set were all fixed before this evaluation ran; "
        f"`reports/FREEZE.json` records a SHA-256 digest and timestamp of every artefact "
        f"involved, and `python -m src.freeze_evidence --verify` compares today's files "
        f"with it. Run today, it reports the three files changed after the evaluation, "
        f"explained below. The only "
        f"thing that varies per image is which candidate the search picks, which is an "
        f"automatic decision defined during development.\n\n"
        f"{len(freeze)} freeze records exist (`FREEZE.json` is a copy of the second), and "
        f"the differences between them are the point:\n\n"
        f"* `FREEZE_before_eval_attempt1.json` — the first attempt. It painted all 20 "
        f"photographs and then crashed in its own summary code on a variable renamed "
        f"during the redesign in §2.5.\n"
        f"* `FREEZE_before_eval.json` (also kept as `FREEZE.json`) — after that fix, and "
        f"the state the reported evaluation actually ran against. Only "
        f"`src/run_eval20.py` differs from the first record; every model, policy and data "
        f"artefact has an identical digest.\n"
        f"* `FREEZE_after_analysis.json` — after the first analysis; it records an "
        f"intermediate version of `src/metrics_style.py` that was changed again in the "
        f"later fixes.\n"
        f"* `FREEZE_after_review_fixes.json` — the state now, after later fixes. Three "
        f"files differ from the evaluation state, and one of them, `src/metrics_style.py`, "
        f"is part of the frozen procedure, because its `ssim()` is the second term of the "
        f"search objective:\n"
        f"    * `src/run_eval20.py` — summary code only. The paired win counts were "
        f"initially computed on raw differences, which scores a lower-is-better metric "
        f"backwards; the fix added a table of metric directions and used it.\n"
        f"    * `src/metrics_style.py` — the SSIM convolutions were zero-padded, which "
        f"biases the local means near the border; reference implementations use a valid "
        f"convolution. Corrected, and the metrics were recomputed **from the saved output "
        f"images**, not re-measured from new paintings. The change moves mean SSIM by about "
        f"0.005 and moves baseline and enhanced almost identically, so no paired difference "
        f"and no conclusion changes. Because the objective uses this function, the "
        f"enhancement as it runs today (in the app, or if rerun) is not byte-for-byte the "
        f"frozen procedure: its SSIM term now uses the unpadded version. The outputs "
        f"reported here were painted before the change, with the frozen version. We kept "
        f"the correction because the old code was not saved, so it could not be restored "
        f"and checked against its recorded digest. This is a limitation of the freeze.\n"
        f"    * `student/checkpoints/ood.json` — the Part-1 open-set threshold, re-derived "
        f"because the quantile was interpolating between order statistics and so missed its "
        f"95% target by a hair. Part 2 does not use this file.\n\n"
        f"The records hash {n_frozen_files} files; they do not cover the gallery paintings, "
        f"`src/models.py` or the tuning scripts, and they carry no git commit, so they show "
        f"the state of those {n_frozen_files} files at each moment, not what happened "
        f"before. Diffing the records confirms that the style policy, the style classifier, "
        f"`src/nst.py`, `src/enhance.py`, the development-set results and the evaluation "
        f"photo manifest have identical digests before and after. The outputs reported "
        f"here were produced by the frozen procedure. Of the code the enhancement itself "
        f"runs, only `src/metrics_style.py` has changed since (above).\n\n"
        f"The script now writes each pair's result to `reports/eval20_pairs/` as it "
        f"finishes, so a failure in aggregation can no longer discard an hour and a half "
        f"of painting.\n\n"
        f"**Content.** {proto['n_content']} personal photographs that were not used to "
        f"train or tune any model or setting (see §2.3 for the choices they did "
        f"influence). **Paintings.** "
        f"{proto['n_distinct_paintings']} different paintings across the set (the assignment "
        f"asks for at least 5). **Both methods** ran at the same resolution "
        f"({ev['pairs'][0]['size']} px) and the same final step count "
        f"({ev['pairs'][0]['steps']}).\n"
    )
    not_metrics = {"seconds", "content_loss", "style_loss", "search_objective_target_prob"}
    n_metrics = sum(k not in not_metrics for k in ev["summary"])
    n_tests = sum(bool(v.get("sign_test")) for v in ev["summary"].values())
    words = "zero one two three four five six seven eight nine ten eleven twelve".split()
    doc.add(
        "**Metrics.** The two quantities the search optimises — the classifier probability "
        "and SSIM — are **not** used as evidence of quality. They are reported once, "
        "labelled as the objective. Quality is measured with quantities the search never "
        "sees. Two are treated as primary:\n\n"
        "* **content preservation — CLIP image-to-image similarity** to the content "
        "photograph, computed with a network unrelated to both VGG-19 and the style "
        "classifier;\n"
        "* **style match — colour earth-mover distance** to the painting.\n\n"
        f"The rest are secondary, and are reported with that status because "
        f"{words[n_metrics]} metrics and {words[n_tests]} significance tests on twenty "
        "images would otherwise invite a "
        "multiple-comparisons objection. One caveat stated plainly: the Gram distance is "
        "computed at VGG layers the objective never uses, which makes it *held-out layers*, "
        "not an independent network.\n"
    )
    summary = ev["summary"]
    primary = ["clip_content_sim", "colour_emd_style"]
    objective_terms = {"ssim_content", "search_objective_target_prob"}
    rows = []
    for name in primary + [k for k in summary if k not in primary and k != "seconds"]:
        if name not in summary:
            continue
        r = summary[name]
        st = r["sign_test"]
        role = ("primary" if name in primary
                else "search objective" if name in objective_terms
                else "secondary" if st else "reported only")
        delta = r["mean_difference"]
        delta_text = (f"{delta:+.4f}" if delta == 0 or abs(delta) >= 1e-4
                      else f"{delta:+.2g}")
        rows.append([
            ("**" + name + "**" if name in primary else name),
            role,
            num(r["baseline_mean"]), num(r["enhanced_mean"]),
            delta_text,
            (f"{r['improved_on_n_images']}/{len(ev['pairs'])}" if st else "—"),
            (f"{st['p_value']:.4f}" if st else "—"),
            r["direction"] or f"({r['better_when']})",
        ])
    doc.table(["metric", "role", "baseline", "enhanced", "mean Δ", "better on",
               "sign-test p", "direction"], rows)
    doc.add(
        "\"Better on\" counts the photographs where the enhancement moved the metric in "
        "the direction that metric calls better, so a lower-is-better metric cannot be "
        "scored backwards. The last four rows are the artefact ratio, the style-transfer "
        "loop's own two losses, and the classifier probability the search maximises. None "
        "is a quality measure, so they are shown without a win count. SSIM, the search's "
        "other term, has a sign test like the quality metrics and so gets a win count, but "
        "it is labelled as the objective and is not used as evidence.\n"
    )
    doc.figure("part2_eval20_metrics.png",
               "Paired comparison on all 20 photographs. Each grey line is one photograph.")
    doc.add(
        f"**Extra computation.** The baseline takes "
        f"{comp['baseline_seconds_mean']:.1f} s per image and the enhancement "
        f"{comp['enhanced_seconds_mean']:.1f} s, a factor of "
        f"**{comp['extra_cost_factor']:.1f}×**. That is the cost of painting all "
        f"{comp['candidates_per_image']} candidates at the full {comp['final_steps']} steps "
        f"and returning the best, with no screening stage. "
        f"Painting the whole evaluation set took "
        f"{comp.get('total_compute_minutes', 0):.0f} minutes on {comp['device']}"
        + (f" (the summary was later recomputed from the saved per-pair results, so this "
           f"figure is the painting cost, not one process's wall clock)"
           if comp.get("pairs_reused_from_cache") else "")
        + ".\n"
    )
    counts = ev["chosen_candidate_counts"]
    chosen_profiles = [r["enhanced"]["candidate"].split("x")[0] for r in ev["pairs"]]
    top_profile = max(set(chosen_profiles), key=chosen_profiles.count)
    doc.table(["candidate chosen", "images"],
              [[k, v] for k, v in sorted(counts.items(), key=lambda kv: -kv[1])])
    doc.add(
        f"The search does vary its answer: it used {len(counts)} of the nine candidates "
        f"across the twenty photographs, spanning all three style-weight multipliers. That "
        f"rules out the failure mode where a per-image search collapses to one fixed "
        f"setting — the thing that killed the first objective in §2.5 — but it says nothing "
        f"about whether the choices were *good* ones, which is what §2.6's metrics and "
        f"§2.8 address. On {chosen_profiles.count(top_profile)} of the "
        f"{len(chosen_profiles)} it picked the same layer profile (`{top_profile}`), and "
        f"that concentration is our main explanation for the result (§2.8).\n"
    )
    doc.figure("part2_candidate_choices.png", "Which candidate the search chose.")

    fishing = [r["content"].split("_")[1] for r in ev["pairs"]
               if Path(r["style"]).name == "vangogh-fishing-in-spring.jpg"]
    doc.h(3, "2.7 A weakness of the method: painted frames")
    doc.add(
        "One weakness is worth singling out because it is a property of the method rather "
        "than of the implementation. A Gram matrix is a global statistic over a layer's "
        "activations: it has no notion of where in the picture something happened. Several "
        "gallery images include the painting's frame or a painted border in the "
        "digitisation — `vangogh-fishing-in-spring.jpg` has a red border whose mean colour "
        "is roughly (152, 81, 62) against a picture centre of (117, 145, 129), and "
        "`seurat-grande-jatte.jpg` has a border Seurat painted himself. Those border pixels "
        "contribute to the style statistics exactly as the brushwork does, so some of the "
        "border's colour can be carried into the stylised output. We did not measure this "
        "effect"
        + (f"; the photographs paired with the Fishing painting are "
           f"pair{'s' if len(fishing) > 1 else ''} {' and '.join(fishing)} in the appendix"
           if fishing else "")
        + ".\n\n"
        "This was left in rather than patched, because the gallery is the one the "
        "application ships with and the pipeline was already frozen; the fix for a "
        "future version is to crop a small uniform border from every gallery image before "
        "computing style statistics, which costs nothing and removes the frame from the "
        "statistics without touching the brushwork.\n"
    )

    doc.h(3, "2.8 Discussion — what the enhancement actually achieved")
    summary = ev["summary"]
    comp = ev["compute"]

    def line(name: str) -> str:
        r = summary.get(name, {})
        st = r.get("sign_test") or {}
        return (f"{r.get('baseline_mean', float('nan')):.4f} → "
                f"{r.get('enhanced_mean', float('nan')):.4f}, better on "
                f"{r.get('improved_on_n_images', '?')}/{len(ev['pairs'])}, "
                f"p = {st.get('p_value', float('nan')):.4f}")

    eff = eval20_effects(ev)
    doc.add(
        f"**The enhancement is a measured trade-off, not an improvement.** It keeps slightly "
        f"more of the photograph's edges ({eff['edge']['corrected']} after correction) and "
        f"makes the palette {'significantly ' if eff['colour']['corrected'] == 'significant' else ''}"
        f"less faithful to the painting, at {number_word(eff['factor'])} times the "
        f"computation. On the two measures chosen in advance to judge it, that means no gain "
        f"on content and a significant loss on style.\n\n"
        f"* On the primary content measure, CLIP similarity to the photograph, there is no "
        f"effect: {line('clip_content_sim')}.\n"
        f"* On the primary style measure, colour distance to the painting, the enhancement "
        f"is **significantly worse**: {line('colour_emd_style')}. This stays "
        f"{eff['colour']['corrected']} after the correction below.\n"
        f"* Edge agreement with the photograph, a secondary measure, improves "
        f"({line('edge_iou_content')}). With {number_word(eff['n_tests'])} sign tests, the "
        f"0.05 level corrected for all of them is 0.05 / {eff['n_tests']} = "
        f"{eff['alpha']:.4f}, so this is {eff['edge']['corrected']} after correction. SSIM "
        f"improves too, but SSIM is the objective's own term and so is not evidence.\n"
        f"* CLIP similarity to the painting is unchanged ({line('clip_style_sim')}).\n"
    )
    import statistics as _st
    from collections import Counter as _Counter

    mults = [r["enhanced"]["candidate"].split("x")[1] for r in ev["pairs"]]
    profiles = [r["enhanced"]["candidate"].split("x")[0] for r in ev["pairs"]]
    n_weakest = sum(1 for m in mults if m == "0.25")
    mu = (policy or {}).get("enhancement", {}).get("mu_ssim", 16)
    prof_counts = _Counter(profiles)
    top_profile, top_n = prof_counts.most_common(1)[0]
    by_profile: dict[str, list[tuple[float, float]]] = {}
    for r, prof in zip(ev["pairs"], profiles):
        by_profile.setdefault(prof, []).append((
            r["enhanced"]["colour_emd_style"] - r["baseline"]["colour_emd_style"],
            r["enhanced"]["ssim_content"] - r["baseline"]["ssim_content"],
        ))
    layer_profiles = (policy or {}).get("enhancement", {}).get("layer_profiles", {})

    # The development pairs under the frozen objective: which candidate it picks on each saved
    # full run in enhance_tuning.json, and how that pick's colour distance compares with the
    # baseline settings (the uniformx1 candidate).
    dev_text = ""
    if tuning:
        import math as _math
        dev = []
        for p in tuning["pairs"]:
            pick = max(p["candidates"], key=lambda c: _math.log(max(c["full_target_prob"], 1e-9))
                       + mu * c["ssim_content"])
            base = next(c for c in p["candidates"] if c["candidate"] == "uniformx1")
            dev.append((pick["candidate"].split("x")[0],
                        pick["colour_emd_style"] - base["colour_emd_style"]))
        top_dev = [d for prof, d in dev if prof == top_profile]
        other_dev = [(prof, d) for prof, d in dev if prof != top_profile]
        n_worse = sum(d > 0 for d in top_dev)
        if top_dev and n_worse:
            worse = [d for d in top_dev if d > 0]
            dev_text = (
                f"The warning sign was already in the development data: computing the final "
                f"objective (μ = {mu:g}) on the saved full runs of the {len(dev)} development "
                f"pairs shows it picks the `{top_profile}` profile on {len(top_dev)} of them, "
                f"and {f'all {n_worse} of those picks' if n_worse == len(top_dev) else f'{n_worse} of those {len(top_dev)} picks'} "
                f"increase the colour distance to the painting (our primary "
                f"style measure) compared with the baseline settings, by between "
                f"{min(worse):+.4f} and {max(worse):+.4f}. ")
            if other_dev and all(d < 0 for _, d in other_dev):
                dev_text += (
                    f"The {'one other pick' if len(other_dev) == 1 else f'other {len(other_dev)} picks'} "
                    f"({', '.join(f'`{prof}`' for prof, _ in other_dev)}) lower"
                    f"{'s' if len(other_dev) == 1 else ''} it, the same pattern as on the "
                    f"{number_word(len(ev['pairs']))} photographs. ")
            dev_text += ("The objective was frozen without a colour term. Checking which *kind* "
                         "of candidate keeps winning on the development pairs, before freezing, "
                         "is the real lesson of this part.")
    n_dev = len(tuning["pairs"]) if tuning else None

    doc.add(
        f"**Why: our explanation.** The search was asked to "
        f"maximise `log p(target) + {mu:g}·SSIM`. It chose the **{top_profile}** layer "
        f"profile on {top_n} of the {len(profiles)} photographs, and the weakest style "
        f"weight on {n_weakest} of {len(mults)}. Splitting the outcome by the profile the "
        f"search picked shows the pattern:\n"
    )
    doc.table(["layer profile chosen", "images", "mean change in colour distance",
               "mean change in SSIM"],
              [[p, len(v), f"{_st.mean(c for c, _ in v):+.4f}",
                f"{_st.mean(s for _, s in v):+.4f}"] for p, v in by_profile.items()])
    if layer_profiles:
        weights = {p: w.get("conv1_1") for p, w in layer_profiles.items()}
        doc.add(
            f"The `coarse` profile weights the first style layer at "
            f"{weights.get('coarse')} against {weights.get('uniform')} for `uniform` and "
            f"{weights.get('fine')} for `fine`, while raising the deep layers. Colour is "
            f"overwhelmingly a *shallow*-layer statistic: the Gram matrix of `conv1_1` is "
            f"close to a colour-covariance matrix, whereas the deep layers encode larger "
            f"structures. So a profile that suppresses the early layers and emphasises the "
            f"deep ones does exactly two things at once — it preserves the photograph's "
            f"structure, which is what SSIM rewards, and it stops transferring the "
            f"painting's palette, which is what the colour distance punishes.\n\n"
            f"And the objective has no counterweight for colour, which we think is the "
            f"actual defect. The SSIM implementation here is computed on **luminance only**, "
            f"so it is blind to colour. We assumed the style classifier relies mainly on "
            f"texture and brush shape, but we did not test this; if it does use colour, this "
            f"explanation is incomplete. Under that assumption, neither term in "
            f"`log p(target) + μ·SSIM` rewards colour fidelity, so the search was free to "
            f"trade the palette away for structure. It picked the one profile that "
            f"suppresses the colour-carrying layers on {top_n} of {len(profiles)} images.\n\n"
            f"Stated as a lesson rather than an excuse: **an objective that combines a "
            f"colour-blind content term with a classifier whose sensitivity to colour we did "
            f"not test has nothing that clearly defends colour transfer, and a search over "
            f"style-layer weights can then sacrifice it.** The fix is to put a colour term in the objective "
            f"— the colour distance used for evaluation here would do, which would then of "
            f"course have to be replaced as an evaluation measure — or to drop the layer "
            f"profiles from the candidate set so the search can only vary overall strength. "
            f"Neither could be tried after the freeze. {dev_text}\n\n"
            f"μ being set from only {number_word(n_dev) if n_dev else 'a few'} development "
            f"pairs is a secondary weakness and is "
            f"stated as such: with that little data the balance point was never going to be "
            f"well determined.\n"
        )
        improved = [r["content"] for r in ev["pairs"]
                    if r["enhanced"]["colour_emd_style"] < r["baseline"]["colour_emd_style"]]
        fine_picks = [r["content"] for r in ev["pairs"]
                      if r["enhanced"]["candidate"].startswith("fine")]
        if improved and set(improved) == set(fine_picks):
            doc.add(
                f"One observation fits this explanation. The colour distance improved on "
                f"exactly {len(improved)} of the {number_word(len(ev['pairs']))} photographs "
                f"({', '.join(improved)}) — and those are exactly the "
                f"{len(fine_picks)} photographs on which the search chose the `fine` "
                f"profile, the only profile that *raises* the early-layer weights instead "
                f"of lowering them. Where the search happened to pick the colour-carrying "
                f"layers, colour transfer improved; everywhere else it got worse. With only "
                f"{number_word(len(improved))} such photos this is consistent with the profile "
                f"being the cause, not proof of it; the direct test (repainting the same photos "
                f"with the profile forced) was not run, because the method was frozen.\n"
        )
    tp = summary["search_objective_target_prob"]
    n_tp_up = sum(r["enhanced"]["search_objective_target_prob"]
                  > r["baseline"]["search_objective_target_prob"] for r in ev["pairs"])
    tp_falls = tp["enhanced_mean"] < tp["baseline_mean"]
    doc.add(
        f"**Why the search's own numbers are not reported as the result.** SSIM, one of the "
        f"two terms, does rise (better on {summary['ssim_content']['improved_on_n_images']} "
        f"of {len(ev['pairs'])}). The other, the classifier's probability of the target "
        f"painting, {'does not' if tp_falls else 'barely moves'}: its mean "
        f"{'falls' if tp_falls else 'rises'} slightly ({tp['baseline_mean']:.3f} to "
        f"{tp['enhanced_mean']:.3f}) and it is higher for the enhanced output on only "
        f"{n_tp_up} of {len(ev['pairs'])} photos. The objective improved because SSIM rose, "
        f"not because the classifier became more confident. Reporting the objective's "
        f"numbers as evidence of better style transfer is exactly what the assignment warns "
        f"against, and on the independent measures the claim does not survive. The "
        f"enhancement is therefore reported as a negative result with a proposed cause "
        f"rather than as a win.\n"
    )
    doc.add(
        f"**Extra computation for that result.** {comp['enhanced_seconds_mean']:.0f} s per "
        f"image against {comp['baseline_seconds_mean']:.0f} s, a factor of "
        f"{comp['extra_cost_factor']:.1f}. Nine full style transfers per image is the price "
        f"of removing the screening stage once it was found not to predict the full run; a "
        f"cheaper variant would need a screening scheme that actually transfers, which §2.5 "
        f"shows none of the obvious ones do.\n"
    )
    doc.add(
        "**What survives.** The parts that can be checked independently of the objective do "
        "work: the style transfer itself is implemented from scratch and covered by unit "
        "tests (Part 4), the optimiser "
        "investigation in §2.2 is a real finding, the freeze held for the evaluation run, and the "
        "search varies its answer per image instead of collapsing to one setting. What does "
        "not work is the thing being measured — the objective's balance point.\n"
    )


def part3(doc: Doc) -> None:
    doc.h(2, "Part 3 — Feature B, the Semantic Curator")
    fb = load("feature_b_results.json")
    an = load("part3_analysis.json")
    if not fb:
        doc.missing("the Feature-B experiment", "python -m src.run_feature_b")
        return
    setup = fb["setup"]
    doc.h(3, "3.1 What it does and how it is evaluated")
    n_paint, by, y0, y1 = gallery()
    doc.add(
        "What Part 3 reused and what it built is listed in \"What we reused and what we "
        "built\" at the start of the report.\n\n"
        f"**The gallery.** {n_paint} Post-Impressionist and Neo-Impressionist paintings from the "
        "course starter kit (Art Institute of Chicago open access, CC0) by "
        f"{by}, {y0}–{y1}; titles, artists and tags from the kit's `manifest.json`, "
        "unchanged.\n"
    )
    doc.add(
        "The user describes the look they want — \"short, visible brushstrokes and warm "
        "colours\" — and the application ranks the 20 paintings by how well they match, "
        "so a painting can be found by description instead of by browsing. Retrieval uses "
        f"a pretrained CLIP dual-encoder (Radford et al., 2021), "
        f"`{setup['clip_model'].split(' /')[0]}` with the OpenAI weights through `open_clip` "
        "(Ilharco et al., 2021), which is never fine-tuned.\n\n"
        "**Evaluation data.** Sixty queries, each with graded relevance judgments over the "
        "twenty paintings: 2 for clearly what the query asks for, 1 for a partial match, 0 "
        "otherwise. According to `eval/feature_b_queries.json`, the judgments were written "
        "from the paintings themselves: the `dev` and `test` queries before any retrieval "
        "model was run, and the 20 `final` queries later, after the first run (see §3.3), "
        "with no model output visible. A judgment written after seeing a ranking could be "
        "pulled towards it, so the evaluation is only as clean as that record. One "
        "caveat belongs here rather than buried later: the queries and the paintings' "
        "curator tags may share vocabulary. "
        "That matters for one component of the improvement and is measured in §3.5.\n"
    )
    doc.table(["split", "queries", "role"],
              [["dev", setup["splits"]["dev"], "develop and select (see §3.3 for how)"],
               ["test", setup["splits"]["test"], "first held-out split (see 3.3)"],
               ["final", setup["splits"]["final"], "main held-out split"]])
    doc.add("**Metrics.** Precision@1, Precision@5, nDCG@5, mean reciprocal rank and mean "
            "average precision, averaged over queries.\n")

    doc.h(3, "3.2 Baseline and the improvement")
    import ast  # the rankers' training settings are read from their defaults in curator.py

    def code_defaults(func: str) -> dict:
        tree = ast.parse((ROOT / "src" / "curator.py").read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == func)
        args = fn.args.args[len(fn.args.args) - len(fn.args.defaults):]
        return {a.arg: ast.literal_eval(d) for a, d in zip(args, fn.args.defaults)}

    fus, head = code_defaults("train_fusion"), code_defaults("train_head")
    decays = fb.get("grids", {}).get("fusion_weight_decay", {})
    picked = fb.get("grids", {}).get("selected_fusion_weight_decay")
    spread = (max(v["ndcg_at_5"] for v in decays.values())
              - min(v["ndcg_at_5"] for v in decays.values())) if decays else None
    folds = next(iter(fb["dev_cv"].values())).get("cv_folds")
    doc.add(
        "**Baseline.** The query is embedded as written and scored by cosine similarity "
        "against the paintings' image embeddings. Nothing is trained.\n\n"
        "**Improvement, three components.**\n\n"
        "1. *Prompt ensembling* — the query is placed into six natural-language templates "
        "and the normalised text embeddings are averaged, which is meant to make the score "
        "less sensitive to the exact wording (we did not test rephrasings directly). No "
        "parameters.\n"
        "2. *Tag blend* — for each painting, its title, artist and curator tags from the "
        "gallery manifest are joined into one sentence (`<title> by <artist>: <tag>, <tag>, "
        "…`). That sentence is embedded as text and blended into the score with one "
        "weight.\n"
        "3. *A lightweight ranking component* — two were tried: a 4-parameter fusion of "
        "four similarity features, and a 512-parameter diagonal re-weighting of CLIP's "
        "embedding space, both fitted with Adam on a pairwise hinge loss over every "
        "(relevant, non-relevant) painting pair of each training query; any grade above 0 "
        "counts as relevant. Fusion ranker: weights "
        f"starting from an equal blend, {fus['epochs']} steps, learning rate {fus['lr']:g}, "
        f"margin {fus['margin']:g}, and a penalty of the weight decay times the sum of "
        f"squared weights; decay chosen from "
        f"{{{', '.join(decays)}}} by {folds}-fold CV ({picked}"
        f"{', the largest value tried' if picked == max(float(k) for k in decays) else ''}; "
        f"the CV scores span only {num(spread, 3)}). Diagonal head: log-weights "
        f"starting from plain CLIP, {head['epochs']} steps, learning rate {head['lr']:g}, "
        f"margin {head['margin']:g}, and a penalty of {head['weight_decay']:g} times the "
        f"mean squared log-weight (Adam's own weight decay is off). The snapshot kept is "
        f"the one with the best nDCG@5 on its own training queries, so this is not early "
        f"stopping on validation data.\n"
    )
    cv = fb["dev_cv"]
    grids = fb.get("grids", {})
    n_tw = len(grids.get("tag_weight", {}))
    folds = next(iter(cv.values())).get("cv_folds")
    doc.table(["configuration", "parameters fitted",
               f"dev nDCG@5 ({folds}-fold CV if trained, else dev mean)",
               f"s.d. across {folds} folds"],
              [[k, {"baseline": "0", "prompt_ensemble": "0",
                    "ensemble_tag_blend": f"1 (picked from {n_tw} values)",
                    "fusion_ranker": "4", "diagonal_head_512": "512"}.get(k, "?"),
                num(v["ndcg_at_5"]), num(v.get("ndcg_at_5_std"), 3)]
               for k, v in cv.items()])

    doc.h(3, "3.3 A protocol error, caught and corrected")
    gap = fb.get("grids", {}).get("diagonal_head_in_sample_vs_cv", {})
    fin_all = fb.get("heldout", {}).get("final_all_candidates", {})
    if gap and fin_all:
        doc.add(
            f"The first version of this experiment selected the improvement by its score "
            f"**on the development queries**. That picked the {gap['n_parameters']}-parameter "
            f"diagonal head. The first version's results were not saved. In the saved run, "
            f"a head of the same design refitted on all "
            f"{gap['n_training_queries']} development queries scores nDCG@5 "
            f"{num(gap['in_sample_dev_ndcg_at_5'])} on those queries, but "
            f"{num(gap['cross_validated_dev_ndcg_at_5'])} under {folds}-fold cross-validation. "
            f"Under cross-validation it also scores below raw CLIP "
            f"({num(gap['cross_validated_dev_ndcg_at_5'])} against "
            f"{num(cv['baseline']['ndcg_at_5'])}), and on the `final` split, where it was "
            f"scored for the ablation only, it scores "
            f"{num(fin_all['diagonal_head_512']['ndcg_at_5'])} against "
            f"{num(fin_all['baseline']['ndcg_at_5'])} (§3.4).\n\n"
            f"The fix was to the protocol, not to the numbers. Selection now uses **5-fold "
            f"cross-validation inside the development split**, which scores every *trained* "
            f"configuration (the fusion ranker and the head) only on development queries it "
            f"was not fitted on. Configurations with nothing to train (raw CLIP, prompt "
            f"ensembling and each tag weight) are simply averaged over all "
            f"{setup['splits']['dev']} development queries. Two settings were then picked as "
            f"the best of these same scores: the tag weight (best of {n_tw}) and the fusion "
            f"ranker's weight decay (best of {len(grids.get('fusion_weight_decay', {}))}), so "
            f"those two scores are optimistic. A third split of {setup['splits']['final']} new "
            f"queries was added as a further test set.\n\n"
            f"Both held-out splits are reported below. The `test` split is reported for "
            f"transparency; `eval/feature_b_queries.json` records that it was first scored "
            f"under the earlier protocol, so it is not a clean estimate. The `final` split is "
            f"the main result. In the run that produced these "
            f"numbers, the configuration was chosen before either held-out split was scored. "
            f"In the same run, the other {len(fin_all) - 1} candidates were also scored on "
            f"`final`, for the "
            f"ablation table only.\n"
        )
    doc.figure("part3_feature_b.png",
               f"Development scores ({folds}-fold CV if trained, else dev mean) against held-out "
               "`final` scores. The star is the in-sample fit of the 512-parameter head in the "
               "saved run.")

    doc.h(3, "3.4 Held-out results")
    chosen = fb.get("chosen", {})
    doc.add(f"**Frozen configuration:** `{chosen.get('name')}` — prompt ensembling with a "
            f"tag blend weight of {chosen.get('tag_weight')}, selected by the highest "
            f"development nDCG@5 (see §3.3).\n")
    for split in ("test", "final"):
        block = fb.get("heldout", {}).get(split)
        if not block:
            continue
        role = ("reported for transparency; first scored under the earlier protocol"
                if split == "test" else "main held-out result")
        doc.add(f"\n**`{split}` split** ({role})\n")
        rows = []
        for metric in ("p_at_1", "p_at_5", "ndcg_at_5", "mrr", "ap"):
            ci = (an or {}).get("splits", {}).get(split, {}).get("metrics", {}) \
                .get(metric, {}).get("bootstrap", {})
            rows.append([metric, num(block["baseline"][metric]), num(block["improved"][metric]),
                         f"{round(block['delta'][metric], 4) + 0.0:+.4f}",
                         f"[{ci['lo']:+.4f}, {ci['hi']:+.4f}]" if ci else "—"])
        doc.table(["metric", "raw CLIP", "improved", "Δ", "95% bootstrap CI of Δ"], rows)
    held = [q for q in json.loads((ROOT / "eval" / "feature_b_queries.json").read_text())["queries"]
            if q["split"] in ("test", "final")]
    n_rel = {q["id"]: sum(g > 0 for g in q["rel"].values()) for q in held}
    ceiling = {s: sum(min(n_rel[q["id"]], 5) / 5 for q in held if q["split"] == s)
               / sum(q["split"] == s for q in held) for s in ("test", "final")}
    doc.add(f"P@5 cannot reach 1, because no held-out query has more than "
            f"{max(n_rel.values())} relevant paintings; the best "
            f"possible P@5 is {num(ceiling['test'], 3)} on `test` and "
            f"{num(ceiling['final'], 3)} on `final`.\n")
    doc.figure("part3_heldout.png", "Held-out comparison on both splits.")

    if an:
        cross = an.get("cross_split", {})
        if cross:
            nd_excl = [s for s in ("test", "final")
                       if an["splits"][s]["metrics"]["ndcg_at_5"]["bootstrap"]["excludes_zero"]]
            zero_text = ("Both nDCG@5 intervals include zero" if not nd_excl else
                         "The nDCG@5 interval excludes zero on " + " and ".join(nd_excl))
            gd = cross.get("gain_difference")
            if gd:
                zero_text += (f", and the difference between the two splits' gains "
                              f"({gd['mean']:+.3f}, 95% CI [{gd['lo']:+.3f}, {gd['hi']:+.3f}]) "
                              f"is itself {'resolved' if gd['excludes_zero'] else 'not resolved'}")
            names = {"p_at_1": "P@1", "p_at_5": "P@5", "ndcg_at_5": "nDCG@5", "mrr": "MRR", "ap": "AP"}
            cis = [(names[m], s, v["bootstrap"]["excludes_zero"])
                   for s in ("test", "final") for m, v in an["splits"][s]["metrics"].items()]
            excl = [f"{m} on the `{s}` split" for m, s, e in cis if e]
            excl_text = (f"only {excl[0]} excludes zero; nDCG@5 was the metric fixed for "
                         f"selection in advance, and with {len(cis)} intervals one such result "
                         f"is not unexpected" if len(excl) == 1 else
                         f"{len(excl)} exclude zero" + (f" ({', '.join(excl)})" if excl else ""))
            doc.add(
                f"**Do the two splits disagree?** On the first split the difference is "
                f"{num(an['splits']['test']['metrics']['ndcg_at_5']['bootstrap']['mean'])} "
                f"and on the clean split "
                f"{num(an['splits']['final']['metrics']['ndcg_at_5']['bootstrap']['mean'])}. "
                f"{zero_text}. The two splits also differ in baseline difficulty "
                f"({num(cross['baseline_difficulty']['test_baseline_ndcg_at_5'])} versus "
                f"{num(cross['baseline_difficulty']['final_baseline_ndcg_at_5'])}). "
                f"Each difference is therefore compared only against its own split's "
                f"baseline, and the apparent disagreement between the two splits is "
                f"consistent with sampling noise at twenty queries each. The reading the "
                f"data supports is **not** \"the improvement works on one split and not "
                f"the other\" but \"the effect is positive on average and too small to "
                f"resolve at this sample size\". Of the {len(cis)} intervals in the two "
                f"tables, {excl_text}.\n"
            )
        comps = an.get("components_on_final_split", {})
        if comps:
            doc.add("On the `final` split, each candidate against raw CLIP. For discussion "
                    "only; nothing was selected from this table:\n")
            doc.table(["component", "nDCG@5", "Δ vs raw CLIP", "95% bootstrap CI"],
                      [[k, num(v["candidate_ndcg_at_5"]),
                        f"{round(v['bootstrap_difference']['mean'], 4) + 0.0:+.4f}",
                        f"[{v['bootstrap_difference']['lo']:+.4f}, "
                        f"{v['bootstrap_difference']['hi']:+.4f}]"]
                       for k, v in comps.items()])
        overlap = an.get("tag_overlap", {}).get("final", {})
        if overlap:
            doc.h(3, "3.5 Testing the tag blend for a confound")
            doc.add(
                "The saved files do not record whether the gallery tags were in view when the "
                "queries were written, so the tag blend could be rewarded for sharing vocabulary with the tags "
                "rather than for better retrieval. Rather than note that as a caveat and "
                "move on, each held-out split's queries were partitioned by whether a query "
                "shares a content word with any tag of its own relevant paintings:\n"
            )
            doc.table(["split", "query group", "queries", "raw CLIP", "improved", "Δ nDCG@5"],
                      [[f"`{sp}`", k.replace("_", " "), v["n_queries"], num(v["baseline_ndcg_at_5"]),
                        num(v["improved_ndcg_at_5"]),
                        f"{v['bootstrap_difference']['mean']:+.4f}"]
                       for sp in ("final", "test")
                       for k, v in an.get("tag_overlap", {}).get(sp, {}).items()])
            shares = overlap.get("shares_a_tag_word", {}).get("bootstrap_difference", {})
            no_share = overlap.get("no_shared_tag_word", {}).get("bootstrap_difference", {})
            comp = an.get("components_by_query_group_on_final", {})
            tw, dif = comp.get("tag_word", {}), comp.get("difficulty", {})
            t_over = an.get("tag_overlap", {}).get("test", {})
            if shares and no_share and tw and dif and t_over:
                ts, tn = tw["shares_a_tag_word"], tw["no_shared_tag_word"]
                dh, de = dif["raw_clip_below_median"], dif["raw_clip_at_or_above_median"]
                t_gain = [(v["bootstrap_difference"]["mean"], v["n_queries"]) for v in t_over.values()]
                cis = [an["components_on_final_split"][c]["bootstrap_difference"]
                       for c in ("prompt_ensemble", "ensemble_tag_blend")]
                doc.add(
                    f"On the `final` split the gain is **{shares['mean']:+.4f}** on queries that "
                    f"share a tag word "
                    f"and **{no_share['mean']:+.4f}** on queries that do not. This split does not "
                    f"isolate the tag blend. Prompt ensembling alone, which never sees the tags, "
                    f"shows the same pattern on the same queries "
                    f"({ts['ensembling_minus_raw_clip']:+.4f} against "
                    f"{tn['ensembling_minus_raw_clip']:+.4f}). The tag blend's own step on top of "
                    f"ensembling is {ts['tag_blend_minus_ensembling']:+.4f} on tag-word queries "
                    f"and {tn['tag_blend_minus_ensembling']:+.4f} on the others, which fits the "
                    f"lexical-overlap concern. But the two groups also differ in difficulty: raw "
                    f"CLIP scores {num(ts['raw_clip_ndcg_at_5'])} on the tag-word queries and "
                    f"{num(tn['raw_clip_ndcg_at_5'])} on the others. Split at raw CLIP's median "
                    f"instead (harder half first), ensembling gains {dh['ensembling_minus_raw_clip']:+.4f} against "
                    f"{de['ensembling_minus_raw_clip']:+.4f}, and the tag blend's own step "
                    f"{dh['tag_blend_minus_ensembling']:+.4f} against "
                    f"{de['tag_blend_minus_ensembling']:+.4f}. On the `test` split the chosen "
                    f"configuration "
                    + ("shows no gain in either group (" if all(g <= 0 for g, _ in t_gain)
                       else "gains ")
                    + "; ".join(f"{g:+.4f}, n = {n}" for g, n in t_gain)
                    + (")" if all(g <= 0 for g, _ in t_gain) else "")
                    + ". With twenty queries per split, the data cannot tell a lexical-overlap "
                    "effect from a difficulty effect"
                    + (", and for neither component does the 95% interval of its overall gain "
                       "exclude zero (§3.4)"
                       if not any(c["excludes_zero"] for c in cis) else "")
                    + ". The frozen configuration was not changed in response to this analysis. "
                    "A future version should either drop the tag blend or validate it against "
                    "judgments written without the tags in view.\n"
                )

    doc.h(3, "3.6 Successes, failures and limitations")
    # Every per-query number below is looked up by query id in the saved held-out rows.
    nd, split_d = {}, {}  # nd: query id -> (text, raw CLIP nDCG@5, chosen nDCG@5)
    for split in ("test", "final"):
        pq = fb.get("heldout", {}).get(split, {}).get("per_query", {})
        imp = {r["id"]: r["ndcg_at_5"] for r in pq.get("improved", [])}
        rows = [r for r in pq.get("baseline", []) if r["id"] in imp]
        nd.update({r["id"]: (r["text"], r["ndcg_at_5"], imp[r["id"]]) for r in rows})
        split_d[split] = [imp[r["id"]] - r["ndcg_at_5"] for r in rows]
    by_cand = fb.get("heldout", {}).get("final_per_query_by_candidate", {})
    base_final = {r["id"]: r["ndcg_at_5"] for r in by_cand.get("baseline", [])}
    ens_d = [r["ndcg_at_5"] - base_final[r["id"]] for r in by_cand.get("prompt_ensemble", [])]
    better = {k: sum(x > 1e-12 for x in d) for k, d in [*split_d.items(), ("ens", ens_d)]}
    worse = {k: sum(x < -1e-12 for x in d) for k, d in [*split_d.items(), ("ens", ens_d)]}
    ens_ci = ((an or {}).get("components_on_final_split", {}).get("prompt_ensemble", {})
              .get("bootstrap_difference", {}))
    ens_ci_text = (f", and its 95% interval [{num(ens_ci['lo'], 3)}, {num(ens_ci['hi'], 3)}] "
                   f"{'excludes' if ens_ci['excludes_zero'] else 'includes'} zero"
                   if ens_ci else "")

    top_gain = sorted(nd, key=lambda q: nd[q][2] - nd[q][1], reverse=True)

    def ex(qid: str) -> str:
        text, raw, new = nd[qid]
        return f"\"{text}\" ({num(raw, 3)} → {num(new, 3)})"

    doc.add(
        f"**Successes.** Raw CLIP is already strong on queries about concrete subject "
        f"matter. {sum(r >= 1 - 1e-12 for _, r, _ in nd.values())} of the {len(nd)} "
        f"held-out queries get a perfect nDCG@5 of {num(1, 3)} from raw CLIP, for example "
        f"\"{nd['q04'][0]}\" and \"{nd['q42'][0]}\". The improved configuration's largest "
        f"gains are on {ex(top_gain[0])} and {ex(top_gain[1])}.\n\n"
        f"**Failures.** The weakest queries describe technique, composition or colour rather "
        f"than subject: \"{nd['q52'][0]}\" ({num(nd['q52'][1], 3)} with raw CLIP, "
        f"{num(nd['q52'][2], 3)} improved), {ex('q45')}, {ex('q36')}. A likely reason is that "
        f"CLIP learned from web captions, which more often name what is shown than how it is "
        f"painted. The gain is not consistent: on `final` the improved configuration is "
        f"better than raw CLIP on {better['final']} queries and worse on {worse['final']}, "
        f"and on `test` better on {better['test']} and worse on {worse['test']}. Prompt "
        f"ensembling alone is better on {better['ens']} `final` queries and worse on "
        f"{worse['ens']}{ens_ci_text}.\n\n"
        "**Limitations.** Twenty paintings and twenty queries per split is a small "
        "evaluation, and the confidence intervals above show it. CLIP has almost certainly "
        "seen these canonical paintings during pretraining, so absolute scores are "
        "optimistic; the baseline and the improvement share the same encoder, so the "
        "*comparison* remains internally valid even though the absolute level is not a "
        "generalisation estimate.\n"
    )
    tw_grid = grids.get("tag_weight", {})
    if tw_grid.get("0.00", {}).get("ndcg_at_5") == cv.get("prompt_ensemble", {}).get("ndcg_at_5"):
        doc.add(
            f"**How the tag weight was chosen.** The tag weight {chosen.get('tag_weight')} is the "
            f"best of {n_tw} values on the same {setup['splits']['dev']} development queries it "
            f"is scored on, and weight 0 is plain prompt ensembling, so the tag blend could not "
            f"score below ensembling in this comparison. Its development advantage over "
            f"ensembling is small ({num(cv['ensemble_tag_blend']['ndcg_at_5'])} against "
            f"{num(cv['prompt_ensemble']['ndcg_at_5'])}) and comes from a best-of-{n_tw} pick, "
            f"so it is not evidence that the tag blend helps. The configuration stays frozen; "
            f"this is a limitation of the selection, not a result.\n"
        )


def part4(doc: Doc) -> None:
    doc.h(2, "Part 4 — Application integration")
    doc.add(
        "The UI is the file supplied with the assignment, unmodified. All inference lives "
        "in `ArtEngine`, which loads saved checkpoints and runs them; it never trains.\n"
    )
    doc.table(["screen", "engine method", "what happens"],
              [["Subject", "`analyze_subject`",
                "runs the final analyzer, returns the species/breed hierarchy and the five most "
                "likely breeds with their probabilities, or a rejection with a reason when the "
                "open-set score is below the "
                "calibrated threshold"],
               ["Generate (manual)", "`stylize`",
                "one style transfer with the weights set in the sidebar; no search, which is "
                "what makes it useful for exploring weights visually"],
               ["Generate (baseline)", "`generate(mode='baseline')`",
                "one paint with the frozen baseline"],
               ["Generate (enhanced)", "`generate(mode='enhanced')`",
                "the classifier-guided candidate search; if the search fails (for example, "
                "the painting is not one the classifier knows, or the classifier cannot be "
                "loaded) it paints the frozen baseline instead and sets `fallback_reason`; "
                "only if that also fails does the app show the error"],
               ["Feature panel B", "`match_style`",
                "ranks the gallery for a text description; the user picks one and the normal "
                "Generate path paints it"],
               ["Models tab", "`model_card`",
                "names the checkpoints actually loaded and their measured scores"]])
    # the sample size the evaluation-photo test draws, read from the test itself
    import re
    m = re.search(r"_photo_sources\(n_pets=(\d+), n_places=(\d+)\)",
                  (ROOT / "tests" / "run_tests.py").read_text())
    sample = f"a {int(m[1]) + int(m[2])}-photo sample" if m else "a small sample"
    doc.add(
        "**Integration notes.** Models load lazily, so the first screen draws immediately "
        "and a tab only pays for the models it needs — loading VGG-19, CLIP and two "
        "ResNets at import time made startup unpleasant. The engine declares "
        "`style_policy['enhancement']['uses_search'] = True`, which is what makes the "
        "sidebar show a trials control and pass `trials=` through. Because the UI hands "
        "`generate` the painting's *title* rather than its filename, the engine maps titles "
        "back to gallery filenames, and falls back to the baseline when a painting is not "
        "one the style classifier knows.\n\n"
        "**Tests.** `tests/run_tests.py` covers the mathematics (Gram matrices, ranking "
        "metrics, the image metrics, the open-set statistics), the style-transfer "
        "implementation (hooks fire, the backbone stays frozen, gradient reaches the "
        "pixels, losses fall, a zero style weight leaves the photo alone, repeat runs "
        "match), the data discipline (splits disjoint, duplicate groups intact, a SHA-1 "
        "check that the development and evaluation photos share no file, and a file-path "
        f"check against {sample} of the style classifier's photo sources; that last check "
        "cannot detect a copied or resized photo, so it is not proof that the 20 photos are "
        "absent from every training source), the engine's API contract, and the "
        "Streamlit app driven headlessly end to end. `tests/smoke_mps.py` separately "
        "checks every MPS-dependent operation.\n"
    )


# The appendix captions end with a short note chosen by this rule from two numbers (enhanced
# minus baseline): the change in CLIP similarity to the photograph and the change in colour
# distance to the painting. It is not a visual judgement of the images.
CAPTION_CLIP_MARGIN = 0.02


def caption_note(d_content: float, d_colour: float) -> str:
    m = CAPTION_CLIP_MARGIN
    if d_colour < 0 and d_content > 0:
        return "better on both primary measures"
    if d_content > m and d_colour > 0:
        return "the trade-off: better on content, worse on colour"
    if d_content < -m:
        return f"worse on content by more than {m:g}"
    if abs(d_content) <= m and d_colour > 0:
        return f"content within ±{m:g}, worse on colour"
    return f"content within ±{m:g}, colour not worse"


def appendix(doc: Doc) -> None:
    doc.h(2, "Visual appendix")
    ev = load("eval20_results.json")
    if not ev:
        doc.missing("the visual appendix", "python -m src.run_eval20")
        return
    doc.add(
        "For each of the 20 final content photographs: the content image, the style "
        "reference, the baseline output and the classifier-enhanced output, side by side "
        "and at the same resolution.\n"
    )
    doc.table(["#", "content photo", "style reference", "candidate chosen",
               "Δ CLIP content", "Δ colour distance"],
              [[r["content"].split("_")[1], r["content"], r["style"],
                r["enhanced"]["candidate"],
                f"{r['enhanced']['clip_content_sim'] - r['baseline']['clip_content_sim']:+.4f}",
                f"{r['enhanced']['colour_emd_style'] - r['baseline']['colour_emd_style']:+.4f}"]
               for r in ev["pairs"]])
    doc.add(
        "Positive Δ CLIP content is better; positive Δ colour distance is worse. Both "
        "columns are the enhancement minus the baseline, so the table is the per-image "
        "detail behind the summary in §2.6.\n\n"
        "The short note at the end of each caption is chosen by a fixed rule from these two "
        "numbers, not by looking at the images. In order: *better on both primary measures* "
        "if Δ CLIP content is above 0 and Δ colour distance below 0; *the trade-off* if "
        f"Δ CLIP content is above {CAPTION_CLIP_MARGIN:g} and Δ colour distance above 0; "
        f"*worse on content* if Δ CLIP content is below −{CAPTION_CLIP_MARGIN:g}; *content "
        f"within ±{CAPTION_CLIP_MARGIN:g}, worse on colour* if Δ CLIP content is within "
        f"±{CAPTION_CLIP_MARGIN:g} and Δ colour distance above 0; otherwise *content within "
        f"±{CAPTION_CLIP_MARGIN:g}, colour not worse*.\n"
    )
    for i, r in enumerate(ev["pairs"], 1):
        name = f"pair_{r['content'].split('_')[1]}.jpg"
        d_content = r["enhanced"]["clip_content_sim"] - r["baseline"]["clip_content_sim"]
        d_colour = r["enhanced"]["colour_emd_style"] - r["baseline"]["colour_emd_style"]
        d_edge = r["enhanced"]["edge_iou_content"] - r["baseline"]["edge_iou_content"]
        verdict = caption_note(d_content, d_colour)
        doc.figure(f"eval20/{name}",
                   f"{i}. {r['content']} × {Path(r['style']).stem} — content, style "
                   f"reference, baseline, enhanced ({r['enhanced']['candidate']}). "
                   f"Δ CLIP content {d_content:+.3f}, Δ edge agreement {d_edge:+.3f}, "
                   f"Δ colour distance {d_colour:+.3f} — {verdict}.")


# ======================================================================

REFERENCES = [
    "Akiba, T., Sano, S., Yanase, T., Ohta, T. & Koyama, M. (2019). Optuna: a next-generation "
    "hyperparameter optimization framework. *KDD 2019*.",
    "Art Institute of Chicago. Open-access images, CC0 1.0. https://www.artic.edu — the source "
    "of the gallery paintings; each painting's page is listed in "
    "`materials/styles/manifest.json`.",
    "Biewald, L. (2020). Experiment tracking with Weights & Biases. https://wandb.ai",
    "Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K. & Fei-Fei, L. (2009). ImageNet: a "
    "large-scale hierarchical image database. *CVPR 2009*.",
    "Gatys, L. A., Ecker, A. S. & Bethge, M. (2016). Image style transfer using convolutional "
    "neural networks. *CVPR 2016*.",
    "He, K., Zhang, X., Ren, S. & Sun, J. (2016). Deep residual learning for image recognition. "
    "*CVPR 2016*.",
    "Hendrycks, D. & Gimpel, K. (2017). A baseline for detecting misclassified and "
    "out-of-distribution examples in neural networks. *ICLR 2017*.",
    "Hendrycks, D., Basart, S., Mazeika, M., Zou, A., Kwon, J., Mostajabi, M., Steinhardt, J. & "
    "Song, D. (2022). Scaling out-of-distribution detection for real-world settings. *ICML 2022*.",
    "Ilharco, G., Wortsman, M., Wightman, R., Gordon, C., Carlini, N., Taori, R., Dave, A., "
    "Shankar, V., Namkoong, H., Miller, J., Hajishirzi, H., Farhadi, A. & Schmidt, L. (2021). "
    "OpenCLIP. Zenodo, doi:10.5281/zenodo.5143773.",
    "Liu, W., Wang, X., Owens, J. & Li, Y. (2020). Energy-based out-of-distribution detection. "
    "*NeurIPS 2020*.",
    "Nilsback, M.-E. & Zisserman, A. (2008). Automated flower classification over a large number "
    "of classes. *ICVGIP 2008*.",
    "Parkhi, O. M., Vedaldi, A., Zisserman, A. & Jawahar, C. V. (2012). Cats and dogs. "
    "*CVPR 2012*.",
    "Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., "
    "Askell, A., Mishkin, P., Clark, J., Krueger, G. & Sutskever, I. (2021). Learning "
    "transferable visual models from natural language supervision. *ICML 2021*.",
    "Simonyan, K. & Zisserman, A. (2015). Very deep convolutional networks for large-scale "
    "image recognition. *ICLR 2015*.",
    "Zhou, B., Lapedriza, A., Khosla, A., Oliva, A. & Torralba, A. (2018). Places: a 10 million "
    "image database for scene recognition. *IEEE TPAMI* 40(6). Places365 is also the source of "
    "the development photos and of the sample photos in `materials/content/`.",
]


def references(doc: Doc) -> None:
    """The reference list (R-10); the same works are cited inline where first used."""
    doc.h(2, "References")
    for ref in REFERENCES:
        doc.add(f"* {ref}")
    doc.add()


def to_html(markdown: str) -> str:
    """Minimal Markdown to HTML with figures inlined as base64 (self-contained)."""
    import html as html_mod
    import re

    out: list[str] = []
    in_table = False
    in_list = False

    def flush_list() -> None:
        nonlocal in_list
        if in_list:
            out.append("</ul>")
            in_list = False

    def inline(text: str) -> str:
        text = html_mod.escape(text)
        text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
        text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
        text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", text)
        return text

    for raw in markdown.splitlines():
        line = raw.rstrip()
        img = re.match(r"!\[(.*?)\]\((.*?)\)", line.strip())
        if img:
            flush_list()
            alt, src = img.group(1), img.group(2)
            path = REPORTS / src
            if path.is_file():
                data = base64.b64encode(path.read_bytes()).decode()
                mime = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
                out.append(f'<img alt="{html_mod.escape(alt)}" src="data:{mime};base64,{data}">')
            continue
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(set(c) <= set("- :") and c for c in cells):
                continue
            if not in_table:
                out.append("<table>")
                in_table = True
                out.append("<tr>" + "".join(f"<th>{inline(c)}</th>" for c in cells) + "</tr>")
            else:
                out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            out.append("</table>")
            in_table = False
        if not line.strip():
            flush_list()
            continue
        heading = re.match(r"(#{1,6})\s+(.*)", line)
        if heading:
            flush_list()
            level = len(heading.group(1))
            out.append(f"<h{level}>{inline(heading.group(2))}</h{level}>")
            continue
        if line.startswith("> "):
            flush_list()
            out.append(f"<blockquote>{inline(line[2:])}</blockquote>")
            continue
        bullet = re.match(r"\s*[*-]\s+(.*)", line)
        if bullet:
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{inline(bullet.group(1))}</li>")
            continue
        numbered = re.match(r"\s*\d+\.\s+(.*)", line)
        if numbered:
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{inline(numbered.group(1))}</li>")
            continue
        flush_list()
        out.append(f"<p>{inline(line)}</p>")
    if in_table:
        out.append("</table>")
    flush_list()

    style = """
    body { font-family: Georgia, 'Palatino Linotype', serif; max-width: 52em;
           margin: 2.5em auto; padding: 0 1.5em; color: #23201d; line-height: 1.55; }
    h1 { font-size: 1.9em; border-bottom: 2px solid #8c3a2f; padding-bottom: .3em; }
    h2 { font-size: 1.45em; margin-top: 2em; color: #8c3a2f;
         border-bottom: 1px solid #ddcfb8; padding-bottom: .2em; }
    h3 { font-size: 1.15em; margin-top: 1.6em; }
    table { border-collapse: collapse; width: 100%; margin: 1em 0; font-size: .86em;
            font-family: -apple-system, system-ui, sans-serif; }
    th, td { border: 1px solid #d9d2c6; padding: .35em .55em; text-align: left;
             vertical-align: top; }
    th { background: #f3eee4; }
    tr:nth-child(even) td { background: #fbf9f5; }
    code { background: #f3eee4; padding: .08em .3em; border-radius: 3px;
           font-size: .88em; font-family: ui-monospace, Menlo, monospace; }
    img { max-width: 100%; display: block; margin: 1em auto;
          border: 1px solid #e4ded3; }
    em { color: #6d6258; }
    blockquote { border-left: 3px solid #8c3a2f; margin: 1em 0; padding: .3em 1em;
                 background: #faf7f1; }
    @media print { body { margin: 0; max-width: none; } h2 { page-break-after: avoid; }
                   table, img { page-break-inside: avoid; } }
    """
    return ("<!doctype html><html><head><meta charset='utf-8'>"
            "<title>AI Art Studio — final project report</title>"
            f"<style>{style}</style></head><body>" + "\n".join(out) + "</body></html>")


def main() -> None:
    doc = Doc()
    part0(doc)
    part1(doc)
    part2(doc)
    part3(doc)
    part4(doc)
    appendix(doc)
    references(doc)
    markdown = "\n".join(doc.parts) + "\n"
    MD.write_text(markdown)
    HTML.write_text(to_html(markdown))
    words = len(markdown.split())
    print(f"wrote {MD} ({words} words) and {HTML}")
    print(f"figures embedded: {len(doc.figures)}")
    print("open REPORT.html in a browser and print to PDF for submission")


if __name__ == "__main__":
    main()
