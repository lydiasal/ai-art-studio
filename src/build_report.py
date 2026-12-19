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
import math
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
    """The team's names, optional IDs and Moodle group, from the untracked
    cover.json (see cover.example.json). None if the file is missing, unreadable or still has
    placeholders. An empty or missing "id" prints the name alone."""
    try:
        cover = json.loads((ROOT / "cover.json").read_text())
        members = cover["members"]
        fields = [cover["group"]] + [m["name"] for m in members]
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
    """The three effects §2.6 states, read from eval20_results.json."""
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


def part0(doc: Doc) -> None:
    doc.add(f"# AI Art Studio — Introduction to Deep Learning, final project\n")
    doc.add("Tel Aviv University · Introduction to Deep Learning, 2026–27 · Final project\n")
    cover = read_cover()
    if cover:
        doc.add(f"Team {cover['group']}: "
                + ", ".join(m["name"] + (f" ({m['id']})" if m.get("id") else "")
                            for m in cover["members"]) + "\n")
    else:
        doc.missing("the team's names (cover.json)", "create cover.json")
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
        doc.add(f"**Source.** {meta['source']}\n")
        tr = stats["splits"]["train"]
        doc.add(
            "The dataset was chosen because it is fine-grained enough to leave real "
            f"room for fine-tuning — {tr['n_classes']} visually similar cat and dog breeds "
            f"with about {tr['n_images'] / tr['n_classes']:.0f} training images each — and "
            "because torchvision exposes both a breed "
            "label and a species label for every image, so the two levels of the "
            "hierarchy come from one source.\n"
        )
        doc.table(
            ["split", "images", "classes", "cats", "dogs", "min / max per class"],
            [[s, d["n_images"], d["n_classes"], d["species"]["cat"], d["species"]["dog"],
              f"{d['min_class']} / {d['max_class']}"]
             for s, d in stats["splits"].items()],
        )
        dd = meta["dedup"]
        dup = load("duplicates_check.json")  # written by src/check_duplicates.py
        doc.add(
            f"**Keeping related images together.** The assignment requires duplicates and "
            f"related versions of the same image to stay in one split. We fingerprinted every "
            f"training/validation image with an 8×8 difference hash and grouped near-identical "
            f"ones, which found **{dd['groups_with_more_than_one_image']} groups covering "
            f"{dd['images_in_multi_image_groups']} images**. "
            f"Splitting is then done "
            f"over groups, never over individual images, so no near-duplicate pair straddles "
            f"the train/validation boundary. The official `test` split is left exactly as "
            f"published. It is never used for training or tuning. It is scored only after a "
            f"model and its settings are fixed: once per saved model, and by the open-set "
            f"calibration script for §1.5.\n"
        )
        if dup:
            tt, acc = dup["trainval_test"], dup["test_accuracy_without_duplicates"]
            models = ("analyzer_baseline", "analyzer_finetune", "analyzer_final")
            fine_acc = acc["analyzer_finetune"]
            most = max(abs(acc[m]["all"] - acc[m]["without_duplicates"]) for m in models)
            order = [sorted(models, key=lambda m: acc[m][k])
                     for k in ("all", "without_duplicates")]
            doc.add(
                f"We did not compare the test split with trainval before training. A later "
                f"check (`src/check_duplicates.py`) found **"
                f"{tt['test_images_with_copy_in_trainval']} test images with a near-identical "
                f"copy in trainval**. Removing them changes each model's test accuracy by less "
                f"than {math.ceil(most * 1000) / 10:.1f} points (fine-tuned: "
                f"{pct(fine_acc['all'], 2)} to {pct(fine_acc['without_duplicates'], 2)})"
                + (" and does not change their order" if order[0] == order[1] else "")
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
        "**Weights & Biases.** The training code logs the settings and the per-epoch metrics of "
        "each run to Weights & Biases. The curves below are re-plotted from the saved history of "
        "each model.\n"
    )
    doc.figure("part1_training_curves.png",
               "Training and validation curves for every Part-1 model: dashed lines are "
               "training, solid are validation. Re-plotted from the per-epoch history in "
               "the saved result files.")

    if base and fine and final:
        n_val = ((stats or {}).get("splits", {}).get("val") or {}).get("n_images")
        gap_val = fine["best"]["val_breed_acc"] - final["best"]["val_breed_acc"]
        doc.add(
            f"**Which model is which.** Validation preferred the flat model by "
            + (f"{round(gap_val * n_val)} of {n_val} photos" if n_val
               else f"{gap_val * 100:.2f} points")
            + f", so it is the one we compare with the baseline. The app uses the hierarchical "
            f"model (§1.5), because it also shows the species. It is "
            f"{(fine['test']['breed_acc'] - final['test']['breed_acc']) * 100:.2f} points less "
            f"accurate on the test set.\n"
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
            f"Both models saw the same test photos, so we look only at the "
            f"{mc['discordant_pairs']} photos where exactly one of them is right. If the models "
            f"were equally good, each would be right on about half of these. The fine-tuned model "
            f"is right on **{mc['only_finetuned_correct']}** and the baseline on "
            f"**{mc['only_baseline_correct']}** (McNemar's test, "
            f"p = {mc['p_value_exact']:.5f}).\n"
        )
        overlap = analysis.get("imagenet_overlap", {})
        groups = overlap.get("groups", {})
        if groups:
            doc.add(
                "\n**Where the gain comes from.** ImageNet already contains many cat and dog "
                f"breeds: **{overlap['mapping_check']['n_with_imagenet_class']}** of our 37 have "
                f"their own ImageNet class and {overlap['mapping_check']['n_without']} do not. "
                "Splitting the test set along that line:\n"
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
                # The two judgement calls in the typed mapping.
                calls = [b for b, c in overlap.get("mapping", {}).items()
                         if c in ("American Staffordshire terrier", "Egyptian cat")]
                p_in = has_in["mcnemar"]["p_value_exact"]
                assert p_in > 0.05 > no_in["mcnemar"]["p_value_exact"]
                up, down = analysis["largest_gains"][0], analysis["largest_losses"][0]
                doc.add(
                    f"Fine-tuning helps mostly on the {no_in['n_breeds']} breeds ImageNet does not "
                    f"have. On the other {has_in['n_breeds']}, the gain is too small to separate "
                    f"from chance (p = {p_in:.3f}). Since "
                    f"{pct(has_in['n_images'] / analysis['test_set_size'], 0)} of the test photos "
                    f"show breeds ImageNet already has, the average gain is modest. We matched the "
                    f"breeds to ImageNet classes ourselves, and {number_word(len(calls))} matches were "
                    f"judgement calls. Not every breed improved: the largest gain is "
                    f"{up['breed'].replace('_', ' ')} (+{up['delta'] * 100:.0f} points) and the "
                    f"largest loss is {down['breed'].replace('_', ' ')} "
                    f"(−{-down['delta'] * 100:.0f} points).\n"
                )
        if optuna and base and fine:
            bc, fc = base["config"], fine["config"]
            if (bc["aug"], fc["aug"]) == ("standard", "light") and bc["label_smoothing"] \
                    and not fc["label_smoothing"] and fc["unfreeze"] == 1:
                doc.add(
                    "**Limitation.** The comparison is not perfectly matched. The fine-tuned model "
                    "also had tuned settings, with lighter augmentation and no label smoothing, so "
                    "part of the gain may come from those and not from unfreezing layer4. We did "
                    "not train a baseline with the same settings.\n"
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
        h = hier["hierarchy"]
        acc = hier["accuracy"]
        doc.add(
            f"**Results.** The hierarchical model reaches "
            f"{pct(acc['analyzer_final'])} breed accuracy on the test set, against "
            f"{pct(acc['analyzer_baseline'])} for the baseline and "
            f"{pct(fine['test']['breed_acc'])} for the flat model. The species head is right on "
            f"{pct(h['species_acc_explicit_head'])} of photos, but the species implied by the "
            f"predicted breed is already right on {pct(h['species_acc_implied_by_breed'])}. So the "
            f"head adds a line to the app's answer, not accuracy"
            + (", and it was not the best rejection score either" if ood
               and species_scores_between(ood) else "") + ".\n"
        )
        doc.table(["species accuracy on the test set", "value"],
                  [["from the species head", pct(h["species_acc_explicit_head"])],
                   ["implied by the predicted breed", pct(h["species_acc_implied_by_breed"])]])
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
            f"{proto['note'][0].upper() + proto['note'][1:]}. The non-pet images come from Places365 (Zhou et al., 2018) "
            f"and Flowers102 (Nilsback & Zisserman, 2008).\n"
        )
        doc.add(
            "*Why max-logit.* Softmax only compares the breeds with each other, so a photo unlike "
            "any pet can still get a high probability for one breed (Hendrycks & Gimpel, 2017). "
            "Max-logit looks at the size of the top raw score, which tends to be lower when nothing "
            "matches (Hendrycks et al., 2022). Energy is a smooth version of the same idea that "
            "uses all the scores (Liu et al., 2020). The two species scores also ask whether the "
            "photo looks like a cat or a dog at all. We compare the five by AUROC: the chance that "
            "a random pet scores higher than a random non-pet.\n"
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
            "The baseline is a classifier that accepts everything: it keeps every pet and lets in "
            "every non-pet. Flowers102 was not used to choose anything, so it is the fairest test. "
            "Scenery and flowers are easy to tell from pets, though. We did not measure other "
            "animals, which are the likeliest to be accepted by mistake.\n"
        )
        personal = ood.get("personal_photos") or []
        if personal:
            n_rej = sum(1 for p in personal if p["rejected"])
            by_file = {p["file"]: p for p in personal}
            thr = ood["selected"]["threshold"]
            # What each photo with a cat or a dog shows; the species is the true one.
            pets = (("content_06.jpg", "a dog, close up", "dog"),
                    ("content_10.jpg", "a black and white cat, close up, lying on its side", "cat"),
                    ("content_20.jpg", "a dog on a bench, small in the scene", "dog"))
            assert all(by_file[f]["rejected"] and by_file[f]["species_head"] == s
                       for f, _, s in pets) and n_rej == len(personal)
            first = load("eval20_first_evaluation.json")
            old_dog = next(p for p in first["personal_photos"]
                           if p["file"].startswith(first["kept_photos_new_to_old"]["content_06"]))
            doc.add(
                f"Finally, a qualitative check that never influenced any choice: the "
                f"{len(personal)} personal photos used for Part 2. **All {n_rej} are rejected "
                f"as not-a-pet.** For {len(personal) - len(pets)} of them (landscapes, streets, "
                f"people, food and a parrot) that is correct. The other {number_word(len(pets))} "
                f"do show a cat or a dog, so they are real errors:\n"
            )
            doc.table(["photo", "what it shows", "score", "threshold", "outcome", "species head"],
                      [[f, desc, num(by_file[f]["score"], 3), num(thr, 3), "rejected",
                        by_file[f]["species_head"] + " (correct)"] for f, desc, _ in pets])
            doc.add(
                f"The close-up dog only just misses. An earlier crop of the same photo scored "
                f"{old_dog['score']:.3f} and was accepted, so it is a borderline case. The other two "
                f"miss clearly. The dog on the bench is small and partly hidden, unlike the centred "
                f"portraits in Oxford-IIIT Pet. The cat fills the frame, so size does not explain it, "
                f"and we do not know the cause. The species head is right on all "
                f"{number_word(len(pets))}, but no breed gets a high enough score. "
                f"{number_word(len(pets)).capitalize()} photos are too few to estimate a rate, but "
                f"they show that keeping {pct(ood['heldout']['places_subset_b']['tpr'])} of the Oxford "
                f"test photos does not guarantee the same on our own. We did not change the threshold "
                f"after seeing this.\n"
            )


def part2(doc: Doc) -> None:
    doc.h(2, "Part 2 — Generative Engine")
    grid = load("style_baseline_grid.json")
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
        "Our version averages over the entries of the Gram matrix, unlike the formula in the "
        "lecture, so layers with more channels count less.\n"
        "* **What is optimised.** Only the pixels of the generated image. Every VGG-19 "
        "parameter has `requires_grad=False` and the network stays in `eval` mode; a unit "
        "test asserts both, and another asserts that gradient reaches the input pixels.\n"
        "* **Pooling.** Max-pooling is replaced by average pooling, which Gatys et al. "
        "report gives slightly more pleasing results.\n"
    )

    doc.h(3, "2.2 Tuning the baseline by visual inspection")
    import ast  # the limit on photo shape is read from load_tensor's default in src/nst.py
    pairs = grid["dev_pairs"] if grid else []
    n_gallery = len(json.loads((ROOT / "materials" / "styles" / "manifest.json").read_text()))
    # The photos were replaced once (see §2.5); the choices below were made with the first set.
    first = load("eval20_first_evaluation.json")
    n_kept = len(first["kept_photos_new_to_old"])
    nst_tree = ast.parse((ROOT / "src" / "nst.py").read_text())
    load_fn = next(n for n in nst_tree.body if isinstance(n, ast.FunctionDef) and n.name == "load_tensor")
    max_aspect = ast.literal_eval(load_fn.args.defaults[-1])
    doc.add(
        f"The development set is **{len(pairs)} fixed pairs** of Places365 scenes and paintings, "
        f"covering {len({p[1] for p in pairs})} of the {n_gallery} paintings. No final photo was "
        f"used for tuning. We did know our first set of final photos when choosing the kinds of "
        f"scenes, the paintings and the limit on photo shape (at most {max_aspect:g} times as long "
        f"as wide), and {n_kept} of those photos are still in today's set (§2.5). This affects both "
        f"methods equally.\n"
    )
    if grid:
        weights = sorted(grid["style_weights"])
        chosen_w = policy["baseline"]["style_weight"] if policy else None
        doc.add(f"The style weight was swept over {', '.join(pow10(w) for w in weights)} on "
                f"{len(grid['dev_pairs'])} fixed pairs, and "
                f"{pow10(chosen_w) if chosen_w else 'the baseline weight'} was chosen by visual "
                f"inspection of the development sweep.\n")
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
        # lr None in the policy means nst.py's own default for Adam
        import re
        lr = b.get("lr") or float(re.search(r"optim\.Adam\(\[canvas\], lr=([0-9.]+) if cfg\.lr is None",
                                            (ROOT / "src" / "nst.py").read_text()).group(1))
        doc.table(["setting", "value"],
                  [["resolution", f"{b['size']} px (short side resized, centre cropped)"],
                   ["optimisation steps", b["steps"]],
                   ["optimiser", f"{b['optimizer'].capitalize()}, learning rate {lr:g}"],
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

    doc.h(3, "2.3 The classifier and how it improves the pipeline")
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
        grid_n, val_tiles = sc_const["GRID"], sc_const["VAL_TILES_PER_PAINTING"]
        doc.add(
            f"**Task.** {clf['task']}.\n\n"
            f"**Training data.** Random crops of the 20 paintings "
            f"({sc_const['CROPS_PER_PAINTING']} per painting), plus a 21st 'photograph' class "
            f"made of crops of ordinary photographs, including Oxford-IIIT Pet training "
            f"images. None of them is a development photo or one of the 20 evaluation "
            f"photos.\n\n"
            f"**Model and training.** The classifier reuses the Part 1 model class: an "
            f"ImageNet-pretrained ResNet-18 with a new 21-way head, fine-tuned with only its "
            f"last block (`layer4`) unfrozen. AdamW (learning rate {tr['lr']:g} for the head, "
            f"{tr['backbone_lr']:g} for the backbone), cross-entropy with label smoothing "
            f"{smoothing:g}, batch {tr['batch_size']}, {len(clf['history'])} epochs, {size} px "
            f"crops with horizontal flips and mild colour jitter; training took about "
            f"{round(clf['minutes'])} minutes. To score a stylised output, it averages the "
            f"softmax over {view['crops']} fixed crops (the centre and the four corners, each "
            f"{pct(view['crop_frac'], 0)} of the image's side).\n\n"
            f"**Splits.** Each painting is cut into a {grid_n}×{grid_n} grid, and {val_tiles} of "
            f"its {grid_n ** 2} tiles are kept for validation. Crops are larger than tiles, so "
            f"training crops overlap the validation area, and the same split also chose the best "
            f"epoch. The validation accuracy below is therefore optimistic.\n\n"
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
            "stops the search from destroying the photograph to satisfy the first: SSIM "
            "compares the brightness, contrast and structure of two images; 1 means identical. The "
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
            doc.table(["profile"] + layers,
                      [[name] + [f"{profiles[name][l]:g}" for l in layers] for name in profiles])
            totals = {n: sum(w.values()) for n, w in profiles.items()}
            if totals["fine"] == totals["coarse"] > totals["uniform"]:
                doc.add(
                    f"The fine and coarse profiles add up to {totals['fine']:g} and not "
                    f"{totals['uniform']:g}, so they also make the style "
                    f"{(totals['fine'] / totals['uniform'] - 1) * 100:.0f}% stronger. We did not "
                    f"test the effect of this.\n"
                )

    doc.h(3, "2.4 The first design, and what replaced it")
    if not tuning:
        doc.missing("the enhancement tuning", "python -m src.tune_enhance render --style-weight ...")
    else:
        import math
        half = load("screening_validation.json")["schemes"]["short_run_100steps_at_384px"]
        sel = tuning["lambda_selection"]
        n_one = sum(len({c.split("x")[1] for c in v["picks"]}) == 1 for v in sel.values())
        assert 0.45 < half["mean_top1_agreement"] < 0.55 and n_one > len(sel) / 2
        mu = policy["enhancement"]["mu_ssim"]
        picks = [max(p["candidates"], key=lambda r: math.log(max(r["full_target_prob"], 1e-9))
                     + mu * r["ssim_content"])["candidate"] for p in tuning["pairs"]]
        doc.add(
            "We first painted each candidate for only 100 of the 300 steps and finished the best "
            "one. This picked the full run's winner only about half the time, so every candidate is "
            "now painted in full. Our first score also measured content loss relative to each "
            "photo's own baseline. At most of the settings we tried, that made the search choose the "
            "same style strength for every photo, so we replaced it with SSIM against the photo "
            "itself. Because SSIM is now part of the score, it is not evidence of quality. The main "
            "content measure in §2.5 is CLIP similarity, which uses a different network.\n"
        )
        doc.add(
            f"The weight μ = {mu:g} was set during development, and we did not record how it was "
            f"chosen. With it, the search chose {len({c.split('x')[1] for c in picks})} different "
            f"style strengths across the {len(picks)} development pairs. We have no evidence that "
            f"{mu:g} is the best value, so it is a limitation and not a tuned optimum.\n"
        )

    doc.h(3, "2.5 Final evaluation on 20 personal photographs")
    n_photos = len(json.loads((ROOT / "eval" / "content20_manifest.json").read_text()))
    doc.add(f"The {n_photos} photos are our own, used with the consent of everyone shown.\n")
    if not ev:
        doc.missing("the final evaluation", "python -m src.run_eval20")
        return
    proto = ev["protocol"]
    comp = ev["compute"]
    first = load("eval20_first_evaluation.json")
    freeze = load("FREEZE.json")
    n_frozen_files = len(freeze["files"])
    n_kept = len(first["kept_photos_new_to_old"])
    fs = first["summary"]

    def first_line(name: str) -> str:
        r = fs[name]
        return (f"better on {r['improved_on_n_images']}/{len(first['photo_sizes'])}, "
                f"p = {r['sign_test']['p_value']:.4f}")

    doc.add(
        f"**This is our second photo set.** We first ran this evaluation on 9 December with 20 "
        f"other photos. Then we noticed that {first['n_with_black_bars']} of them were phone "
        f"screenshots with black bars, which were painted and scored too, and that two showed the "
        f"same scene. So we replaced the set: {n_kept} photos were kept, without the bars and with "
        f"the same paintings, and {n_photos - n_kept} are new. We had already seen the first results, "
        f"so the {n_kept} kept photos are not fully unseen. All photos and pairs were fixed before "
        f"painting, the method was not changed because of the first results, and all {n_photos} were "
        f"painted again, once. The first set gave: CLIP similarity to the photo, "
        f"{first_line('clip_content_sim')}; colour distance to the painting, "
        f"{first_line('colour_emd_style')}.\n"
    )
    doc.add(
        f"**What was frozen.** The baseline, the style classifier, μ, the candidate set, the "
        f"photos and the pairs were fixed before this run. `reports/FREEZE.json` holds a SHA-256 "
        f"digest of {n_frozen_files} files with the time and the git commit. The only thing that "
        f"varies per image is which candidate the search picks, and that is automatic.\n\n"
        f"One thing differs from development: after the first evaluation we corrected the border "
        f"handling in our SSIM function, which moved mean SSIM by about 0.005. All results below use "
        f"the corrected version, but μ was set with the old one and we did not set it again.\n\n"
        f"**Content.** {proto['n_content']} personal photographs that were not used to "
        f"train or tune any model or setting (see §2.2 for the choices they did "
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
        f"setting — the thing that killed the first objective in §2.4 — but it says nothing "
        f"about whether the choices were *good* ones, which is what §2.5's metrics and "
        f"§2.6 address. On {chosen_profiles.count(top_profile)} of the "
        f"{len(chosen_profiles)} it picked the same layer profile (`{top_profile}`), and "
        f"that concentration is our main explanation for the result (§2.6).\n"
    )

    doc.h(3, "2.6 Discussion — what the enhancement actually achieved")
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
        f"cheaper variant would need a screening scheme that actually transfers, which §2.4 "
        f"shows none of the obvious ones do.\n"
    )
    doc.add(
        "**What survives.** The parts that can be checked independently of the objective do "
        "work: the style transfer itself is implemented from scratch and covered by unit "
        "tests, the freeze held for the evaluation run, and the "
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
        "That matters for one component of the improvement.\n"
    )
    doc.table(["split", "queries", "role"],
              [["dev", setup["splits"]["dev"], "develop and select (see §3.3 for how)"],
               ["test", setup["splits"]["test"], "first held-out split (see 3.3)"],
               ["final", setup["splits"]["final"], "main held-out split"]])
    doc.add("**Metrics.** Precision@1, Precision@5, nDCG@5, mean reciprocal rank and mean "
            "average precision, averaged over queries. nDCG@5 rewards putting the most relevant "
            "paintings near the top of the first five.\n")

    doc.h(3, "3.2 Baseline and the improvement")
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
        "3. *Trained rankers.* We also tried two small rankers. One mixes four similarity scores "
        "using 4 weights, and the other re-weights CLIP's 512 dimensions. Both were trained with a "
        "pairwise hinge loss, which pushes relevant paintings above non-relevant ones. Under "
        "cross-validation, neither beat plain CLIP.\n"
    )
    cv = fb["dev_cv"]
    assert all(cv[k]["ndcg_at_5"] < cv["baseline"]["ndcg_at_5"]
               for k in ("fusion_ranker", "diagonal_head_512"))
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
    if gap:
        doc.add(
            f"We first chose the improvement by its score on the development queries, which picked "
            f"the {gap['n_parameters']}-weight ranker. In the saved run, the same design scores "
            f"{num(gap['in_sample_dev_ndcg_at_5'], 3)} on the {gap['n_training_queries']} queries it "
            f"was trained on, but only {num(gap['cross_validated_dev_ndcg_at_5'], 3)} with "
            f"{folds}-fold cross-validation (train on "
            f"{gap['n_training_queries'] * (folds - 1) // folds} queries, score the other "
            f"{gap['n_training_queries'] // folds}, and rotate). It had mostly memorised the "
            f"queries. We switched to cross-validation for the trained rankers and added "
            f"{setup['splits']['final']} new queries. The `test` split had already been scored under "
            f"the old rule, so `final` is the main result. In the reported run, the configuration "
            f"was chosen before either split was scored.\n\n"
            f"The tag weight is the best of {n_tw} values on these same development queries, and "
            f"weight 0 is plain prompt ensembling. So its small lead "
            f"({num(cv['ensemble_tag_blend']['ndcg_at_5'], 3)} against "
            f"{num(cv['prompt_ensemble']['ndcg_at_5'], 3)}) is not evidence that the tags help.\n"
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
    block = fb["heldout"]["final"]
    boot = {s: {m: v["bootstrap"] for m, v in an["splits"][s]["metrics"].items()}
            for s in ("test", "final")} if an else {}
    doc.add("\n**`final` split** (main held-out result)\n")
    rows = []
    for metric in ("p_at_1", "p_at_5", "ndcg_at_5", "mrr", "ap"):
        ci = boot.get("final", {}).get(metric)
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

    if an:
        def signed(x: float) -> str:
            return f"{x:+.3f}".replace("-", "−")

        tb, ti = fb["heldout"]["test"]["baseline"], fb["heldout"]["test"]["improved"]
        nd_test, nd_final = boot["test"]["ndcg_at_5"], boot["final"]["ndcg_at_5"]
        excl = [(s, m) for s in boot for m, v in boot[s].items() if v["excludes_zero"]]
        others = [v["bootstrap_difference"] for k, v in an["components_on_final_split"].items()
                  if k != chosen.get("name")]
        assert excl == [("final", "ap")] and tb["p_at_1"] == ti["p_at_1"]
        assert all(v["lo"] <= 0 for v in others)
        doc.add(
            f"The intervals come from a bootstrap: we redraw the {nd_final['n']} queries with "
            f"replacement {nd_final['iterations']:,} times and take the middle "
            f"{pct(nd_final['confidence'], 0)} of the average gains.\n"
        )
        doc.add(
            f"On `test`, the less clean split (§3.3), nDCG@5 went from {num(tb['ndcg_at_5'], 3)} to "
            f"{num(ti['ndcg_at_5'], 3)} (95% interval {signed(nd_test['lo'])} to "
            f"{signed(nd_test['hi'])}), P@5 from {num(tb['p_at_5'], 3)} to {num(ti['p_at_5'], 3)}, "
            f"and P@1 did not change.\n\n"
            f"nDCG@5 rose by {num(nd_final['mean'], 3)} on `final` and fell by "
            f"{num(-nd_test['mean'], 3)} on `test`. Both intervals include zero, so with "
            f"{nd_final['n']} queries per split we cannot show a reliable improvement. Only AP on "
            f"`final` excludes zero, and with {sum(len(v) for v in boot.values())} intervals one such "
            f"result can happen by chance. None of the other candidates had an nDCG@5 interval above "
            f"zero on `final` either.\n"
        )

    doc.h(3, "3.5 Successes, failures and limitations")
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
    doc.add(
        "**Integration notes.** Models load only when a tab needs them, so the app opens quickly. "
        "The app sends the painting's title, and the engine maps it back to the file.\n"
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
    doc.add(
        "Positive Δ CLIP content is better; positive Δ colour distance is worse. Each Δ "
        "is the enhancement minus the baseline.\n\n"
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
