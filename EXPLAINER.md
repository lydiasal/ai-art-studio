# AI Art Studio — what it is, how the code fits together, and what every file is for

Written as defence preparation. Three sections:

1. [What the project is](#1-what-the-project-is) — the brief in plain language
2. [How the code fits together](#2-how-the-code-fits-together) — the map
3. [Every artefact, explained](#3-every-artefact-explained) — what each output file is and why it exists

A fourth section, [the art effect](#4-the-art-effect--how-a-photo-actually-becomes-a-painting),
walks through how a photograph actually turns into a painting, step by step.

---

## 1. What the project is

### The story the assignment tells

You are an ML engineering team at a creative-tech startup. The company is shipping a
web app called **AI Art Studio**. Someone else already built the front end — the
buttons, the uploaders, the gallery of paintings. What does not exist is the part
that thinks. Your job is to build the **inference engine**: the deep-learning models
that the buttons call.

That framing matters because it dictates the shape of the work. You are not writing a
paper. You are filling in an empty class, `ArtEngine`, whose method signatures are
already fixed by a UI you are not allowed to change. Every model you train has to end
up behind one of those methods.

### What a user actually does in the app

Three things, which are the three graded parts:

| The user... | ...and the app answers | Part |
| --- | --- | --- |
| uploads a photo and asks "what is in this?" | "a Havanese — a dog — 79% confident", or "that is not a cat or dog" | 1 |
| picks a painting and presses **Generate** | the photo repainted in that painting's style | 2 |
| types *"a dark gloomy nightclub"* | the paintings that best match that description, ranked | 3 |

### The three parts as problems, not as techniques

**Part 1 — the Smart Subject Analyzer.** An image classifier, but the interesting
constraint is a comparison, not an accuracy number. You must train the *same*
backbone twice — once with the pretrained weights frozen so only a new head learns,
once with part of the backbone unfrozen and learning too — and show what the second
buys you over the first on data neither has seen. Then you must add an **extension**
that makes the task harder in some chosen direction.

Our dataset is **Oxford-IIIT Pet**: 37 cat and dog breeds. Chosen because telling a
Birman from a Ragdoll is genuinely hard, so there is room for fine-tuning to help.
Our extension is **hierarchical classification with open-set rejection**: the model
predicts species *and* breed, and — crucially for an app that accepts any photo — it
can answer *"none of my 37 classes"* instead of confidently calling a waterfall a
Sphynx.

**Part 2 — the Generative Engine.** Neural style transfer, implemented from scratch
by the 2016 Gatys method. The twist the assignment adds: after you have a working
baseline tuned by eye, you must **train a classifier and use it to improve the
pipeline**. Then evaluate baseline against improved on 20 of your own photographs
that were never used while developing anything.

**Part 3 — the Semantic Curator.** Use a pretrained **CLIP** model — a network that
embeds images and text into the same space — to let a user find a painting by
describing it. Measure how good raw CLIP is, improve it, and prove the improvement on
queries you held back.

### The honest one-paragraph summary of results

Part 1 worked: fine-tuning took test accuracy from 88.7% to 90.5%, and the per-class
analysis showed *why* the gain is modest — 25 of the 37 breeds are already ImageNet
classes, so the frozen features were pre-built for them; essentially all the
improvement is on the 12 breeds ImageNet lacks. The rejection extension cut false
accepts from 16.2% to 2.0%. Part 3 worked: retrieval improved from 0.723 to 0.784
nDCG@5, though the confidence intervals are wide at 20 queries. **Part 2's
enhancement did not work**, and the most valuable thing in the project is the
diagnosis of why — see [§4.5](#45-why-the-enhancement-failed-the-interesting-part).

---

## 2. How the code fits together

### The one idea that organises everything

> **Training and inference are separated by files on disk.**

Nothing in `src/` is imported by the running app. Training scripts write *artefacts*
(`.pt` weights, `.json` settings) into `student/checkpoints/`. The app reads those
artefacts and runs them. That is the entire interface between the two halves.

This is not decoration. It is what makes the "frozen before evaluation" claim
checkable: if the procedure lives in files, you can hash the files.

### The layer diagram

```
┌──────────────────────────────────────────────────────────────────────┐
│  student/app.py          THE UI — supplied by the course, UNMODIFIED │
│  Streamlit. Draws tabs, uploaders, the painting gallery, buttons.    │
│  Knows nothing about models. Only calls methods on ArtEngine and     │
│  displays whatever dictionary comes back.                            │
└───────────────────────────────┬──────────────────────────────────────┘
                                │  calls  analyze_subject / stylize /
                                │         generate / match_style /
                                │         model_card / describe_device
┌───────────────────────────────▼──────────────────────────────────────┐
│  student/engine.py       THE ADAPTER — this is "our" file            │
│  class ArtEngine. Loads checkpoints lazily, runs inference,          │
│  shapes results into the dicts app.py expects. NEVER trains.         │
└───────────────────────────────┬──────────────────────────────────────┘
                                │  imports
┌───────────────────────────────▼──────────────────────────────────────┐
│  src/                    THE LIBRARY + THE EXPERIMENTS               │
│  Model definitions, the style-transfer engine, metrics, and the      │
│  scripts that trained everything and wrote the report.               │
└───────────────────────────────┬──────────────────────────────────────┘
                                │  reads / writes
┌───────────────────────────────▼──────────────────────────────────────┐
│  data/  student/checkpoints/  reports/   eval/                       │
│  datasets │ trained weights  │ results  │ the frozen 20 photos       │
└──────────────────────────────────────────────────────────────────────┘
```

### Reading the layers bottom-up

**`src/` splits into three kinds of file.** Knowing which kind you are looking at
makes the folder legible:

| Kind | Files | What it is |
| --- | --- | --- |
| **Library** — imported by others, no side effects | `device.py`, `models.py`, `nst.py`, `data_pets.py`, `metrics_style.py`, `curator.py`, `enhance.py`, `style_classifier.py` | Definitions. A model class, the NST engine, a metric. |
| **Experiment** — run once, writes a result | `train_analyzer.py`, `tune_analyzer.py`, `calibrate_ood.py`, `tune_style.py`, `compare_optimizers.py`, `tune_enhance.py`, `validate_screening.py`, `run_eval20.py`, `run_feature_b.py`, `preference_study.py` | A script with a `main()`. Reads data, trains or measures, writes JSON into `reports/`. |
| **Reporting** — turns results into the deliverable | `analysis_part1.py`, `analysis_part3.py`, `build_figures.py`, `build_report.py`, `freeze_evidence.py`, `split_sheet.py` | Reads the JSON the experiments wrote, produces tables, figures, and the report itself. |

The reporting layer is why **no number in the report is typed by hand**. `build_report.py`
reads `reports/*.json` and formats it. If an experiment is re-run, the report changes
automatically. That property is worth stating at the defence.

### The three pipelines, as data flow

Each part is a chain from raw data to a method on `ArtEngine`. Follow the arrows.

#### Part 1 — the classifier

```
Oxford-IIIT Pet (downloaded by torchvision)
        │
        ▼
src/data_pets.py ──── builds the splits.
        │             • perceptual-hashes every image (dHash)
        │             • unions near-duplicates into groups
        │             • splits over GROUPS, never over images
        │             → data/pets_splits.json
        │             → reports/pets_dataset_stats.json  (the EDA record)
        ▼
src/models.py ─────── class Analyzer: a ResNet backbone + head(s).
        │             unfreeze=0 → frozen baseline.  unfreeze=1 → layer4 trains.
        │             hierarchical=True → adds a second head for species.
        │             Keeps frozen BatchNorm in eval mode (see §2 note below).
        ▼
src/train_analyzer.py ─ the training loop. Logs to W&B. Saves:
        │               student/checkpoints/<name>.pt
        │               student/checkpoints/<name>_test_logits.pt   ← kept for later stats
        │               reports/<name>_result.json
        ▼
src/tune_analyzer.py ── Optuna. Each trial calls train_analyzer.train().
        │               Optimises VALIDATION accuracy only. 30 trials, 17 pruned.
        │               → reports/optuna_analyzer.json
        │               --retrain-best retrains the winner and saves it
        ▼
src/calibrate_ood.py ── the rejection threshold.
        │               in-distribution = Pet validation
        │               out-of-distribution = Places365 subset A (for choosing)
        │                                     Places365 subset B + Flowers102 (for reporting)
        │               → student/checkpoints/ood.json   ← the app reads this
        │               → reports/ood_calibration.json
        ▼
src/analysis_part1.py ─ the statistics. McNemar's test on the two models' paired
                        predictions, per-class deltas, and the ImageNet-overlap split.
                        → reports/part1_analysis.json
                        ↓
            ArtEngine.analyze_subject()
```

> **The BatchNorm detail, because an examiner may ask.** A "frozen" backbone whose
> BatchNorm layers are left in training mode keeps updating its running mean and
> variance from your pet images. The weights are frozen but the normalisation
> statistics are not, so the model keeps adapting and your baseline is not a baseline.
> `Analyzer.train()` is overridden to force frozen BatchNorm layers back into `eval`
> mode. One test asserts it.

#### Part 2 — the style transfer

```
materials/styles/  (20 public-domain paintings, shipped with the starter)
data/dev_content/  (14 Places365 photographs — the DEVELOPMENT set)
eval/content20/    (your 20 personal photos — FROZEN, touched once at the end)
        │
        ▼
src/nst.py ─────────── the Gatys engine.
        │               VGGFeatures: frozen VGG-19 with forward HOOKS on named convs.
        │               gram_matrix(), content loss, style loss, the optimisation loop.
        │               StyleConfig: one complete reproducible setting.
        ▼
src/compare_optimizers.py ─ asks "L-BFGS or Adam?" Found L-BFGS non-monotonic in the
        │                    style weight. → reports/optimizer_comparison.json
        ▼
src/tune_style.py ──── renders a style-weight sweep over the dev set so a HUMAN can
        │               look at it and choose. This is the assignment's "tune by
        │               visual inspection" step.
        │               `freeze` writes the chosen settings:
        │               → student/checkpoints/style_policy.json   ← the app reads this
        ▼
src/style_classifier.py ─ trains the Part-2 classifier: 21 classes = the 20 paintings
        │                  + "photograph". Trained on random crops, with a 4×4 tile
        │                  split per painting so validation crops are from regions
        │                  never trained on.
        │                  → student/checkpoints/style_classifier.pt
        ▼
src/enhance.py ─────── the Enhancer: the frozen candidate search.
        │               9 candidates = 3 style-weight multipliers × 3 layer profiles.
        │               Scores each with  J = log p(target painting) + μ·SSIM
        │               Returns the best.
        ▼
src/tune_enhance.py ── fixes μ on the DEV set, using criteria outside J.
src/validate_screening.py ─ tested whether candidates could be screened cheaply. No.
        │               → reports/enhance_tuning.json, screening_validation.json
        ▼
src/freeze_evidence.py ─ SHA-256 + timestamp of everything, BEFORE the next step.
        │                 → reports/FREEZE*.json
        ▼
src/run_eval20.py ──── the one scripted run over your 20 photos. Baseline vs enhanced,
        │               same resolution, same steps. Metrics from metrics_style.py.
        │               → reports/eval20_results.json
        │               → reports/eval20_pairs/*.json  (per-pair, written as it goes)
        │               → reports/figures/eval20/*     (the visual appendix)
        ▼
src/preference_study.py ─ builds the blinded human study from those outputs.
                          ↓
            ArtEngine.stylize()   and   ArtEngine.generate()
```

#### Part 3 — the curator

```
materials/styles/manifest.json   (the 20 paintings + their curator tags)
eval/feature_b_queries.json      (60 hand-written queries with graded relevance)
        │
        ▼
src/curator.py ─────── Clip wrapper + Curator (scoring) + ranking metrics
        │               (nDCG, MRR, MAP) + the two learnable rankers +
        │               cross_validate().
        ▼
src/run_feature_b.py ─ the experiment. Selects the improvement by 5-fold CV INSIDE
        │               the dev split, then scores the held-out splits once.
        │               → student/checkpoints/curator.pt   ← the app reads this
        │               → reports/feature_b_results.json
        ▼
src/analysis_part3.py ─ bootstrap confidence intervals + the tag-overlap confound test.
                        → reports/part3_analysis.json
                        ↓
            ArtEngine.match_style()
```

### How `engine.py` connects to all of it

`ArtEngine` is deliberately thin. Its job is **load, run, shape**. Three mechanisms
are worth understanding:

**1. Lazy loading.** Loading VGG-19, CLIP and two ResNets at startup made the app
unpleasant to open. Each model is behind a `@property` that loads on first use:

```python
@property
def transfer(self):
    if self._transfer is None:
        from src.nst import StyleTransfer
        self._transfer = StyleTransfer(self.device, ...)
    return self._transfer
```

Open the Subject tab and only the classifier loads. Never press Generate and VGG-19
is never read from disk.

**2. `style_policy` — the dictionary the sidebar reads.** `app.py` draws its number
inputs from `engine.style_policy`, so the UI's defaults *are* our frozen baseline.
Setting `enhancement["uses_search"] = True` is what makes the UI show a "Search
trials" slider and pass `trials=` into `generate`.

**3. The fallback contract.** `app.py` treats exceptions differently:
`NotImplementedError` → a polite "not implemented yet"; `ValueError` → "check the
input"; anything else → a full traceback on the page. So `generate(mode="enhanced")`
wraps its search in `try/except`, and on any failure returns the **baseline image**
with `mode="baseline_fallback"` and a `fallback_reason`. The user always gets a
picture. A test asserts this by passing in a painting the classifier has never seen.

### The test suite, and what it is really protecting

`tests/run_tests.py` — 49 tests, no pytest (not in the course environment), six groups:

| Group | Protects |
| --- | --- |
| `math` | That the metrics are the metrics. Gram matrix symmetry and scale, nDCG against hand-computed values, SSIM's properties (bounded, symmetric, falls monotonically under noise), colour-EMD against closed-form cases, AUROC against known inputs, and that the engine's open-set score equals the calibration script's for all five variants. |
| `nst` | That the style transfer is what it claims. Hooks fire for exactly the requested layers, the backbone cannot receive gradient but the pixels can, losses fall, a zero style weight leaves the photo alone, repeat runs match, aspect ratio is preserved. |
| `data` | **Data discipline.** Splits disjoint, duplicate groups intact, and — the important one — that none of your 20 photos can reach any training path. |
| `model` | Freezing behaviour, frozen BatchNorm staying in eval, the candidate set being the documented nine, and the search returning the candidate with the best objective. |
| `engine` | The UI contract: every key `app.py` reads, the rejection shape, the fallback path. |
| `app` | The real Streamlit app, driven headlessly: it starts, renders every tab, and the Subject and Curator flows run end to end. |

`tests/smoke_mps.py` is separate: it checks the nine Apple-GPU operations the project
depends on and prints measured timings. Run it first on a new machine.

---

## 3. Every artefact, explained

### `student/checkpoints/` — what the app loads

| File | What it is | Written by |
| --- | --- | --- |
| `analyzer_baseline.pt` | The frozen-backbone baseline. Kept for the comparison, not used by the app. | `train_analyzer.py` |
| `analyzer_finetune.pt` | The flat 37-class fine-tuned model. **This is the one the graded comparison uses** — validation preferred it. | `tune_analyzer.py --retrain-best` |
| `analyzer_final.pt` | The hierarchical model (species + breed). **This is the one the app loads**, because it gives the UI two levels and a second rejection signal, at a cost of 0.57 points of breed accuracy. | `tune_analyzer.py --retrain-best --hierarchical` |
| `*_test_logits.pt` | The raw per-image predictions on the test set. Saved so McNemar's test and the per-class analysis can be run later without re-evaluating. | `train_analyzer.py` |
| `ood.json` | The rejection rule: which score, and the threshold. | `calibrate_ood.py` |
| `style_classifier.pt` | The 21-way painting/photograph patch classifier. | `style_classifier.py` |
| `style_policy.json` | **The frozen Part-2 settings.** The baseline (300 Adam steps, 384 px, style weight 1e6, conv4_2 content layer...) and the enhancement (9 candidates, μ=16). The app's sidebar defaults come from here. | `tune_style.py freeze` |
| `curator.pt` | CLIP gallery embeddings plus the chosen retrieval configuration. | `run_feature_b.py` |

### `reports/` — the evidence

**The deliverable itself**

| File | What it is |
| --- | --- |
| `REPORT.pdf` | **The submission.** 44 pages, generated from `REPORT.html`. |
| `REPORT.html` | Self-contained — all 36 figures embedded as base64, print CSS included. This is what became the PDF. |
| `REPORT.md` | The same report in Markdown, for reading and diffing. |

**Part 1 evidence**

| File | What it answers |
| --- | --- |
| `pets_dataset_stats.json` | The assignment's "record the dataset source, class distribution and split sizes". Includes the duplicate-group audit. |
| `analyzer_{baseline,finetune,final}_result.json` | Per-epoch history, best validation, final test metrics, wall-clock for each model. |
| `optuna_analyzer.json` | The full search: space, sampler, pruner, every trial's parameters and value, the winner. |
| `part1_analysis.json` | The graded comparison's statistics: McNemar, per-class deltas, confusable pairs, the ImageNet-overlap split. |
| `part1_analysis_hierarchical.json` | The same for the hierarchical model, plus the species-head-versus-implied-species comparison. |
| `ood_calibration.json` | The rejection protocol, all five scores compared, held-out results, and the per-photo scores on your 20 (qualitative only). |

**Part 2 evidence**

| File | What it answers |
| --- | --- |
| `optimizer_comparison.json` | Why Adam and not L-BFGS: the monotonicity violations, with timings. |
| `style_baseline_grid.json` | The visual-inspection sweep — every render's losses and metrics. |
| `style_classifier.json` | The Part-2 classifier's task, training data, splits and validation performance. |
| `enhance_tuning.json` | All 9 candidates × 6 dev pairs at both budgets. The basis for choosing μ and for rejecting the screening stage. |
| `screening_validation.json` | Three screening schemes measured against the full run. None adequate. |
| `human_candidate_picks.json` | A human's pick of the best candidate per dev pair, used as a non-circular target for μ. |
| `eval20_results.json` | **The headline result.** Protocol, per-pair metrics, search traces, compute, and the summary with direction-aware sign tests. |
| `eval20_pairs/*.json` | One file per photograph, written as it finished. This is why a crash in the summary code could not throw away 83 minutes of painting. |
| `FREEZE*.json` | Four timestamped SHA-256 records. Diffing them proves which artefacts changed when. See below. |
| `preference_study/` | The corrected, balanced blinded study: sheets, blank ballots, instructions, hidden key. **Not yet run.** |
| `preference_study_attempt1/` | The discarded first attempt, kept as evidence: its key, its ballot, its results. |

**The four FREEZE files, because they confused even me**

| File | The moment it captures |
| --- | --- |
| `FREEZE_before_eval_attempt1.json` | Before the first evaluation run — which painted all 20 photos, then crashed in its own summary code. |
| `FREEZE_before_eval.json` (= `FREEZE.json`) | Before the evaluation that is actually reported. Only `run_eval20.py` differs from the record above. |
| `FREEZE_after_analysis.json` | After the summary was fixed. |
| `FREEZE_after_review_fixes.json` | After the external code review. Three files differ — all reporting or Part-1 — and **every artefact Part 2 depends on is byte-identical**. |

`python -m src.freeze_evidence --verify` re-checks the current state against `FREEZE.json`.

**Part 3 evidence**

| File | What it answers |
| --- | --- |
| `feature_b_results.json` | Cross-validated development scores for every configuration, the grids, the chosen setting, and both held-out splits with per-query detail. Also records the protocol error. |
| `part3_analysis.json` | Bootstrap confidence intervals per split, the component ablation, and the tag-overlap confound test. |

**Figures** — 16 top-level plus three folders (`eval20/` the 20 side-by-sides and 4 appendix
sheets, `style_grid/` the visual-tuning strips, `candidate_sheets/` the 9-candidate sheets).
All generated by `build_figures.py` from the JSON. None drawn by hand.

### `eval/` — the protected data

| File | Why it matters |
| --- | --- |
| `content20/` | Your 20 photographs. Read by exactly one script, `run_eval20.py`. Git-ignored, because they are personal. |
| `content20_manifest.json` | Their sizes, dimensions and SHA-1 digests — so the set is provably the same set. |
| `feature_b_queries.json` | The 60 queries with graded relevance, split dev / test / final, plus a note recording why the third split exists. |

---

## 4. The art effect — how a photo actually becomes a painting

This is the part most worth being able to explain out loud.

### 4.1 The central idea

A convolutional network trained to recognise objects learns, as a side effect, a
useful language for describing images. Early layers respond to edges, colours and
small textures; deep layers respond to larger shapes and object parts.

Gatys' insight was that **content and style live in different summaries of those
same activations**:

- **Content** is *what is where*. So keep the activations with their spatial
  positions intact.
- **Style** is *what co-occurs, regardless of where*. So average over position and
  keep only the correlations between feature channels.

### 4.2 The Gram matrix, concretely

Take one layer's output: `C` feature maps, each `H × W`. Flatten each map into a
vector and stack them into a matrix `F` of shape `C × HW`. Then

```
G = F · Fᵀ / (C · H · W)
```

`G` is `C × C`. Entry `G[i,j]` is the average, over every spatial position, of
feature `i` times feature `j`.

That averaging is the whole trick: **position is thrown away**. What remains is "when
this network looks at this image, which features tend to fire together" — which
brush-like strokes co-occur with which colours. Two images with the same Gram
matrices have the same texture statistics even if they depict entirely different
scenes.

Mathematically this is matching the *second moments* of the feature distribution — a
moment-matching objective between two distributions of image patches, not a
comparison of two pictures.

### 4.3 The optimisation

Here is the part that surprises people: **we do not train a network to paint.** We
train the *picture*.

1. Start with a canvas. Ours starts as a copy of the content photograph.
2. Push the canvas through frozen VGG-19. Push the content photo through too, and the
   painting.
3. Compute two losses:
   - **content loss** = mean squared error between canvas activations and photo
     activations at `conv4_2`.
   - **style loss** = weighted sum, over `conv1_1, conv2_1, conv3_1, conv4_1,
     conv5_1`, of the mean squared error between the canvas's Gram matrix and the
     painting's.
4. Backpropagate — not into the network's weights, which never change, but all the
   way back into **the canvas's pixels**.
5. Take a gradient step on the pixels. Clamp back to a valid image. Repeat 300 times.

The network is a fixed measuring instrument. The pixels are the only variable.

```
       ┌──────── frozen VGG-19, weights never updated ────────┐
canvas ─┤ conv1_1 ─ conv2_1 ─ conv3_1 ─ conv4_1/4_2 ─ conv5_1 ├─► activations
   ▲    └──────────────────────────────────────────────────────┘        │
   │                                                                    ▼
   │                                              content loss  +  style loss
   └──────────────── gradient flows back to the PIXELS ◄────────────────┘
```

In the code: `VGGFeatures` registers a `forward_hook` on each named convolution, so
one forward pass collects every activation the losses need. `requires_grad_(False)`
on every VGG parameter guarantees the backbone cannot learn; `canvas.requires_grad_(True)`
makes the image the thing that does.

### 4.4 The style weight is the dial that matters

The two losses fight. `total = content_weight · content_loss + style_weight · style_loss`.
Sweeping the style weight across four orders of magnitude on the development set:

| style weight | what you see |
| --- | --- |
| 10⁴ | a recoloured photograph |
| 10⁵ | the palette arrives, structure untouched |
| **10⁶** | **the painting's brushwork and palette are unmistakable, the subject fully legible — chosen** |
| 10⁷ | stronger, but architecture starts to warp |
| 10⁸ | texture overwhelms content; edges break up |

The assignment requires this to be chosen **by looking**, which is what
`reports/figures/style_grid/` is for.

### 4.5 Why the enhancement failed — the interesting part

The assignment asks for a classifier that improves the pipeline. Ours works like
this: paint nine variants of the image (three style weights × three *layer profiles*,
which redistribute weight between shallow and deep style layers), score each with

```
J = log p(target painting | output)  +  μ · SSIM(output, photo)
```

and keep the best. The first term is a classifier asking *"did this actually become
that painting?"*; the second stops the search destroying the photo to satisfy the
first.

On your 20 photographs it made colour match **significantly worse** and left content
unchanged, at 9× the compute. The diagnosis is the project's best finding, and it is
a three-step argument:

1. The search picked the **`coarse`** profile on **17 of 20** photographs. `coarse`
   down-weights `conv1_1` to 0.25 and raises the deep layers.
2. **Colour is a shallow-layer statistic.** The Gram matrix of `conv1_1` is close to a
   colour-covariance matrix. Suppress `conv1_1` and you stop transferring the palette,
   while deep-layer matching preserves the photo's structure — which is exactly what
   SSIM rewards.
3. **Nothing in `J` defends colour.** Our SSIM is computed on luminance only, so it is
   literally blind to colour. And the painting classifier can identify which of twenty
   paintings a patch came from using texture alone, so it does not need the palette to
   match either.

So the objective contained no term that valued colour, and the search spent the
palette to buy structure. The clincher: the **only two** photographs where colour
improved are the **only two** where the search chose the `fine` profile — the one
profile that *raises* early-layer weights.

The lesson generalises: *combining a colour-blind content term with a colour-invariant
classifier gives a search over style-layer weights no reason to preserve colour.*

### 4.6 What the user sees in the app

Press **Generate** and `app.py` calls `engine.generate(mode="enhanced")`. The engine
loads the frozen policy, paints nine candidates, scores them, returns the winner plus
its metadata. Tick "also run the baseline" and it does the whole thing twice and shows
them side by side — which, given the result above, is the honest way to ship it: the
user decides.

---

## Quick reference — if someone asks "where is X?"

| Question | File |
| --- | --- |
| How are the splits made? | `src/data_pets.py` → `build_splits()` |
| Where are the forward hooks? | `src/nst.py` → `VGGFeatures.__init__` |
| Where is the Gram matrix? | `src/nst.py` → `gram_matrix()` |
| What exactly is frozen? | `student/checkpoints/style_policy.json` |
| Where is the candidate search? | `src/enhance.py` → `Enhancer.enhance()` |
| Which metrics are "outside the objective"? | `src/metrics_style.py` → `METRIC_BETTER` |
| How is the rejection threshold chosen? | `src/calibrate_ood.py` → `threshold_at_tpr()` |
| Where is the Part-3 protocol fix? | `src/curator.py` → `cross_validate()` |
| How do I re-run everything? | `./run_all.sh` |
| How do I check nothing changed? | `python -m src.freeze_evidence --verify` |
