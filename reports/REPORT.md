# AI Art Studio — Introduction to Deep Learning, final project

*Report generated 2026-12-09*


## What was built

Three models behind the AI Art Studio app, plugged into the assignment's unmodified Streamlit UI through the `ArtEngine` class:

1. **Smart Subject Analyzer** — a 37-class cat and dog breed classifier on Oxford-IIIT Pet, compared as a frozen-backbone baseline against an Optuna-tuned fine-tuned model on the same held-out test set. The extension combines hierarchical classification (species → breed) with **open-set rejection**, so an uploaded photo that is not a pet is refused instead of being given a breed.
2. **Generative Engine** — Gatys neural style transfer implemented from scratch with PyTorch forward hooks on VGG-19, a baseline chosen by visual inspection on a separate development set, and a classifier-guided enhancement that searches a fixed candidate set per image. The enhancement turns out to be a **trade-off rather than an improvement**: on the 20 held-out photographs it significantly improves structural fidelity to the photograph and significantly worsens colour fidelity to the painting, at nine times the computation. §2.9 identifies the cause in the objective's own construction.
3. **Feature B, Semantic Curator** — CLIP text-to-painting retrieval over the 20-painting gallery, with an improvement evaluated against raw CLIP on held-out queries.

Everything was trained and evaluated on a single Apple Silicon laptop using the PyTorch **MPS** backend (mps — Apple M3 Pro (36 GiB unified memory)); there was no CUDA GPU. MPS does not support float64, so all computation is float32. Only packages from the course environment were used, which is why the perceptual metrics in Part 2 are implemented directly rather than taken from `scikit-image` or `torchmetrics`.


## Part 1 — Smart Subject Analyzer


### 1.1 Dataset, splits and transforms

**Source.** Oxford-IIIT Pet (Parkhi et al., 2012), https://www.robots.ox.ac.uk/~vgg/data/pets/  
**Licence.** Creative Commons Attribution-ShareAlike 4.0 (images), see dataset page

The dataset was chosen because it is fine-grained enough to leave real room for fine-tuning — 37 visually similar cat and dog breeds with about 80 training images each — and because torchvision exposes both a breed label and a species label for every image, so the two levels of the hierarchy come from **one** source. That matters: if each level came from a different dataset, a classifier could score well by recognising which dataset an image came from rather than what is in it.

| split | images | classes | cats | dogs | min / max per class |
| --- | --- | --- | --- | --- | --- |
| train | 2942 | 37 | 949 | 1993 | 74 / 80 |
| val | 738 | 37 | 239 | 499 | 19 / 21 |
| test | 3669 | 37 | 1183 | 2486 | 88 / 100 |

**Keeping related images together.** The assignment requires duplicates and related versions of the same image to stay in one split. Rather than assume the dataset has none, every training/validation image was fingerprinted with an 8×8 difference hash, and images within a Hamming distance of 4 were merged into groups with a union-find pass. That found **11 groups covering 23 images**. Splitting is then done over groups, never over individual images, so no near-duplicate pair straddles the train/validation boundary. The official `test` split is left exactly as published and is used once.

**Transforms.** Training: random resized crop to 224 px (scale 0.65–1.0), horizontal flip, colour jitter, ±12° rotation, random erasing (p = 0.25), then ImageNet normalisation. Evaluation: resize the short side to 256 px, centre crop 224 px, normalise. The augmentation strength was one of the hyperparameters Optuna searched.


![Class distribution of Oxford-IIIT Pet across the three splits.](figures/part1_class_distribution.png)

*Class distribution of Oxford-IIIT Pet across the three splits.*


### 1.2 Baseline and fine-tuned model

Both models share a ResNet-18 backbone pretrained on ImageNet.

* **Baseline** — the backbone is completely frozen and only the classification head is trained. One detail decides whether the comparison means anything: a frozen backbone's BatchNorm layers are kept in `eval` mode, so their running statistics cannot keep adapting to the pet images. Without that, the "frozen" baseline quietly keeps learning and the comparison is not a comparison.
* **Fine-tuned** — the last residual stage (or the last two, which Optuna chose between) is unfrozen and trained together with the head, with a lower learning rate for the backbone than for the head.

| model | val top-1 | test top-1 | test macro-F1 | test top-5 | train time |
| --- | --- | --- | --- | --- | --- |
| frozen backbone (baseline) | 91.9% | 88.7% | 88.6% | 99.0% | 1.4 min |
| fine-tuned, flat 37-way | 93.1% | 90.5% | 90.4% | 99.2% | 3.5 min |
| fine-tuned + hierarchy (final) | 92.8% | 89.9% | 89.7% | 99.3% | 3.8 min |

**Weights & Biases.** Every run logs its full configuration and its per-epoch training and validation metrics to the project `ai-art-studio-analyzer`: the frozen baseline, each Optuna trial, both retrained finalists and the Part-2 style classifier — 34 runs in total. The runs were recorded with `WANDB_MODE=offline` so that no credential was ever handled by the training code, and are synced to the dashboard with `wandb sync wandb/offline-run-*`. The curves below are re-plotted from the same per-epoch records that were logged, so this report does not depend on the dashboard being reachable.


![Training and validation curves for every Part-1 model: dashed lines are training, solid are validation. Re-plotted from the per-epoch records that were logged to Weights & Biases.](figures/part1_training_curves.png)

*Training and validation curves for every Part-1 model: dashed lines are training, solid are validation. Re-plotted from the per-epoch records that were logged to Weights & Biases.*


![The graded comparison: all models on the same held-out test set of 3669 images.](figures/part1_test_comparison.png)

*The graded comparison: all models on the same held-out test set of 3669 images.*

**Which model is "the" fine-tuned model.** The assignment says to select the final configuration on validation and then compare it with the baseline on the test set. Validation prefers the flat 37-way fine-tuned model (93.1%) over the hierarchical one (92.8%), so the flat model is the one in the graded comparison. The hierarchical model is the extension and is reported in §1.5; the app loads it, because the species level and the second rejection signal are worth the 0.57 point of breed accuracy they cost.


### 1.3 Is the improvement real, and where does it come from?

The headline gap is 88.7% → 90.5% top-1, which sounds small. Stated as error rather than accuracy it is less modest: the frozen baseline gets 11.3% of the test set wrong and the fine-tuned model 9.5%, which removes 15% of the remaining errors.

Because both models were evaluated on the *same* images, the right test is McNemar's on the paired predictions, not a two-proportion test. Of the 238 images the two models disagree on, the fine-tuned model is right on **151** and the baseline on **87** (exact two-sided p = 4.01e-05).

The per-class picture matters more than the average. Fine-tuning is not uniformly better: it wins on the classes the frozen features handle worst and loses a little on a few it already handled well.


**Why the headline gap is modest.** A frozen ImageNet backbone is unusually strong on this task for a reason worth confronting rather than hiding: ImageNet-1k itself contains many cat and dog breeds. Of the 37 Oxford-IIIT Pet breeds, **25 have their own ImageNet-1k class** and 12 do not. Splitting the test set along that line separates "the features were already built for this" from "the model had to learn something new":

| test subset | breeds | images | baseline | fine-tuned | Δ | errors removed | McNemar p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| has imagenet class | 25 | 2483 | 90.8% | 91.4% | +0.6 pt | 7% | 0.203 |
| no imagenet class | 12 | 1186 | 84.4% | 88.5% | +4.1 pt | 26% | 6.78e-06 |

That is the explanation. Where ImageNet-1k already has the breed as a class, fine-tuning changes nothing that survives a significance test (+0.6 pt, p = 0.203) — the frozen features were already built for that job. Where it does not, fine-tuning gains +4.1 pt (p = 6.78e-06). Essentially all of the benefit comes from the breeds the pretrained network had never been asked to separate, which is both the explanation of the modest average and the reason the average is modest: two thirds of the test set is made of breeds ImageNet already knows.

| breed | baseline | fine-tuned | Δ | in ImageNet-1k? |
| --- | --- | --- | --- | --- |
| Birman | 66.0% | 84.0% | +18.0 pt | no |
| Staffordshire Bull Terrier | 58.4% | 68.5% | +10.1 pt | yes |
| British Shorthair | 72.0% | 81.0% | +9.0 pt | no |
| Egyptian Mau | 80.4% | 88.7% | +8.2 pt | yes |
| Wheaten Terrier | 87.0% | 95.0% | +8.0 pt | yes |
| Beagle | 97.0% | 89.0% | -8.0 pt | yes |
| Miniature Pinscher | 91.0% | 87.0% | -4.0 pt | yes |
| Pomeranian | 97.0% | 93.0% | -4.0 pt | yes |
| Basset Hound | 92.0% | 89.0% | -3.0 pt | yes |
| Siamese | 86.0% | 83.0% | -3.0 pt | yes |


![Per-class accuracy change from freezing to fine-tuning. Fine-tuning is not uniformly better — the classes it hurts are part of the result.](figures/part1_per_class_delta.png)

*Per-class accuracy change from freezing to fine-tuning. Fine-tuning is not uniformly better — the classes it hurts are part of the result.*


![The breeds the frozen baseline confuses most, before and after fine-tuning.](figures/part1_confusion_crops.png)

*The breeds the frozen baseline confuses most, before and after fine-tuning.*

| true breed | predicted as | baseline errors | fine-tuned errors |
| --- | --- | --- | --- |
| American Pit Bull Terrier | Staffordshire Bull Terrier | 27 | 24 |
| Birman | Ragdoll | 23 | 12 |
| Egyptian Mau | Bengal | 18 | 10 |
| Ragdoll | Birman | 16 | 11 |
| Staffordshire Bull Terrier | American Pit Bull Terrier | 16 | 11 |
| American Pit Bull Terrier | American Bulldog | 14 | 12 |
| Maine Coon | Bengal | 14 | 8 |
| British Shorthair | Russian Blue | 12 | 6 |


### 1.4 Optuna search

**Objective.** validation top-1 breed accuracy (held-out test set never used here)  
**Sampler.** TPESampler(multivariate=True, seed=1337)  
**Pruner.** MedianPruner(n_startup_trials=5, n_warmup_steps=3)  
**Budget.** 30 trials, 12 epochs each (30 completed, 17 pruned early).

| hyperparameter | search range | selected |
| --- | --- | --- |
| head_lr | log-uniform 1e-4 .. 1e-2 | 0.001951757650252517 |
| backbone_lr | log-uniform 1e-5 .. 1e-3 | 4.575688300936877e-05 |
| batch_size | categorical {16, 32, 64} | 32 |
| weight_decay | log-uniform 1e-5 .. 1e-2 | 0.00043850064999742495 |
| dropout | uniform 0.0 .. 0.5 | 0.05792818344981235 |
| unfreeze | categorical {1, 2}  (layer4, or layer3+layer4) | 1 |
| label_smoothing | categorical {0.0, 0.05, 0.1} | 0.0 |
| aug | categorical {light, standard} | light |
| head_hidden | categorical {0, 256} | 0 |

Best validation top-1 during the search: **93.1%**. The final configuration was selected on validation only; the test set was not consulted at any point in the search.


![Optuna search history and the effect of the head learning rate.](figures/part1_optuna.png)

*Optuna search history and the effect of the head learning rate.*


### 1.5 Extension — hierarchical classification with open-set rejection

The menu offers hierarchical classification, and the dataset supplies the hierarchy for free, but measuring it alone would have been uninformative: the species level is already solved. The species implied by the predicted breed is correct on about 99% of test images, so a species head has almost nothing left to win. Rather than present a table of non-results, the extension was combined with the problem the app actually has.

The app accepts any photograph. A closed-set classifier must answer "Abyssinian" to a picture of a waterfall, because it has no way to say "none of my 37 classes". The extension therefore adds a third decision above the hierarchy:

> **not a pet** → **which species** → **which breed**

**The hierarchical model itself.** On the same test set it reaches 89.9% breed top-1 against the baseline's 88.7% (10% of the errors removed, McNemar p = 0.00461), a little below the flat fine-tuned model. The auxiliary species loss costs some breed accuracy; what it buys is the species level in the UI and a second confidence signal for rejection.

| quantity | value |
| --- | --- |
| species accuracy, explicit head | 99.5% |
| species accuracy, implied by the predicted breed | 99.3% |
| agreement between the two | 99.1% |
| breed accuracy when the species head is right | 90.1% |
| breed accuracy when the species head is wrong | 52.6% |

The explicit species head barely differs from simply mapping the predicted breed to its parent, which is the finding: on this dataset the second head does not earn its place as a *classifier*. It earns it as a second opinion for rejection, which is what the table below shows.

**Protocol.** In-distribution: Oxford-IIIT Pet validation (738 images) for choosing, Oxford-IIIT Pet test (3669 images) for reporting. Out-of-distribution: Places365 val subset A (1000 images) for choosing, Places365 val subset B (1000 images) and Flowers102 test (500 images) for reporting. The threshold is set to keep 95% of genuine pet photos. the 20 personal photos are reported qualitatively only and never influenced the score choice or the threshold.

*Why these five scores, and why the softmax one is the weakest.* A softmax throws away the overall magnitude of the logits: it is invariant to adding a constant to all of them and, more importantly, a confidently-wrong input can produce one large logit relative to the others and so a high maximum probability. The quantity that actually distinguishes "this looks like something I was trained on" is the *size* of the evidence, not its distribution across classes. Max-logit keeps that magnitude directly; the negative energy `logsumexp(logits)` keeps it in a smoother form, and is proportional to the log of the unnormalised density a softmax classifier implicitly assigns to an input, which is why it is a principled out-of-distribution score rather than a heuristic. The two hierarchy-based scores are included because the species head gives a second, coarser opinion: if an image is not even confidently a cat or a dog, the breed prediction deserves less trust.

| rejection score | AUROC (selection) | threshold | TPR | FPR |
| --- | --- | --- | --- | --- |
| msp_breed | 0.9795 | 0.6174 | 95.1% | 16.5% |
| maxlogit_breed | 0.9901 | 2.9824 | 95.1% | 2.2% |
| energy_breed | 0.9870 | 3.3079 | 95.1% | 1.4% |
| msp_species | 0.9845 | 0.9877 | 95.1% | 4.0% |
| hierarchy_prod | 0.9885 | 0.6123 | 95.1% | 8.6% |

**Selected:** `maxlogit_breed` at threshold 2.9824.

| held-out evaluation | AUROC | TPR (pets kept) | FPR (non-pets accepted) |
| --- | --- | --- | --- |
| places subset b | 0.9827 | 92.4% | 2.1% |
| flowers102 | 0.9912 | 92.4% | 0.4% |
| baseline msp breed places subset b | 0.9676 | 93.0% | 17.0% |

`always_accept`, the behaviour of an ordinary closed-set classifier, is the baseline: it keeps 100% of pets and also accepts 100% of non-pets, so its AUROC is 0.5 by construction and it is not listed in the table above. Flowers102 is reported separately on purpose — it is a source the threshold was never calibrated against, so it is the real generalisation claim.


![Open-set rejection: the five scores compared, and the held-out operating point.](figures/part1_ood.png)

*Open-set rejection: the five scores compared, and the held-out operating point.*

Finally, a qualitative check that never influenced any choice: the 20 personal photos used for Part 2. **19 of 20** are rejected as not-a-pet. The set contains landscapes, buildings, people, a still life and three photographs of a parrot, none of which is one of the 37 breeds, so most of those rejections are correct. The two interesting cases are the two photographs that do contain a cat or a dog:

| photo | what it shows | score | threshold | outcome |
| --- | --- | --- | --- | --- |
| content_19.jpeg | a small dog filling the frame | 3.798 | 2.982 | accepted |
| content_14.jpeg | a person holding a cat, the cat partly behind a cushion | 2.831 | 2.982 | rejected |

The dog is accepted and classified; the cat is rejected, missing the threshold by 0.151. That is the one real error on this set, and it is the expected kind: the photograph is dominated by a person, with the animal small and partly occluded, which is exactly the regime a classifier trained on Oxford-IIIT Pet's centred animal portraits has not seen. It also illustrates the cost of the operating point — choosing a threshold that keeps 95% of clean pet photographs necessarily rejects some cluttered ones.


![The rejection score on the 20 personal photos against the validation-calibrated threshold (qualitative only).](figures/part1_ood_personal.png)

*The rejection score on the 20 personal photos against the validation-calibrated threshold (qualitative only).*


## Part 2 — Generative Engine


### 2.1 Implementation

Gatys, Ecker and Bethge's method, written from scratch.

* **Activations via hooks.** A frozen VGG-19 is wrapped in a module that registers a `forward_hook` on each named convolution and collects its output during a single forward pass, rather than slicing the network into pieces. One pass yields every activation the losses need, and the hooks are removable, so the same instance serves different layer configurations.
* **Content loss.** Mean squared error between the activations of the generated image and the content photo at `conv4_2`.
* **Style loss.** For each style layer, the Gram matrix `G = F Fᵀ / (C·H·W)` of the activations is compared by mean squared error with the painting's. Normalising by `C·H·W` keeps the magnitude comparable across layers of very different sizes, so one style weight works for all of them.

  *Why a Gram matrix is a reasonable description of style.* Entry `G[i,j]` is the average co-activation of feature maps `i` and `j` over all spatial positions. Averaging over position is the key step: it discards *where* each feature fired and keeps only *how often features fire together*. What survives is a second-order summary of the texture — which strokes, edges and colours co-occur — with the layout thrown away, which is close to what we mean informally by a painter's handling. Matching Gram matrices is matching the second moments of the feature distribution, so this is a moment-matching objective between two distributions of patches rather than a comparison of two pictures. It also explains both of the method's characteristic failures: it cannot tell a painting's composition from its brushwork, so it transfers neither reliably, and because early layers respond mostly to colour and fine strokes while deep layers respond to larger forms, *which* layers are weighted decides what kind of style comes across — a fact that turns out to drive this project's Part-2 result (§2.9).
* **What is optimised.** Only the pixels of the generated image. Every VGG-19 parameter has `requires_grad=False` and the network stays in `eval` mode; a unit test asserts both, and another asserts that gradient reaches the input pixels.
* **Pooling.** Max-pooling is replaced by average pooling, as Gatys suggests, which gives slightly smoother results.


### 2.2 Choosing the optimiser — a problem worth reporting

L-BFGS is the usual choice for this method, and it was the first one tried. On the development set it produced something impossible: as the style weight *increased*, the achieved style loss sometimes *increased* too, and images at the largest weight looked **less** stylised than at a smaller one. A larger weight cannot make the objective's own style term worse, so this had to be the optimiser, not the loss.

The explanation is that the gradient magnitude scales with the style weight, so a strong-Wolfe line search starting from a fixed unit step either overshoots or refuses to move, and the run stalls near its initialisation. The two optimisers were therefore compared directly on the same pairs, step count and resolution:

| content photo | optimiser | style weight | content loss | style loss | seconds |
| --- | --- | --- | --- | --- | --- |
| beach | lbfgs | 10000 | 0.00378 | 1.07e-06 | 89 |
| beach | lbfgs | 1e+06 | 0.25687 | 1.07e-05 | 43 |
| beach | lbfgs | 1e+08 | 0.27770 | 1.31e-05 | 63 |
| beach | adam | 10000 | 0.00472 | 8.92e-07 | 24 |
| beach | adam | 1e+06 | 0.04547 | 7.23e-08 | 16 |
| beach | adam | 1e+08 | 0.31756 | 4.95e-08 | 16 |
| vineyard | lbfgs | 10000 | 0.00184 | 2.64e-07 | 80 |
| vineyard | lbfgs | 1e+06 | 0.01560 | 1.62e-08 | 52 |
| vineyard | lbfgs | 1e+08 | 0.28550 | 1.06e-07 | 52 |
| vineyard | adam | 10000 | 0.00420 | 2.75e-07 | 32 |
| vineyard | adam | 1e+06 | 0.02034 | 1.99e-08 | 32 |
| vineyard | adam | 1e+08 | 0.20497 | 4.06e-09 | 17 |
| church | lbfgs | 10000 | 0.00249 | 6.38e-07 | 53 |
| church | lbfgs | 1e+06 | 0.03621 | 3.75e-08 | 98 |
| church | lbfgs | 1e+08 | 0.44911 | 2.29e-07 | 45 |
| church | adam | 10000 | 0.00602 | 6.49e-07 | 31 |
| church | adam | 1e+06 | 0.04251 | 4.27e-08 | 31 |
| church | adam | 1e+08 | 0.37923 | 6.54e-09 | 27 |

* **lbfgs** — monotonic in the style weight: **no** (4 violations), 64 s per image.
* **adam** — monotonic in the style weight: **yes** (0 violations), 25 s per image.

Adam is used for the baseline because its achieved style loss falls monotonically as the style weight rises, while L-BFGS does not: at the largest weight L-BFGS stalls close to its initialisation, so the image ends up less stylised than at a smaller weight. L-BFGS is also slower per image here.


![The same pairs under both optimisers. L-BFGS loses stylisation at the largest style weight instead of gaining it.](figures/optimizer_comparison.jpg)

*The same pairs under both optimisers. L-BFGS loses stylisation at the largest style weight instead of gaining it.*


### 2.3 Tuning the baseline by visual inspection

The development set is **14 Places365 validation photographs** covering the same subject families as the final evaluation photos (landscape, coast, forest, river, waterfall, vineyard, field, mountain, street, alley, plaza, church, skyscraper, florist), crossed with six paintings. Its provenance is recorded in `data/dev_content/PROVENANCE.json`. It exists so that the 20 personal photos stay untouched: no parameter in this project was chosen by looking at them.

One limitation of that choice, recorded here: the Places365 validation images are distributed at 256 px, so rendering them at 384 px upsamples them slightly, while the personal photographs are several thousand pixels wide and are downsampled instead. The development images therefore carry a little less high-frequency detail than the evaluation ones. The style weight was nevertheless stable across six very different pairs and across both optimisers, so the choice does not appear to hinge on it.

The style weight was swept over [10000.0, 100000.0, 1000000.0, 10000000.0, 100000000.0] on 6 fixed pairs and the results judged by eye.


![Measured effect of the style weight on the development set: similarity to the photo falls and similarity to the painting rises.](figures/part2_style_weight.png)

*Measured effect of the style weight on the development set: similarity to the photo falls and similarity to the painting rises.*

What the images show: below about 10⁵ the output is a recoloured photograph; around 10⁶ the painting's palette and brush texture appear while the subject stays completely legible; by 10⁸ texture overwhelms the content and edges break up. The comparison strips for every pair are in `reports/figures/style_grid/`.

| setting | value |
| --- | --- |
| resolution | 384 px (short side resized, centre cropped) |
| optimisation steps | 300 |
| optimiser | adam (lr default) |
| initialisation | content |
| content layer | conv4_2 |
| style layers | conv1_1, conv2_1, conv3_1, conv4_1, conv5_1 |
| content weight | 1 |
| style weight | 1e+06 |
| pooling | average |
| seed | 1337 |

This is the single shared baseline: it is identical for every content photo and every painting.


### 2.4 The classifier and how it improves the pipeline

**Task.** 21-way: which of the 20 gallery paintings is this patch from, or is it a photograph.

**Training data.** Random crops of the 20 paintings, plus photograph crops as a 21st class. Oxford-IIIT Pet training images + Part-2 development photos; the 20 evaluation photos are excluded by assertion.

**Splits.** With only 20 paintings, crops of the same painting would leak between train and validation, so each painting is cut into a 4×4 grid of tiles and three tiles per painting are reserved for validation. A crop belongs to the split of the tile its centre falls in, so no validation crop region was ever trained on.

**Validation performance.** 99.66% accuracy (best of 6 epochs, at epoch 6), with 100.00% recall on the photograph class. This task is easy, and saying so matters: the number is not evidence that the enhancement works, only that the classifier reliably distinguishes these particular paintings from photographs, which is exactly the signal the search needs.

**Role in the pipeline.** For a given content photograph and target painting, the enhancement paints a fixed set of nine candidates and scores each with

> `J = log p(target painting | output) + μ · SSIM(output, content photo)`

The first term is the classifier asking "has this actually taken on that painting's character, rather than staying a photograph?". The second is what stops the search from destroying the photograph to satisfy the first. The candidate with the highest `J` is returned.

| candidate axis | values |
| --- | --- |
| style-weight multiplier | ×0.25, ×1, ×4 |
| per-layer style profile | uniform, fine, coarse |
| candidates per image | 9 |
| μ (weight on SSIM in the objective) | 16.0 |
| screening | none; every candidate is painted at the full settings |

| profile | conv1_1 | conv2_1 | conv3_1 | conv4_1 | conv5_1 | total |
| --- | --- | --- | --- | --- | --- | --- |
| uniform | 1 | 1 | 1 | 1 | 1 | 5 |
| fine | 2 | 1.5 | 1 | 0.5 | 0.25 | 5.25 |
| coarse | 0.25 | 0.5 | 1 | 1.5 | 2 | 5.25 |

A known confound, found by a unit test after the policy was frozen: the profiles were meant to redistribute style weight across layers without changing its total, and they nearly do — uniform = 5, fine = 5.25, coarse = 5.25. Switching from `uniform` to either of the others therefore also raises the total style strength by 5%. That is small beside the 16-fold span of the multipliers and cannot account for the differences reported below, so it was left in place rather than breaking the freeze to fix it; the profiles should be normalised in a future version.


### 2.5 Two things that did not work, and what replaced them

The enhancement described above is the second design. The first one was measured on the development set before the evaluation photographs were touched, and two parts of it failed those measurements. Both are reported because the measurements are the reason the final design looks the way it does.

**Failure 1: the short screening run did not predict the full run.** To keep the cost down, the first design painted each candidate for 100 of the 300 steps, ranked them, and repainted only the winner in full. That is only sound if the short run ranks candidates the way the full run would, so every candidate was painted at both budgets on all six development pairs and the two rankings compared:

| λ in the ranking objective | rank correlation, short vs full | worst pair | same winner chosen |
| --- | --- | --- | --- |
| 0.0 | 0.903 | 0.667 | 67% |
| 0.25 | 0.769 | 0.267 | 33% |
| 0.5 | 0.783 | 0.483 | 50% |
| 1.0 | 0.839 | 0.733 | 17% |
| 2.0 | 0.919 | 0.800 | 50% |
| 4.0 | 0.956 | 0.817 | 67% |
| 8.0 | 0.958 | 0.817 | 83% |

The rank correlation looks reassuring, but the only thing the search actually uses is the winner, and the short run picked a different winner about half the time. The reason is mechanical: a larger style weight converges more slowly, so a snapshot taken a third of the way through systematically flatters the weaker candidates.

The obvious repair is to let every candidate converge but at a smaller resolution, which costs about the same. Gram matrices are normalised per spatial position, so in principle the style term should transfer across resolution. It does not transfer well enough:

| screening scheme | mean rank correlation with the full run | mean agreement on the winner | best over λ |
| --- | --- | --- | --- |
| short run 100steps at 384px | 0.875 | 52% | 83% |
| full run 300steps at 192px | 0.820 | 21% | 50% |
| full run 300steps at 256px | 0.845 | 45% | 83% |

None of the three cheap schemes picks the full run's winner reliably, so the screening stage was removed rather than kept as a shortcut that does not stand in for what it replaces. Every candidate is now painted at the full settings, which costs about nine times the baseline and is reported as such in §2.6.

**Failure 2: a content penalty relative to each image's own baseline cannot adapt per image.** The first objective was `log p(target) − λ · (content distance / that image's baseline content distance)`. Normalising by the image's own baseline was meant to make λ dimensionless, and it does — but it also divides out exactly the signal the search needs. "How much detail did this lose" becomes relative to the image rather than absolute, so the same candidate wins everywhere:

| λ | Δ CLIP content similarity | Δ CLIP style similarity | distinct candidates chosen across the 6 dev pairs |
| --- | --- | --- | --- |
| 0.0 | -0.0145 | +0.0205 | coarsex4, finex4, uniformx4 |
| 0.25 | -0.0084 | +0.0199 | coarsex1, finex1, uniformx4 |
| 0.5 | +0.0088 | -0.0014 | coarsex0.25, coarsex1, finex0.25, finex1 |
| 1.0 | +0.0233 | -0.0174 | coarsex0.25, coarsex1, finex0.25, uniformx0.25 |
| 2.0 | +0.0383 | -0.0220 | coarsex0.25, finex0.25, uniformx0.25 |
| 4.0 | +0.0430 | -0.0189 | coarsex0.25, finex0.25 |
| 8.0 | +0.0430 | -0.0189 | coarsex0.25, finex0.25 |

At every λ the search chose one style-weight multiplier for all six pairs: the per-image search had degenerated into a global style-weight setting with extra steps. A human looking at the same nine candidates per pair picks three different multipliers — a cathedral facade needs a quarter of the baseline weight before its tracery survives, while a backlit beach needs four times it before the painting's pointillist dotting appears at all. Agreement between the automatic choice and that human choice was at chance level.

Replacing the relative term with **absolute SSIM** against the content photograph fixes this, because SSIM is comparable across images: a photograph full of fine detail loses structural similarity faster, so it is penalised earlier. With `J = log p(target) + μ·SSIM` the search produces a genuine spread of per-image choices and agrees with the human pick of the style-weight multiplier on 4 of 6 development pairs against a 1-in-3 chance rate. μ was set to 16, the middle of the range 8–24 over which the selection is non-degenerate; with six development pairs the exact value is only weakly determined, and that is stated rather than presented as a tuned optimum.

One consequence for the evaluation: SSIM is now **part of the search objective**, so it can no longer serve as evidence of quality. The primary content measure in §2.6 is therefore CLIP image-to-image similarity, computed with a completely different network, and SSIM is reported only as the objective term it has become.


![The two measurements that forced the redesign. Left: no cheap screening scheme reliably picks the full run's winner. Right: with a content penalty relative to each image's own baseline, the search chooses one style-weight multiplier for every image at every λ.](figures/part2_enhancement_failures.png)

*The two measurements that forced the redesign. Left: no cheap screening scheme reliably picks the full run's winner. Right: with a content penalty relative to each image's own baseline, the search chooses one style-weight multiplier for every image at every λ.*


![Each marker is one of the nine candidates for one development pair. Within a pair, more painting-likeness costs structure; across pairs the whole cloud sits at a different absolute SSIM, which is the signal an absolute content term can use and a relative one divides away.](figures/part2_objective_tradeoff.png)

*Each marker is one of the nine candidates for one development pair. Within a pair, more painting-likeness costs structure; across pairs the whole cloud sits at a different absolute SSIM, which is the signal an absolute content term can use and a relative one divides away.*


### 2.6 Final evaluation on 20 personal photographs

**What was frozen, and when.** The baseline, the style classifier, μ and the candidate set were all fixed before this evaluation ran; `reports/FREEZE.json` records a SHA-256 digest and timestamp of every artefact involved, and `python -m src.freeze_evidence --verify` re-checks them. The only thing that varies per image is which candidate the search picks, which is an automatic decision defined during development.

Three freeze records exist, and the differences between them are the point:

* `FREEZE_before_eval_attempt1.json` — the first attempt. It painted all 20 photographs and then crashed in its own summary code on a variable renamed during the redesign in §2.5.
* `FREEZE_before_eval.json` (also kept as `FREEZE.json`) — after that fix, and the state the reported evaluation actually ran against. Only `src/run_eval20.py` differs from the first record; every model, policy and data artefact has an identical digest.
* `FREEZE_after_review_fixes.json` — the state now, after an external code review. Three files differ from the evaluation state, and none of them is part of the frozen procedure:
    * `src/run_eval20.py` — summary code only. The paired win counts were initially computed on raw differences, which scores a lower-is-better metric backwards; the fix added a table of metric directions and used it.
    * `src/metrics_style.py` — the SSIM convolutions were zero-padded, which biases the local means near the border; reference implementations use a valid convolution. Corrected, and the metrics were recomputed **from the saved output images**, not re-measured from new paintings. The change moves mean SSIM by about 0.005 and moves baseline and enhanced almost identically, so no paired difference and no conclusion changes.
    * `student/checkpoints/ood.json` — the Part-1 open-set threshold, re-derived because the quantile was interpolating between order statistics and so missed its 95% target by a hair. Part 2 does not use this file.

Diffing the two records confirms that **every artefact the evaluation actually depends on** — the style policy, the style classifier, `src/nst.py`, `src/enhance.py`, the development-set results and the evaluation photo manifest — has an identical digest before and after. The procedure that produced the reported outputs is the one that was frozen.

The script now writes each pair's result to `reports/eval20_pairs/` as it finishes, so a failure in aggregation can no longer discard an hour and a half of painting.

**Content.** 20 personal photographs that were never used for training, tuning or development. **Paintings.** 11 different paintings across the set (the assignment asks for at least 5). **Both methods** ran at the same resolution (384 px) and the same final step count (300).

**Metrics.** The two quantities the search optimises — the classifier probability and SSIM — are **not** used as evidence of quality. They are reported once, labelled as the objective. Quality is measured with quantities the search never sees. Two were nominated in advance as primary:

* **content preservation — CLIP image-to-image similarity** to the content photograph, computed with a network unrelated to both VGG-19 and the style classifier;
* **style match — colour earth-mover distance** to the painting.

The rest are secondary, and are reported with that status because seven metrics and seven significance tests on twenty images would otherwise invite a multiple-comparisons objection. One caveat stated plainly: the Gram distance is computed at VGG layers the objective never uses, which makes it *held-out layers*, not an independent network.

| metric | role | baseline | enhanced | mean Δ | better on | sign-test p | direction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **clip_content_sim** | primary | 0.7593 | 0.7668 | +0.0075 | 10/20 | 1.0000 | higher is better (content preserved) |
| **colour_emd_style** | primary | 0.0677 | 0.0901 | +0.0224 | 2/20 | 0.0004 | lower is better (palette matches the painting) |
| ssim_content | search objective | 0.4822 | 0.5358 | +0.0536 | 15/20 | 0.0414 | higher is better (structure preserved) |
| edge_iou_content | secondary | 0.1451 | 0.1608 | +0.0157 | 15/20 | 0.0414 | higher is better (edges preserved) |
| clip_style_sim | secondary | 0.6350 | 0.6280 | -0.0070 | 9/20 | 0.8238 | higher is better (looks like the painting) |
| gram_heldout_dist | secondary | 1.8e-07 | 1.87e-07 | +7.2e-09 | 10/20 | 1.0000 | lower is better (texture statistics match the painting) |
| tv_ratio | reported only | 2.3153 | 2.3554 | +0.0401 | — | — | closer to the baseline's value is better; much larger means noisier |
| content_loss | reported only | 0.0655 | 0.0752 | +0.0097 | — | — | (not a quality metric) |
| style_loss | reported only | 6.71e-08 | 7.25e-08 | +5.3e-09 | — | — | (not a quality metric) |
| search_objective_target_prob | search objective | 0.1660 | 0.1592 | -0.0067 | — | — | (not a quality metric) |

"Better on" counts the photographs where the enhancement moved the metric in the direction that metric calls better, so a lower-is-better metric cannot be scored backwards. The last four rows are the search's own objective terms and the cost, which are not quality measures and are shown without a win count.


![Paired comparison on all 20 photographs. Each grey line is one photograph.](figures/part2_eval20_metrics.png)

*Paired comparison on all 20 photographs. Each grey line is one photograph.*

**Extra computation.** The baseline takes 25.0 s per image and the enhancement 224.5 s, a factor of **9.0×**. That is the cost of painting all 9 candidates at the full 300 steps and returning the best, with no screening stage. Painting the whole evaluation set took 83 minutes on mps — Apple M3 Pro (36 GiB unified memory) (the summary was later recomputed from the saved per-pair results, so this figure is the painting cost, not one process's wall clock).

| candidate chosen | images |
| --- | --- |
| coarsex0.25 | 8 |
| coarsex4 | 5 |
| coarsex1 | 4 |
| finex0.25 | 1 |
| uniformx4 | 1 |
| finex1 | 1 |

The search does vary its answer: it used 6 of the nine candidates across the twenty photographs, spanning all three style-weight multipliers. That rules out the failure mode where a per-image search collapses to one fixed setting — the thing that killed the first objective in §2.5 — but it says nothing about whether the choices were *good* ones, which is what §2.6's metrics and §2.9 address. On seventeen of the twenty it picked the same layer profile, and that concentration turns out to be the whole story.


![Which candidate the search chose.](figures/part2_candidate_choices.png)

*Which candidate the search chose.*


### 2.7 Blinded preference study

Quantitative style-transfer metrics are optional in the assignment and the two quantities the search optimises are disqualified as evidence, which leaves human judgement as the most direct measure available. A blinded study was therefore set up: all 20 pairs, the two outputs side by side as **A** and **B** with the method hidden, three forced choices per pair (which keeps the photograph better, which looks more like the painting, which is preferred overall), and the key written to a separate file.

**The first attempt is reported and discarded, for two reasons.** It produced an apparently decisive result — the baseline preferred for content preservation 11 to 1, sign-test p = 0.0063 — and that result is not trustworthy:

1. **The randomisation failed.** Left and right were assigned by an independent coin flip per item, and the draw put the baseline on the left in **17 of 20** items. Under a fair coin that is about a one-in-a-thousand outcome, and it means the design no longer separates "prefers the enhanced image" from "prefers the left-hand image".
2. **The rater showed exactly the bias that design cannot absorb.** The single rater was not independent of the implementation — they already knew what the two methods were and what each tends to do — and on the content question they chose the left-hand image in all 12 items they were willing to decide, and the right-hand image in none. A rater who never picks one side is reporting the layout, not the images.

Neither problem is visible in the summary numbers, which is the point of writing them down. The raw ballots and key of that attempt are kept in `reports/preference_study_attempt1/` so the claim can be checked.

**The corrected design**, in `reports/preference_study/`, fixes both: the assignment is now balanced by construction — exactly 10 of the 20 items have the baseline on the left, asserted at build time rather than hoped for — and the scorer reports each rater's left/right split next to their answers, with a warning when a rater decides one way more than 85% of the time.

**This study has not been run under the corrected design.** The sheets, the balanced key and the blank ballots are prepared, but the rater who completed the first attempt has since seen its key and so knows which output is which; re-rating would not be blind. Rather than present unblinded judgements as evidence, no preference result is claimed. Two raters who have not seen the key can complete `reports/preference_study/ballots/*.csv` by following `reports/preference_study/INSTRUCTIONS.md`, after which `python -m src.preference_study score` fills in the table above, reports inter-rater agreement, and flags any rater whose answers look like position bias.

This is the clearest gap in the project. Human preference is the one measure that could decide whether the structure-for-colour trade-off in §2.9 is a good trade for a viewer, and the automatic metrics cannot answer that. Until the study is run, the enhancement's assessment rests on the automatic measures alone, and §2.9 reports them as mixed.


### 2.8 An artefact the method cannot avoid: painted frames

One artefact is worth singling out because it is a property of the method rather than of the implementation. A Gram matrix is a global statistic over a layer's activations: it has no notion of where in the picture something happened. Several gallery images include the painting's frame or a painted border in the digitisation — `vangogh-fishing-in-spring.jpg` has a red border whose mean colour is roughly (152, 81, 62) against a picture centre of (117, 145, 129), and `seurat-grande-jatte.jpg` has a border Seurat painted himself. Those border pixels contribute to the style statistics exactly as the brushwork does, so stylised outputs acquire red speckle along their own edges, which is visible in the appendix for the two photographs paired with the Fishing painting.

This was left in rather than patched, because the gallery is the one the application ships with and the pipeline was already frozen; the fix for a future version is to crop a small uniform border from every gallery image before computing style statistics, which costs nothing and removes the frame from the statistics without touching the brushwork.


### 2.9 Discussion — what the enhancement actually achieved

**The enhancement is a measured trade-off, not an improvement.** It makes outputs significantly more faithful to the photograph's structure and significantly less faithful to the painting's palette, at nine times the computation — and on the two measures nominated in advance to judge it, that nets out to no gain on content and a significant loss on style.

* On the primary content measure, CLIP similarity to the photograph, there is no effect: 0.7593 → 0.7668, better on 10/20, p = 1.0000.
* On the primary style measure, colour distance to the painting, the enhancement is **significantly worse**: 0.0677 → 0.0901, better on 2/20, p = 0.0004.
* The secondary structural measures do favour it — edge agreement with the photograph improves (0.1451 → 0.1608, better on 15/20, p = 0.0414) — and SSIM improves too, but SSIM is the objective's own term and so is not evidence.
* CLIP similarity to the painting is unchanged (0.6350 → 0.6280, better on 9/20, p = 0.8238).

**Why — and it is not simply that μ is too large.** The search was asked to maximise `log p(target) + 16·SSIM`. It chose the **coarse** layer profile on 17 of the 20 photographs, and the weakest style weight on 9 of 20. Splitting the outcome by the profile the search picked shows the mechanism:

| layer profile chosen | images | mean change in colour distance | mean change in SSIM |
| --- | --- | --- | --- |
| coarse | 17 | +0.0264 | +0.0622 |
| fine | 2 | -0.0015 | +0.0170 |
| uniform | 1 | +0.0022 | -0.0192 |

The `coarse` profile weights the first style layer at 0.25 against 1.0 for `uniform` and 2.0 for `fine`, while raising the deep layers. Colour is overwhelmingly a *shallow*-layer statistic: the Gram matrix of `conv1_1` is close to a colour-covariance matrix, whereas the deep layers encode larger structures. So a profile that suppresses the early layers and emphasises the deep ones does exactly two things at once — it preserves the photograph's structure, which is what SSIM rewards, and it stops transferring the painting's palette, which is what the colour distance punishes.

And the objective has no counterweight, which is the actual defect. The SSIM implementation here is computed on **luminance only**, so it is literally blind to colour; and the style classifier can identify which of twenty paintings a patch came from using texture and brush shape without needing the palette to match. So neither term in `log p(target) + μ·SSIM` rewards colour fidelity at all. The search was free to trade the palette away for structure and it did, on 17 of 20 images, by selecting the one profile that suppresses the colour-carrying layers.

Stated as a lesson rather than an excuse: **an objective that combines a colour-blind content term with a classifier that is invariant to colour contains nothing that defends colour transfer, so a search over style-layer weights will sacrifice it.** The fix is to put a colour term in the objective — the colour distance used for evaluation here would do, which would then of course have to be replaced as an evaluation measure — or to drop the layer profiles from the candidate set so the search can only vary overall strength. Neither could be tried after the freeze, and trying them before would have required noticing the interaction, which the development-set measurements in §2.5 did not surface because they compared candidates within an image rather than asking which *kind* of candidate kept winning.

μ being set from only six development pairs is a secondary weakness and is stated as such: with that little data the balance point was never going to be well determined.

One observation settles the mechanism beyond argument. The colour distance improved on exactly 2 of the twenty photographs (content_11, content_15) — and those are exactly the 2 photographs on which the search chose the `fine` profile, the only profile that *raises* the early-layer weights instead of lowering them. Where the search happened to pick the colour-carrying layers, colour transfer improved; everywhere else it got worse. The profile choice is not merely correlated with the colour result, it is the cause of it.

**Why the search's own numbers are not reported as the result.** They look much kinder: the classifier's probability of the target painting and SSIM both behave as the search intends. Reporting those as evidence of better style transfer is exactly what the assignment warns against, and on the independent measures the claim does not survive. The enhancement is therefore reported as a negative result with an identified cause rather than as a win.

**Extra computation for that result.** 225 s per image against 25 s, a factor of 9.0. Nine full style transfers per image is the price of removing the screening stage once it was found not to predict the full run; a cheaper variant would need a screening scheme that actually transfers, which §2.5 shows none of the obvious ones do.

**What survives.** The parts that can be checked independently of the objective do work: the style transfer itself is correct and visually convincing, the optimiser investigation in §2.2 is a real finding, the freeze discipline held, and the search varies its answer per image instead of collapsing to one setting. What does not work is the thing being measured — the objective's balance point — and the reason it can be diagnosed rather than merely regretted is that the development-set measurements in §2.5 had already killed two earlier designs, which is what made it natural to ask *which kind* of candidate kept winning.


## Part 3 — Feature B, the Semantic Curator


### 3.1 What it does and how it is evaluated

The user describes the look they want — "short, visible brushstrokes and warm colours" — and the application ranks the 20 paintings by how well they match, so a painting can be found by description instead of by browsing. Retrieval uses a pretrained CLIP dual-encoder, `ViT-B-32-quickgelu` with the OpenAI weights, which is never fine-tuned.

**Evaluation data.** Sixty queries, each with graded relevance judgments over the twenty paintings: 2 for clearly what the query asks for, 1 for a partial match, 0 otherwise. The judgments were written by hand from the paintings themselves *before* any model was run on them, which is what keeps the evaluation from being circular — a judgment written after seeing a ranking tends to agree with it. One caveat belongs here rather than buried later: the paintings' curator tags were visible while the queries were written, so queries and tags may share vocabulary. That matters for one component of the improvement and is measured in §3.5.

| split | queries | role |
| --- | --- | --- |
| dev | 20 | develop and cross-validate; every decision is made here |
| test | 20 | first held-out split (see 3.3) |
| final | 20 | clean held-out split, scored once |

**Metrics.** Precision@1, Precision@5, nDCG@5, mean reciprocal rank and mean average precision, averaged over queries.


### 3.2 Baseline and the improvement

**Baseline.** The query is embedded as written and scored by cosine similarity against the paintings' image embeddings. Nothing is trained.

**Improvement, three components.**

1. *Prompt ensembling* — the query is placed into six natural-language templates and the normalised text embeddings are averaged, which reduces sensitivity to how the user happens to phrase the request. No parameters.
2. *Tag blend* — each painting also carries curator tags in the gallery manifest; those are embedded as text and blended into the score with one weight.
3. *A lightweight ranking component* — two were tried: a 4-parameter fusion of four similarity features, and a 512-parameter diagonal re-weighting of CLIP's embedding space, both fitted with a pairwise ranking loss.

| configuration | parameters fitted | cross-validated dev nDCG@5 | ± s.d. |
| --- | --- | --- | --- |
| baseline | 0 | 0.7745 | 0.154 |
| prompt_ensemble | 0 | 0.7818 | 0.159 |
| ensemble_tag_blend | 1 | 0.7893 | 0.143 |
| fusion_ranker | 4 | 0.7625 | 0.103 |
| diagonal_head_512 | 512 | 0.7731 | 0.139 |


### 3.3 A protocol error, caught and corrected

The first version of this experiment selected the improvement by its score **on the development queries**. That picked the 512-parameter diagonal head, which reached nDCG@5 0.9752 on those queries. But those are the queries it was trained on: 512 parameters fitted to 20 queries is a training score, not a validation score. On held-out queries that configuration scored **0.729 against the baseline's 0.791** — it made retrieval worse.

The fix was to the protocol, not to the numbers. Selection now uses **5-fold cross-validation inside the development split**, which scores every configuration only on development queries it was not fitted on. That rejects the same head automatically: 0.9752 in-sample versus 0.7731 cross-validated. Because the first held-out split had already been used once to *detect* this problem, a third split of 20 freshly written queries was added to give a test set that had never been scored under any protocol.

Both held-out splits are reported below. The first is a negative control — it is the evidence that the cross-validation fix was necessary — and the second is the confirmatory result. The configuration was finalised from cross-validation on development queries **before** either split was scored under it, which is what makes both numbers usable rather than a choice between them.


![Cross-validated development scores against held-out scores. The star is the in-sample fit of the 512-parameter head — what the flawed protocol saw.](figures/part3_feature_b.png)

*Cross-validated development scores against held-out scores. The star is the in-sample fit of the 512-parameter head — what the flawed protocol saw.*


### 3.4 Held-out results

**Frozen configuration:** `ensemble_tag_blend` — prompt ensembling with a tag blend weight of 0.1, selected by cross-validated nDCG@5 on development queries.


**`test` split** (negative control — already used once to detect the selection problem)

| metric | raw CLIP | improved | Δ | 95% bootstrap CI of Δ |
| --- | --- | --- | --- | --- |
| p_at_1 | 0.8500 | 0.8500 | +0.0000 | [-0.2000, +0.2000] |
| p_at_5 | 0.4200 | 0.4100 | -0.0100 | [-0.0400, +0.0200] |
| ndcg_at_5 | 0.7910 | 0.7787 | -0.0122 | [-0.0630, +0.0466] |
| mrr | 0.8933 | 0.9250 | +0.0317 | [-0.0850, +0.1617] |
| ap | 0.7350 | 0.7425 | +0.0075 | [-0.0515, +0.0633] |


**`final` split** (clean confirmatory split, scored once)

| metric | raw CLIP | improved | Δ | 95% bootstrap CI of Δ |
| --- | --- | --- | --- | --- |
| p_at_1 | 0.6000 | 0.8000 | +0.2000 | [+0.0000, +0.4500] |
| p_at_5 | 0.3600 | 0.3600 | -0.0000 | [-0.0700, +0.0600] |
| ndcg_at_5 | 0.7232 | 0.7838 | +0.0606 | [-0.0257, +0.1506] |
| mrr | 0.7767 | 0.8708 | +0.0942 | [-0.0200, +0.2108] |
| ap | 0.6495 | 0.7425 | +0.0930 | [+0.0209, +0.1674] |


![Held-out comparison on both splits.](figures/part3_heldout.png)

*Held-out comparison on both splits.*

**Do the two splits disagree?** On the first split the difference is -0.0122 and on the clean split 0.0606. Both bootstrap intervals include zero and overlap each other, and the two splits differ in baseline difficulty (0.7910 versus 0.7232). Each difference is therefore compared only against its own split's baseline, and the apparent disagreement between the two splits is consistent with sampling noise at twenty queries each. The reading the data supports is **not** "the improvement works on one split and not the other" but "the effect is positive on average and too small to resolve at this sample size".

| component | nDCG@5 | Δ vs raw CLIP | 95% bootstrap CI |
| --- | --- | --- | --- |
| prompt_ensemble | 0.7535 | +0.0303 | [-0.0185, +0.0787] |
| ensemble_tag_blend | 0.7838 | +0.0606 | [-0.0257, +0.1506] |
| fusion_ranker | 0.7490 | +0.0258 | [-0.0402, +0.0942] |
| diagonal_head_512 | 0.7154 | -0.0078 | [-0.0955, +0.0763] |


### 3.5 Testing the tag blend for a confound

The relevance judgments were written while the gallery tags were visible, so the tag blend could be rewarded for sharing vocabulary with the tags rather than for better retrieval. Rather than note that as a caveat and move on, the clean split's queries were partitioned by whether a query shares a content word with any tag of its own relevant paintings:

| query group | queries | raw CLIP | improved | Δ nDCG@5 |
| --- | --- | --- | --- | --- |
| shares a tag word | 11 | 0.6552 | 0.7739 | +0.1187 |
| no shared tag word | 9 | 0.8063 | 0.7959 | -0.0104 |

The answer is uncomfortable and worth stating directly: the gain is **+0.1187** on queries that share a tag word and **-0.0104** on queries that do not. The tag blend's apparent benefit is therefore largely lexical overlap between the queries and the tags, not a general retrieval improvement. Prompt ensembling, which has no such confound, is the component that can be defended. The frozen configuration was **not** changed in response to this analysis — doing so would repeat exactly the error described in 3.3, choosing a configuration by held-out data — but a future version should either drop the tag blend or validate it against judgments written without the tags in view.


### 3.6 Successes, failures and limitations

**Successes.** Raw CLIP is already a strong retriever on this gallery, and prompt ensembling improves it consistently and for free. The queries it handles best are the ones describing concrete subject matter — a nightclub, a vase of flowers, a beach.

**Failures.** Queries about technique rather than subject ("thick impasto paint with visible ridges") are much weaker, which is unsurprising: CLIP's training signal is captions, and captions describe subjects far more often than they describe brushwork. Queries about mood ("a melancholy, gloomy mood") are similarly unreliable.

**Limitations.** Twenty paintings and twenty queries per split is a small evaluation, and the confidence intervals above show it. CLIP has almost certainly seen these canonical paintings during pretraining, so absolute scores are optimistic; the baseline and the improvement share the same encoder, so the *comparison* remains internally valid even though the absolute level is not a generalisation estimate.


## Part 4 — Application integration

The UI is the file supplied with the assignment, unmodified. All inference lives in `ArtEngine`, which loads saved checkpoints and runs them; it never trains.

| screen | engine method | what happens |
| --- | --- | --- |
| Subject | `analyze_subject` | runs the final analyzer, returns the species/breed hierarchy and per-class scores, or a rejection with a reason when the open-set score is below the calibrated threshold |
| Generate (manual) | `stylize` | one style transfer with the weights set in the sidebar; no search, which is what makes it useful for exploring weights by eye |
| Generate (baseline) | `generate(mode='baseline')` | one paint with the frozen baseline |
| Generate (enhanced) | `generate(mode='enhanced')` | the classifier-guided candidate search; on any failure it returns the baseline image and sets `fallback_reason`, so the screen always gets a picture |
| Feature panel B | `match_style` | ranks the gallery for a text description; the user picks one and the normal Generate path paints it |
| Models tab | `model_card` | names the checkpoints actually loaded and their measured scores |

**Integration notes.** Models load lazily, so the first screen draws immediately and a tab only pays for the models it needs — loading VGG-19, CLIP and two ResNets at import time made startup unpleasant. The engine declares `style_policy['enhancement']['uses_search'] = True`, which is what makes the sidebar show a trials control and pass `trials=` through. Because the UI hands `generate` the painting's *title* rather than its filename, the engine maps titles back to gallery filenames, and falls back to the baseline when a painting is not one the style classifier knows.

**Tests.** `tests/run_tests.py` covers the mathematics (Gram matrices, ranking metrics, the image metrics, the open-set statistics), the style-transfer implementation (hooks fire, the backbone stays frozen, gradient reaches the pixels, losses fall, a zero style weight leaves the photo alone, repeat runs match), the data discipline (splits disjoint, duplicate groups intact, evaluation photos absent from every training source), the engine's API contract, and the Streamlit app driven headlessly end to end. `tests/smoke_mps.py` separately checks every MPS-dependent operation.


## Visual appendix

For each of the 20 final content photographs: the content image, the style reference, the baseline output and the classifier-enhanced output, side by side and at the same resolution.

| # | content photo | style reference | candidate chosen | Δ CLIP content | Δ colour distance |
| --- | --- | --- | --- | --- | --- |
| 01 | content_01 | vangogh-poets-garden.jpg | coarsex4 | -0.0204 | +0.0351 |
| 02 | content_02 | cezanne-bay-of-marseille.jpg | coarsex0.25 | -0.0056 | +0.0162 |
| 03 | content_03 | vangogh-moulin-de-blute-fin.jpg | coarsex1 | +0.0610 | +0.0230 |
| 04 | content_04 | vangogh-fishing-in-spring.jpg | coarsex0.25 | -0.0130 | +0.0362 |
| 05 | content_05 | cross-beach-at-cabasson.jpg | coarsex0.25 | +0.0554 | +0.0788 |
| 06 | content_06 | signac-les-andelys.jpg | coarsex0.25 | +0.0173 | +0.0361 |
| 07 | content_07 | vangogh-fishing-in-spring.jpg | coarsex0.25 | +0.0446 | +0.0343 |
| 08 | content_08 | cezanne-bay-of-marseille.jpg | coarsex0.25 | +0.1229 | +0.0218 |
| 09 | content_09 | redon-still-life-with-flowers.jpg | coarsex1 | -0.0287 | +0.0086 |
| 10 | content_10 | seurat-grande-jatte.jpg | coarsex4 | -0.1016 | +0.0237 |
| 11 | content_11 | vangogh-moulin-de-blute-fin.jpg | finex0.25 | +0.0200 | -0.0015 |
| 12 | content_12 | vangogh-la-berceuse.jpg | uniformx4 | -0.0064 | +0.0022 |
| 13 | content_13 | seurat-grande-jatte.jpg | coarsex4 | -0.0477 | +0.0197 |
| 14 | content_14 | vangogh-self-portrait-1887.jpg | coarsex0.25 | +0.0676 | +0.0277 |
| 15 | content_15 | cross-beach-at-cabasson.jpg | finex1 | +0.0073 | -0.0015 |
| 16 | content_16 | vangogh-la-berceuse.jpg | coarsex1 | -0.0130 | +0.0071 |
| 17 | content_17 | vangogh-la-berceuse.jpg | coarsex4 | -0.0194 | +0.0281 |
| 18 | content_18 | gauguin-te-raau-rahi.jpg | coarsex0.25 | +0.0747 | +0.0097 |
| 19 | content_19 | vangogh-self-portrait-1887.jpg | coarsex4 | -0.0940 | +0.0212 |
| 20 | content_20 | vangogh-self-portrait-1887.jpg | coarsex1 | +0.0291 | +0.0215 |

Positive Δ CLIP content is better; positive Δ colour distance is worse. Both columns are the enhancement minus the baseline, so the table is the per-image detail behind the summary in §2.6.


![1. content_01 × vangogh-poets-garden — content, style reference, baseline, enhanced (coarsex4). Δ CLIP content -0.020, Δ edge agreement -0.009, Δ colour distance +0.035 — the enhancement loses on content here, which is the failure mode to look for: the chosen candidate over-stylised this photograph.](figures/eval20/pair_01.jpg)

*1. content_01 × vangogh-poets-garden — content, style reference, baseline, enhanced (coarsex4). Δ CLIP content -0.020, Δ edge agreement -0.009, Δ colour distance +0.035 — the enhancement loses on content here, which is the failure mode to look for: the chosen candidate over-stylised this photograph.*


![2. content_02 × cezanne-bay-of-marseille — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content -0.006, Δ edge agreement +0.040, Δ colour distance +0.016 — little visible difference in content, with the palette moved away from the painting — the enhancement paid its cost for nothing.](figures/eval20/pair_02.jpg)

*2. content_02 × cezanne-bay-of-marseille — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content -0.006, Δ edge agreement +0.040, Δ colour distance +0.016 — little visible difference in content, with the palette moved away from the painting — the enhancement paid its cost for nothing.*


![3. content_03 × vangogh-moulin-de-blute-fin — content, style reference, baseline, enhanced (coarsex1). Δ CLIP content +0.061, Δ edge agreement +0.006, Δ colour distance +0.023 — a clear case of the trade-off — visibly more of the photograph survives, at a palette further from the painting.](figures/eval20/pair_03.jpg)

*3. content_03 × vangogh-moulin-de-blute-fin — content, style reference, baseline, enhanced (coarsex1). Δ CLIP content +0.061, Δ edge agreement +0.006, Δ colour distance +0.023 — a clear case of the trade-off — visibly more of the photograph survives, at a palette further from the painting.*


![4. content_04 × vangogh-fishing-in-spring — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content -0.013, Δ edge agreement +0.030, Δ colour distance +0.036 — little visible difference in content, with the palette moved away from the painting — the enhancement paid its cost for nothing.](figures/eval20/pair_04.jpg)

*4. content_04 × vangogh-fishing-in-spring — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content -0.013, Δ edge agreement +0.030, Δ colour distance +0.036 — little visible difference in content, with the palette moved away from the painting — the enhancement paid its cost for nothing.*


![5. content_05 × cross-beach-at-cabasson — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content +0.055, Δ edge agreement +0.038, Δ colour distance +0.079 — a clear case of the trade-off — visibly more of the photograph survives, at a palette further from the painting.](figures/eval20/pair_05.jpg)

*5. content_05 × cross-beach-at-cabasson — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content +0.055, Δ edge agreement +0.038, Δ colour distance +0.079 — a clear case of the trade-off — visibly more of the photograph survives, at a palette further from the painting.*


![6. content_06 × signac-les-andelys — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content +0.017, Δ edge agreement +0.050, Δ colour distance +0.036 — little visible difference in content, with the palette moved away from the painting — the enhancement paid its cost for nothing.](figures/eval20/pair_06.jpg)

*6. content_06 × signac-les-andelys — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content +0.017, Δ edge agreement +0.050, Δ colour distance +0.036 — little visible difference in content, with the palette moved away from the painting — the enhancement paid its cost for nothing.*


![7. content_07 × vangogh-fishing-in-spring — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content +0.045, Δ edge agreement +0.034, Δ colour distance +0.034 — a clear case of the trade-off — visibly more of the photograph survives, at a palette further from the painting.](figures/eval20/pair_07.jpg)

*7. content_07 × vangogh-fishing-in-spring — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content +0.045, Δ edge agreement +0.034, Δ colour distance +0.034 — a clear case of the trade-off — visibly more of the photograph survives, at a palette further from the painting.*


![8. content_08 × cezanne-bay-of-marseille — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content +0.123, Δ edge agreement +0.015, Δ colour distance +0.022 — a clear case of the trade-off — visibly more of the photograph survives, at a palette further from the painting.](figures/eval20/pair_08.jpg)

*8. content_08 × cezanne-bay-of-marseille — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content +0.123, Δ edge agreement +0.015, Δ colour distance +0.022 — a clear case of the trade-off — visibly more of the photograph survives, at a palette further from the painting.*


![9. content_09 × redon-still-life-with-flowers — content, style reference, baseline, enhanced (coarsex1). Δ CLIP content -0.029, Δ edge agreement -0.002, Δ colour distance +0.009 — the enhancement loses on content here, which is the failure mode to look for: the chosen candidate over-stylised this photograph.](figures/eval20/pair_09.jpg)

*9. content_09 × redon-still-life-with-flowers — content, style reference, baseline, enhanced (coarsex1). Δ CLIP content -0.029, Δ edge agreement -0.002, Δ colour distance +0.009 — the enhancement loses on content here, which is the failure mode to look for: the chosen candidate over-stylised this photograph.*


![10. content_10 × seurat-grande-jatte — content, style reference, baseline, enhanced (coarsex4). Δ CLIP content -0.102, Δ edge agreement +0.007, Δ colour distance +0.024 — the enhancement loses on content here, which is the failure mode to look for: the chosen candidate over-stylised this photograph.](figures/eval20/pair_10.jpg)

*10. content_10 × seurat-grande-jatte — content, style reference, baseline, enhanced (coarsex4). Δ CLIP content -0.102, Δ edge agreement +0.007, Δ colour distance +0.024 — the enhancement loses on content here, which is the failure mode to look for: the chosen candidate over-stylised this photograph.*


![11. content_11 × vangogh-moulin-de-blute-fin — content, style reference, baseline, enhanced (finex0.25). Δ CLIP content +0.020, Δ edge agreement +0.021, Δ colour distance -0.002 — the enhancement wins on both axes here: closer to the painting's palette and closer to the photograph.](figures/eval20/pair_11.jpg)

*11. content_11 × vangogh-moulin-de-blute-fin — content, style reference, baseline, enhanced (finex0.25). Δ CLIP content +0.020, Δ edge agreement +0.021, Δ colour distance -0.002 — the enhancement wins on both axes here: closer to the painting's palette and closer to the photograph.*


![12. content_12 × vangogh-la-berceuse — content, style reference, baseline, enhanced (uniformx4). Δ CLIP content -0.006, Δ edge agreement -0.025, Δ colour distance +0.002 — little visible difference in content, with the palette moved away from the painting — the enhancement paid its cost for nothing.](figures/eval20/pair_12.jpg)

*12. content_12 × vangogh-la-berceuse — content, style reference, baseline, enhanced (uniformx4). Δ CLIP content -0.006, Δ edge agreement -0.025, Δ colour distance +0.002 — little visible difference in content, with the palette moved away from the painting — the enhancement paid its cost for nothing.*


![13. content_13 × seurat-grande-jatte — content, style reference, baseline, enhanced (coarsex4). Δ CLIP content -0.048, Δ edge agreement -0.014, Δ colour distance +0.020 — the enhancement loses on content here, which is the failure mode to look for: the chosen candidate over-stylised this photograph.](figures/eval20/pair_13.jpg)

*13. content_13 × seurat-grande-jatte — content, style reference, baseline, enhanced (coarsex4). Δ CLIP content -0.048, Δ edge agreement -0.014, Δ colour distance +0.020 — the enhancement loses on content here, which is the failure mode to look for: the chosen candidate over-stylised this photograph.*


![14. content_14 × vangogh-self-portrait-1887 — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content +0.068, Δ edge agreement +0.044, Δ colour distance +0.028 — a clear case of the trade-off — visibly more of the photograph survives, at a palette further from the painting.](figures/eval20/pair_14.jpg)

*14. content_14 × vangogh-self-portrait-1887 — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content +0.068, Δ edge agreement +0.044, Δ colour distance +0.028 — a clear case of the trade-off — visibly more of the photograph survives, at a palette further from the painting.*


![15. content_15 × cross-beach-at-cabasson — content, style reference, baseline, enhanced (finex1). Δ CLIP content +0.007, Δ edge agreement +0.003, Δ colour distance -0.001 — the enhancement wins on both axes here: closer to the painting's palette and closer to the photograph.](figures/eval20/pair_15.jpg)

*15. content_15 × cross-beach-at-cabasson — content, style reference, baseline, enhanced (finex1). Δ CLIP content +0.007, Δ edge agreement +0.003, Δ colour distance -0.001 — the enhancement wins on both axes here: closer to the painting's palette and closer to the photograph.*


![16. content_16 × vangogh-la-berceuse — content, style reference, baseline, enhanced (coarsex1). Δ CLIP content -0.013, Δ edge agreement +0.007, Δ colour distance +0.007 — little visible difference in content, with the palette moved away from the painting — the enhancement paid its cost for nothing.](figures/eval20/pair_16.jpg)

*16. content_16 × vangogh-la-berceuse — content, style reference, baseline, enhanced (coarsex1). Δ CLIP content -0.013, Δ edge agreement +0.007, Δ colour distance +0.007 — little visible difference in content, with the palette moved away from the painting — the enhancement paid its cost for nothing.*


![17. content_17 × vangogh-la-berceuse — content, style reference, baseline, enhanced (coarsex4). Δ CLIP content -0.019, Δ edge agreement +0.005, Δ colour distance +0.028 — little visible difference in content, with the palette moved away from the painting — the enhancement paid its cost for nothing.](figures/eval20/pair_17.jpg)

*17. content_17 × vangogh-la-berceuse — content, style reference, baseline, enhanced (coarsex4). Δ CLIP content -0.019, Δ edge agreement +0.005, Δ colour distance +0.028 — little visible difference in content, with the palette moved away from the painting — the enhancement paid its cost for nothing.*


![18. content_18 × gauguin-te-raau-rahi — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content +0.075, Δ edge agreement +0.055, Δ colour distance +0.010 — a clear case of the trade-off — visibly more of the photograph survives, at a palette further from the painting.](figures/eval20/pair_18.jpg)

*18. content_18 × gauguin-te-raau-rahi — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content +0.075, Δ edge agreement +0.055, Δ colour distance +0.010 — a clear case of the trade-off — visibly more of the photograph survives, at a palette further from the painting.*


![19. content_19 × vangogh-self-portrait-1887 — content, style reference, baseline, enhanced (coarsex4). Δ CLIP content -0.094, Δ edge agreement -0.001, Δ colour distance +0.021 — the enhancement loses on content here, which is the failure mode to look for: the chosen candidate over-stylised this photograph.](figures/eval20/pair_19.jpg)

*19. content_19 × vangogh-self-portrait-1887 — content, style reference, baseline, enhanced (coarsex4). Δ CLIP content -0.094, Δ edge agreement -0.001, Δ colour distance +0.021 — the enhancement loses on content here, which is the failure mode to look for: the chosen candidate over-stylised this photograph.*


![20. content_20 × vangogh-self-portrait-1887 — content, style reference, baseline, enhanced (coarsex1). Δ CLIP content +0.029, Δ edge agreement +0.012, Δ colour distance +0.022 — a clear case of the trade-off — visibly more of the photograph survives, at a palette further from the painting.](figures/eval20/pair_20.jpg)

*20. content_20 × vangogh-self-portrait-1887 — content, style reference, baseline, enhanced (coarsex1). Δ CLIP content +0.029, Δ edge agreement +0.012, Δ colour distance +0.022 — a clear case of the trade-off — visibly more of the photograph survives, at a palette further from the painting.*

