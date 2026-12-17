# AI Art Studio — Introduction to Deep Learning, final project

*Report generated 2026-12-17*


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

**Keeping related images together.** The assignment requires duplicates and related versions of the same image to stay in one split. Rather than assume the dataset has none, every training/validation image was fingerprinted with an 8×8 difference hash. Pairs within a Hamming distance of 4 that share at least one 16-bit block of the hash (blocks shared by more than 400 images are skipped, but none was that large) were merged into groups with union-find. That found **11 groups covering 23 images**. The block shortcut compares every pair up to distance 3 but can miss pairs at exactly distance 4. An all-pairs check over all 7,349 images (`src/check_duplicates.py`) found that it missed none of the 13 near-duplicate pairs inside trainval. Splitting is then done over groups, never over individual images, so no near-duplicate pair straddles the train/validation boundary. The official `test` split is left exactly as published. It is never used for training or tuning. It is scored only after a model and its settings are fixed: once per saved model, and by the open-set calibration script for §1.5.

The split code never compared the test split with trainval. The same all-pairs check finds **23 test images with a near-identical copy in trainval** (20 with identical hashes, 3 at distance 1). Removing them (each model gets 22 of the 23 right) changes test accuracy from 88.74% to 88.70% (baseline), 90.49% to 90.46% (fine-tuned) and 89.92% to 89.88% (hierarchical), so the order of the models does not change. We did not re-split, because that would mean retraining.

**Transforms.** Training, both strengths: random resized crop to 224 px (scale 0.65–1.0) and horizontal flip, then ImageNet normalisation. The 'standard' strength adds colour jitter (0.25, 0.25, 0.25, 0.04), ±12° rotation and random erasing (p = 0.25). The frozen baseline used 'standard'. Optuna searched the strength and chose 'light' (crop and flip only), and both fine-tuned models use it. Evaluation: resize the short side to 255 px (224 × 1.14), centre crop 224 px, ImageNet normalisation.


![Class distribution of Oxford-IIIT Pet across the three splits.](figures/part1_class_distribution.png)

*Class distribution of Oxford-IIIT Pet across the three splits.*


### 1.2 Baseline and fine-tuned model

Both models share a ResNet-18 backbone pretrained on ImageNet.

* **Baseline** — the backbone is completely frozen and only the classification head is trained. One detail decides whether the comparison means anything: a frozen backbone's BatchNorm layers are kept in `eval` mode, so their running statistics cannot keep adapting to the pet images. Without that, the "frozen" baseline quietly keeps learning and the comparison is not a comparison.
* **Fine-tuned** — the last residual stage (or the last two, which Optuna chose between) is unfrozen and trained together with the head, with a lower learning rate for the backbone than for the head.

**How the models were trained.** All three use cross-entropy, AdamW, 1 warm-up epoch then a cosine learning-rate schedule, and keep the epoch with the best validation accuracy (early stopping). The two retrained fine-tuned models ran up to 18 epochs with patience 6, longer than the 12-epoch search trials. The hierarchical model reuses the flat model's best settings and adds a species cross-entropy term with weight 0.3; it was not tuned separately.

| setting | frozen baseline | fine-tuned, flat | fine-tuned + hierarchy |
| --- | --- | --- | --- |
| trained part | head only | layer4 + head | layer4 + both heads |
| head | dropout + linear | dropout + linear | dropout + linear |
| epochs (max) / patience | 15 / 5 | 18 / 6 | 18 / 6 |
| head lr / backbone lr | 0.003 / — (frozen) | 0.00195 / 4.58e-05 | 0.00195 / 4.58e-05 |
| batch size | 32 | 32 | 32 |
| weight decay | 0.0001 | 0.000439 | 0.000439 |
| dropout | 0.2 | 0.0579 | 0.0579 |
| label smoothing | 0.05 | 0 | 0 |
| augmentation | standard | light | light |
| loss | breed CE | breed CE | breed CE + 0.3 × species CE |

| model | val top-1 | test top-1 | test macro-F1 | test top-5 | train time |
| --- | --- | --- | --- | --- | --- |
| frozen backbone (baseline) | 91.9% | 88.7% | 88.6% | 99.0% | 1.4 min |
| fine-tuned, flat 37-way | 93.1% | 90.5% | 90.4% | 99.2% | 3.5 min |
| fine-tuned + hierarchy (app model, extension) | 92.8% | 89.9% | 89.7% | 99.3% | 3.8 min |

**Weights & Biases.** Every run logs its full configuration and its per-epoch training and validation metrics to the project `ai-art-studio-analyzer`: the frozen baseline, each Optuna trial, both retrained finalists and the Part-2 style classifier. The runs were recorded with `WANDB_MODE=offline` so that no credential was ever handled by the training code, and are synced to the dashboard with `wandb sync wandb/offline-run-*`. The curves below are re-plotted from the same per-epoch records that were logged, so this report does not depend on the dashboard being reachable.


![Training and validation curves for every Part-1 model: dashed lines are training, solid are validation. Re-plotted from the per-epoch records that were logged to Weights & Biases.](figures/part1_training_curves.png)

*Training and validation curves for every Part-1 model: dashed lines are training, solid are validation. Re-plotted from the per-epoch records that were logged to Weights & Biases.*


![The graded comparison: all models on the same held-out test set of 3669 images.](figures/part1_test_comparison.png)

*The graded comparison: all models on the same held-out test set of 3669 images.*

**Which model is "the" fine-tuned model.** The assignment says to select the final configuration on validation and then compare it with the baseline on the test set. Validation prefers the flat 37-way fine-tuned model by 2 of 738 images (93.1% vs 92.8%); we followed the rule and use the flat model in the graded comparison. The hierarchical model is the extension and is reported in §1.5. The app loads it; it adds the species level to the app's answer. It costs 0.57 points of test breed accuracy against the flat model.


### 1.3 Is the improvement real, and where does it come from?

The headline gap is 88.7% → 90.5% top-1, which sounds small. Stated as error rather than accuracy it is less modest: the frozen baseline gets 11.3% of the test set wrong and the fine-tuned model 9.5%, which removes 15% of the remaining errors.

Because both models were evaluated on the *same* images, the right test is McNemar's on the paired predictions, not a two-proportion test. Of the 238 images where exactly one of the two models is right, the fine-tuned model is right on **151** and the baseline on **87** (exact two-sided p = 4.01e-05).

The per-class picture matters more than the average. Fine-tuning is not uniformly better: it wins on the classes the frozen features handle worst and loses a little on a few it already handled well.


**Why the headline gap is modest.** A frozen ImageNet backbone is unusually strong on this task for a reason worth confronting rather than hiding: ImageNet-1k itself contains many cat and dog breeds. Of the 37 Oxford-IIIT Pet breeds, **25 have their own ImageNet-1k class** and 12 do not. Splitting the test set along that line separates "the features were already built for this" from "the model had to learn something new":

| test subset | breeds | images | baseline | fine-tuned | Δ | errors removed | McNemar p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| has imagenet class | 25 | 2483 | 90.8% | 91.4% | +0.6 pt | 7% | 0.203 |
| no imagenet class | 12 | 1186 | 84.4% | 88.5% | +4.1 pt | 26% | 6.78e-06 |

That is the explanation. Where ImageNet-1k already has the breed as a class, fine-tuning changes nothing that survives a significance test (+0.6 pt, p = 0.203) — the frozen features were already built for that job. Where it does not, fine-tuning gains +4.1 pt (p = 6.78e-06). Most of the benefit comes from the breeds the pretrained network had never been asked to separate: 49 of the 64 net extra correct test images (77%), although 3 of the 5 largest per-class gains are ImageNet breeds. This split rests on a hand-made breed-to-class mapping with 2 judgement calls (American Pit Bull Terrier → 'American Staffordshire terrier', Egyptian Mau → 'Egyptian cat'). Counting those as 'no class' would put all 64 in the no-class group. 68% of the test set (2483 of 3669 images) is made of breeds ImageNet already has, which is why the average gain is modest.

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

**Limitation.** The baseline used fixed settings (standard augmentation, label smoothing 0.05), while the fine-tuned model's settings were chosen by 30 Optuna trials and use light augmentation and no label smoothing. In the search, the completed trials with light augmentation averaged 0.7 points higher validation accuracy than the completed ones with standard augmentation (92.83% against 92.11%; 9 and 4 trials). The two groups are not matched: the 4 standard trials are the search's first 4 (random, never pruned), and all used label smoothing 0.1, so this is a hint, not a controlled comparison. So part of the measured gain may come from these settings rather than from unfreezing layer4. A baseline trained with the same augmentation and label smoothing would separate the two. We did not run it.


### 1.4 Optuna search

**Objective.** validation top-1 breed accuracy (held-out test set never used here)  
**Sampler.** TPESampler(multivariate=True, seed=1337)  
**Pruner.** MedianPruner(n_startup_trials=5, n_warmup_steps=3)  
**Budget.** 30 trials of at most 12 epochs, with early stopping after 4 epochs without improvement. 13 completed and 17 were stopped by the median pruner.

| hyperparameter | search range | selected |
| --- | --- | --- |
| head_lr | log-uniform 1e-4 .. 1e-2 | 0.00195 |
| backbone_lr | log-uniform 1e-5 .. 1e-3 | 4.58e-05 |
| batch_size | categorical {16, 32, 64} | 32 |
| weight_decay | log-uniform 1e-5 .. 1e-2 | 0.000439 |
| dropout | uniform 0.0 .. 0.5 | 0.0579 |
| unfreeze | categorical {1, 2}  (layer4, or layer3+layer4) | 1 |
| label_smoothing | categorical {0.0, 0.05, 0.1} | 0 |
| aug | categorical {light, standard} | light |
| head_hidden | categorical {0, 256} | 0 |

Best validation top-1 during the search: **93.1%**. The final configuration was selected on validation only; the test set was not consulted at any point in the search.


![Optuna search history and the effect of the head learning rate.](figures/part1_optuna.png)

*Optuna search history and the effect of the head learning rate.*


### 1.5 Extension — hierarchical classification with open-set rejection

The menu offers hierarchical classification, and the dataset supplies the hierarchy for free, but measuring it alone would have been uninformative: the species level is already solved. The species implied by the predicted breed is already correct on 99.7% of validation images, so a species head has almost nothing left to win. Rather than present a table of non-results, the extension was combined with the problem the app actually has.

The app accepts any photograph. A closed-set classifier must answer "Abyssinian" to a picture of a waterfall, because it has no way to say "none of my 37 classes". The extension therefore adds a third decision above the hierarchy:

> **not a pet** → **which species** → **which breed**

**How the hierarchical model is built.** It shares the backbone and adds a second linear head for cat/dog, trained jointly with loss = breed CE + 0.3 × species CE.

**The hierarchical model itself.** On the same test set it reaches 89.9% breed top-1 against the baseline's 88.7% (10% of the errors removed, McNemar p = 0.00461), a little below the flat fine-tuned model (0.57 points, about 21 test images; one run of each, so we cannot say whether the species loss causes the gap). What it adds is the species level in the app's answer. The rejection rule does not use it (see below).

| quantity | value |
| --- | --- |
| species accuracy, explicit head | 99.5% |
| species accuracy, implied by the predicted breed | 99.3% |
| agreement between the two | 99.1% |
| breed accuracy when the species head is right | 90.1% |
| breed accuracy when the species head is wrong (19 images) | 52.6% |

The explicit species head barely differs from simply mapping the predicted breed to its parent, which is the finding: on this dataset the second head does not earn its place as a *classifier*. We also tested it as a second opinion for rejection. The two scores that use it beat the softmax score but not max-logit, so the shipped rule uses the breed head only.

**Protocol.** In-distribution: Oxford-IIIT Pet validation (738 images) for choosing, Oxford-IIIT Pet test (3669 images) for reporting. Out-of-distribution: Places365 val subset A (1000 images) for choosing, Places365 val subset B (1000 images) and Flowers102 test (500 images) for reporting. The threshold is set so that 95% of *validation* pet photos are accepted. the 20 personal photos are reported qualitatively only and never influenced the score choice or the threshold.

The threshold file `ood.json` changed after the Part 2 evaluation (between the last two freeze records). The current file takes an actual validation score as the threshold (`method="lower"`). The regeneration also re-scored the 20 personal photos; the script scores them only after the score and threshold are fixed.

*Why these five scores, and why the softmax one is the weakest.* A softmax throws away the overall magnitude of the logits: it is invariant to adding a constant to all of them and, more importantly, a confidently-wrong input can produce one large logit relative to the others and so a high maximum probability. The quantity that actually distinguishes "this looks like something I was trained on" is the *size* of the evidence, not its distribution across classes. Max-logit keeps that magnitude directly; the negative energy `logsumexp(logits)` keeps it in a smoother form, and is proportional to the log of the unnormalised density a softmax classifier implicitly assigns to an input, which is why it is a principled out-of-distribution score rather than a heuristic. The two hierarchy-based scores are included because the species head gives a second, coarser opinion: if an image is not even confidently a cat or a dog, the breed prediction deserves less trust.

| rejection score | AUROC (selection) | threshold | TPR | FPR |
| --- | --- | --- | --- | --- |
| msp_breed | 0.9795 | 0.6174 | 95.1% | 16.5% |
| maxlogit_breed | 0.9901 | 2.9824 | 95.1% | 2.2% |
| energy_breed | 0.9870 | 3.3079 | 95.1% | 1.4% |
| msp_species | 0.9845 | 0.9877 | 95.1% | 4.0% |
| hierarchy_prod | 0.9885 | 0.6123 | 95.1% | 8.6% |

**Selected:** `maxlogit_breed` at threshold 2.9824.

The rule picks the score with the highest AUROC on the selection data (validation pets against Places365 subset A), so it uses no held-out data. `energy_breed` would have given a lower false-accept rate on the calibration data at this operating point (1.4% against 2.2%), but a slightly lower AUROC.

| held-out evaluation | AUROC | TPR (pets kept) | FPR (non-pets accepted) |
| --- | --- | --- | --- |
| places subset b | 0.9827 | 92.4% | 2.1% |
| flowers102 | 0.9912 | 92.4% | 0.4% |
| MSP, same model (Places B) | 0.9676 | 93.0% | 17.0% |

On the test split the same threshold keeps only 92.4% of pet photos (279 of 3669 refused), below the 95% target. This is probably because the validation split also picked the epoch and the model, so its pets look slightly more confident than unseen ones, and a threshold set there is a little too strict. This is the extension's main cost.

`always_accept`, the behaviour of an ordinary closed-set classifier, is the baseline: it keeps 100% of pets and also accepts 100% of non-pets, so its AUROC is 0.5 by construction and it is not listed in the table above. Flowers102 is reported separately on purpose — it is a source the threshold was never calibrated against, so it is the real generalisation claim. Both held-out sources are far from pets (scenes and flowers). Apart from the parrot photos among the personal photos below, which are checked only qualitatively, we did not test other animals, which are probably the most likely false accepts in practice.


![Open-set rejection: the five scores compared, and the held-out operating point.](figures/part1_ood.png)

*Open-set rejection: the five scores compared, and the held-out operating point.*

Finally, a qualitative check that never influenced any choice: the 20 personal photos used for Part 2. **19 of 20** are rejected as not-a-pet. The set contains landscapes, buildings, people, a still life and three photographs of a parrot, none of which is one of the 37 breeds, so most of those rejections are correct. The two interesting cases are the two photographs that do contain a cat or a dog:

| photo | what it shows | score | threshold | outcome |
| --- | --- | --- | --- | --- |
| content_19.jpeg | a small dog filling the frame | 3.798 | 2.982 | accepted |
| content_14.jpeg | a person holding a cat, the cat partly behind a cushion | 2.831 | 2.982 | rejected |

The dog is accepted and classified; the cat is rejected, missing the threshold by 0.151. That is the one real error on this set, and it is the expected kind: the photograph is dominated by a person, with the animal small and partly occluded, which is exactly the regime a classifier trained on Oxford-IIIT Pet's centred animal portraits has not seen. It also illustrates the cost of the operating point — choosing a threshold that keeps 95% of validation pet photographs (92.4% on test) necessarily rejects some cluttered ones.


![The rejection score on the 20 personal photos against the validation-calibrated threshold (qualitative only).](figures/part1_ood_personal.png)

*The rejection score on the 20 personal photos against the validation-calibrated threshold (qualitative only).*


## Part 2 — Generative Engine


### 2.1 Implementation

Gatys, Ecker and Bethge's method, written from scratch.

* **Activations via hooks.** A frozen VGG-19 is wrapped in a module that registers a `forward_hook` on each named convolution and collects its output during a single forward pass, rather than slicing the network into pieces. One pass yields every activation the losses need, and the hooks are removable, so the same instance serves different layer configurations.
* **Content loss.** Mean squared error between the activations of the generated image and the content photo at `conv4_2`.
* **Style loss.** For each style layer, the Gram matrix `G = F Fᵀ / (C·H·W)` of the activations is compared by mean squared error with the painting's. The mean squared error then averages over the C×C entries of the Gram matrix. Compared with the per-layer loss in Gatys et al. (and the lecture), each layer's term here therefore carries an extra factor 4/C². So, compared with that formula, the two 512-channel layers (`conv4_1`, `conv5_1`) get 64 times less weight than `conv1_1`, which has 64 channels. We did not measure the actual per-layer loss sizes. This is part of the frozen method.

  *Why a Gram matrix is a reasonable description of style.* Entry `G[i,j]` is the average co-activation of feature maps `i` and `j` over all spatial positions. Averaging over position is the key step: it discards *where* each feature fired and keeps only *how often features fire together*. What survives is a second-order summary of the texture — which strokes, edges and colours co-occur — with the layout thrown away, which is close to what we mean informally by a painter's handling. Matching Gram matrices is matching the second moments of the feature distribution, so this is a moment-matching objective between two distributions of patches rather than a comparison of two pictures. It also explains both of the method's characteristic failures: it cannot tell a painting's composition from its brushwork, so it transfers neither reliably, and because early layers respond mostly to colour and fine strokes while deep layers respond to larger forms, *which* layers are weighted decides what kind of style comes across — a fact that turns out to drive this project's Part-2 result (§2.9).
* **What is optimised.** Only the pixels of the generated image. Every VGG-19 parameter has `requires_grad=False` and the network stays in `eval` mode; a unit test asserts both, and another asserts that gradient reaches the input pixels.
* **Pooling.** Max-pooling is replaced by average pooling, which Gatys et al. report gives slightly more pleasing results.


### 2.2 Choosing the optimiser — a problem worth reporting

L-BFGS is the usual choice for this method. On the development set it produced something impossible: as the style weight *increased*, the achieved style loss sometimes *increased* too, and images at the largest weight looked **less** stylised than at a smaller one. A larger weight cannot make the objective's own style term worse, so this had to be the optimiser, not the loss.

We did not log the line search, so we cannot say exactly why. The logged losses do not show a stall: at the largest weight L-BFGS's logged content loss is on average larger than Adam's (0.337 against 0.301; larger on 2 of the 3 pairs). Two features of our set-up may contribute: we run one L-BFGS iteration per step and clamp the pixels to [0, 1] after each step outside the optimiser, which invalidates L-BFGS's curvature memory. The losses we log are also those of the last loss evaluation, which for L-BFGS may be a line-search trial point rather than the final image. The two optimisers were compared directly on the same pairs, step count and resolution:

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

Adam is used for the baseline because, in this set-up, its achieved style loss falls as the style weight rises, while L-BFGS's does not; L-BFGS is also slower per image here (64 s against 25 s).


![The same pairs under both optimisers. L-BFGS loses stylisation at the largest style weight instead of gaining it.](figures/optimizer_comparison.jpg)

*The same pairs under both optimisers. L-BFGS loses stylisation at the largest style weight instead of gaining it.*


### 2.3 Tuning the baseline by visual inspection

The development set is **6 fixed (photo, painting) pairs**. The photos are Places365 validation scenes (vineyard, river, beach, church, alley, florist), one per category, chosen with a fixed seed by `src/build_dev_content.py` (which builds 14 such photos; the other 8 were never used). They cover 6 of the 20 paintings. Its provenance is recorded in `data/dev_content/PROVENANCE.json`. It exists so that the 20 personal photos stay untouched: no parameter in this project was chosen by looking at them.

One limitation of that choice, recorded here: the Places365 validation images are distributed at 256 px, so rendering them at 384 px upsamples them slightly, while the personal photographs are 632 to 1536 px on the short side, which is the side resized to 384 (most are 945×2048 phone images), and are downsampled instead. The development images therefore carry a little less high-frequency detail than the evaluation ones.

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

A known confound, noticed after the policy was frozen and recorded in `tests/run_tests.py`: the profiles were meant to redistribute style weight across layers without changing its total, and they nearly do — uniform = 5, fine = 5.25, coarse = 5.25. Switching from `uniform` to either of the others therefore also raises the total style strength by 5%. That is small beside the 16-fold span of the multipliers and cannot account for the differences reported below, so it was left in place rather than breaking the freeze to fix it; the profiles should be normalised in a future version.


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

The rank correlation looks reassuring, but the only thing the search actually uses is the winner, and the short run picked a different winner about half the time. A likely reason is that a larger style weight converges more slowly, so a snapshot taken a third of the way through flatters the weaker candidates (no per-step loss curves were saved to confirm this).

The obvious repair is to let every candidate converge but at a smaller resolution, which costs a similar number of pixel-steps (we did not time it). Gram matrices are normalised per spatial position, so in principle the style term should transfer across resolution. It does not transfer well enough:

| screening scheme | mean rank correlation with the full run | mean agreement on the winner | best over λ |
| --- | --- | --- | --- |
| short run 100steps at 384px | 0.875 | 52% | 83% |
| full run 300steps at 192px | 0.820 | 21% | 50% |
| full run 300steps at 256px | 0.845 | 45% | 83% |

None of the three cheap schemes picks the full run's winner reliably (measured with the first objective; we did not repeat it for the final SSIM objective), so the screening stage was removed rather than kept as a shortcut that does not stand in for what it replaces. Every candidate is now painted at the full settings, which costs about nine times the baseline and is reported as such in §2.6.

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

Replacing the relative term with **absolute SSIM** against the content photograph fixes this. We expected SSIM to be comparable across images: a photograph full of fine detail should lose structural similarity faster, and so be penalised earlier. With `J = log p(target) + μ·SSIM` the search produces a genuine spread of per-image choices and agrees with the human pick of the style-weight multiplier on 4 of 6 development pairs against a 1-in-3 chance rate. μ was set to 16, the middle of the range 8–24 over which the selection is non-degenerate; with six development pairs the exact value is only weakly determined, and that is stated rather than presented as a tuned optimum.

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

**Metrics.** The two quantities the search optimises — the classifier probability and SSIM — are **not** used as evidence of quality. They are reported once, labelled as the objective. Quality is measured with quantities the search never sees. Two are treated as primary:

* **content preservation — CLIP image-to-image similarity** to the content photograph, computed with a network unrelated to both VGG-19 and the style classifier;
* **style match — colour earth-mover distance** to the painting.

The rest are secondary, and are reported with that status because seven metrics and six significance tests on twenty images would otherwise invite a multiple-comparisons objection. One caveat stated plainly: the Gram distance is computed at VGG layers the objective never uses, which makes it *held-out layers*, not an independent network.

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

"Better on" counts the photographs where the enhancement moved the metric in the direction that metric calls better, so a lower-is-better metric cannot be scored backwards. The last four rows are the artefact ratio, the style-transfer loop's own two losses, and the classifier probability the search maximises. None is a quality measure, so they are shown without a win count. SSIM, the search's other term, has a sign test like the quality metrics and so gets a win count, but it is labelled as the objective and is not used as evidence.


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

Quantitative style-transfer metrics are optional in the assignment and the two quantities the search optimises are disqualified as evidence, which leaves human judgement as the most direct measure available. A blinded study was therefore set up: all 20 pairs, the two outputs side by side as **A** and **B** with the method hidden, three questions per pair, each answered A, B or tie (which keeps the photograph better, which looks more like the painting, which is preferred overall), and the key written to a separate file.

> **Not produced yet:** the first, discarded attempt of the preference study (`reports/preference_study_attempt1/results.json` is not in this copy). Run `copy reports/preference_study_attempt1/ from the machine that holds it`.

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
| dev | 20 | develop and select (see §3.3 for how) |
| test | 20 | first held-out split (see 3.3) |
| final | 20 | main held-out split |

**Metrics.** Precision@1, Precision@5, nDCG@5, mean reciprocal rank and mean average precision, averaged over queries.


### 3.2 Baseline and the improvement

**Baseline.** The query is embedded as written and scored by cosine similarity against the paintings' image embeddings. Nothing is trained.

**Improvement, three components.**

1. *Prompt ensembling* — the query is placed into six natural-language templates and the normalised text embeddings are averaged, which is meant to make the score less sensitive to the exact wording (we did not test rephrasings directly). No parameters.
2. *Tag blend* — for each painting, its title, artist and curator tags from the gallery manifest are joined into one sentence (`<title> by <artist>: <tag>, <tag>, …`). That sentence is embedded as text and blended into the score with one weight.
3. *A lightweight ranking component* — two were tried: a 4-parameter fusion of four similarity features, and a 512-parameter diagonal re-weighting of CLIP's embedding space, both fitted with Adam on a pairwise hinge loss over every (relevant, non-relevant) painting pair of each training query; any grade above 0 counts as relevant. Fusion ranker: weights starting from an equal blend, 400 steps, learning rate 0.05, margin 0.5, and a penalty of the weight decay times the sum of squared weights; decay chosen from {0.01, 0.05, 0.1, 0.3, 1.0} by 5-fold CV (1.0, the largest value tried; the CV scores span only 0.010). Diagonal head: log-weights starting from plain CLIP, 300 steps, learning rate 0.05, margin 0.05, and a penalty of 0.02 times the mean squared log-weight (Adam's own weight decay is off). The snapshot kept is the one with the best nDCG@5 on its own training queries, so this is not early stopping on validation data.

| configuration | parameters fitted | dev nDCG@5 (5-fold CV if trained, else dev mean) | s.d. across 5 folds |
| --- | --- | --- | --- |
| baseline | 0 | 0.7745 | 0.154 |
| prompt_ensemble | 0 | 0.7818 | 0.159 |
| ensemble_tag_blend | 1 (picked from 6 values) | 0.7893 | 0.143 |
| fusion_ranker | 4 | 0.7625 | 0.103 |
| diagonal_head_512 | 512 | 0.7731 | 0.139 |


### 3.3 A protocol error, caught and corrected

The first version of this experiment selected the improvement by its score **on the development queries**. That picked the 512-parameter diagonal head. The first version's results were not saved. In the saved run, a head of the same design refitted on all 20 development queries scores nDCG@5 0.9752 on those queries, but 0.7731 under 5-fold cross-validation. Under cross-validation it also scores below raw CLIP (0.7731 against 0.7745), and on the `final` split, where it was scored for the ablation only, it scores 0.7154 against 0.7232 (§3.4).

The fix was to the protocol, not to the numbers. Selection now uses **5-fold cross-validation inside the development split**, which scores every *trained* configuration (the fusion ranker and the head) only on development queries it was not fitted on. Configurations with nothing to train (raw CLIP, prompt ensembling and each tag weight) are simply averaged over all 20 development queries. Two settings were then picked as the best of these same scores: the tag weight (best of 6) and the fusion ranker's weight decay (best of 5), so those two scores are optimistic. A third split of 20 new queries was added as a further test set.

Both held-out splits are reported below. The `test` split is reported for transparency; `eval/feature_b_queries.json` records that it was first scored under the earlier protocol, so it is not a clean estimate. The `final` split is the main result. In the run that produced these numbers, the configuration was chosen before either held-out split was scored. In the same run, the other 4 candidates were also scored on `final`, for the ablation table only.


![Development scores (5-fold CV if trained, else dev mean) against held-out `final` scores. The star is the in-sample fit of the 512-parameter head in the saved run.](figures/part3_feature_b.png)

*Development scores (5-fold CV if trained, else dev mean) against held-out `final` scores. The star is the in-sample fit of the 512-parameter head in the saved run.*


### 3.4 Held-out results

**Frozen configuration:** `ensemble_tag_blend` — prompt ensembling with a tag blend weight of 0.1, selected by the highest development nDCG@5 (see §3.3).


**`test` split** (reported for transparency; first scored under the earlier protocol)

| metric | raw CLIP | improved | Δ | 95% bootstrap CI of Δ |
| --- | --- | --- | --- | --- |
| p_at_1 | 0.8500 | 0.8500 | +0.0000 | [-0.2000, +0.2000] |
| p_at_5 | 0.4200 | 0.4100 | -0.0100 | [-0.0400, +0.0200] |
| ndcg_at_5 | 0.7910 | 0.7787 | -0.0122 | [-0.0630, +0.0466] |
| mrr | 0.8933 | 0.9250 | +0.0317 | [-0.0850, +0.1617] |
| ap | 0.7350 | 0.7425 | +0.0075 | [-0.0515, +0.0633] |


**`final` split** (main held-out result)

| metric | raw CLIP | improved | Δ | 95% bootstrap CI of Δ |
| --- | --- | --- | --- | --- |
| p_at_1 | 0.6000 | 0.8000 | +0.2000 | [+0.0000, +0.4500] |
| p_at_5 | 0.3600 | 0.3600 | +0.0000 | [-0.0700, +0.0600] |
| ndcg_at_5 | 0.7232 | 0.7838 | +0.0606 | [-0.0257, +0.1506] |
| mrr | 0.7767 | 0.8708 | +0.0942 | [-0.0200, +0.2108] |
| ap | 0.6495 | 0.7425 | +0.0930 | [+0.0209, +0.1674] |

P@5 cannot reach 1, because no held-out query has more than 4 relevant paintings; the best possible P@5 is 0.550 on `test` and 0.470 on `final`.


![Held-out comparison on both splits.](figures/part3_heldout.png)

*Held-out comparison on both splits.*

**Do the two splits disagree?** On the first split the difference is -0.0122 and on the clean split 0.0606. Both nDCG@5 intervals include zero, and the difference between the two splits' gains (+0.073, 95% CI [-0.031, +0.177]) is itself not resolved. The two splits also differ in baseline difficulty (0.7910 versus 0.7232). Each difference is therefore compared only against its own split's baseline, and the apparent disagreement between the two splits is consistent with sampling noise at twenty queries each. The reading the data supports is **not** "the improvement works on one split and not the other" but "the effect is positive on average and too small to resolve at this sample size". Of the 10 intervals in the two tables, only AP on the `final` split excludes zero; nDCG@5 was the metric fixed for selection in advance, and with 10 intervals one such result is not unexpected.

On the `final` split, each candidate against raw CLIP. For discussion only; nothing was selected from this table:

| component | nDCG@5 | Δ vs raw CLIP | 95% bootstrap CI |
| --- | --- | --- | --- |
| prompt_ensemble | 0.7535 | +0.0303 | [-0.0185, +0.0787] |
| ensemble_tag_blend | 0.7838 | +0.0606 | [-0.0257, +0.1506] |
| fusion_ranker | 0.7490 | +0.0258 | [-0.0402, +0.0942] |
| diagonal_head_512 | 0.7154 | -0.0078 | [-0.0955, +0.0763] |


### 3.5 Testing the tag blend for a confound

The relevance judgments were written while the gallery tags were visible, so the tag blend could be rewarded for sharing vocabulary with the tags rather than for better retrieval. Rather than note that as a caveat and move on, each held-out split's queries were partitioned by whether a query shares a content word with any tag of its own relevant paintings:

| split | query group | queries | raw CLIP | improved | Δ nDCG@5 |
| --- | --- | --- | --- | --- | --- |
| `final` | shares a tag word | 11 | 0.6552 | 0.7739 | +0.1187 |
| `final` | no shared tag word | 9 | 0.8063 | 0.7959 | -0.0104 |
| `test` | shares a tag word | 16 | 0.7854 | 0.7780 | -0.0074 |
| `test` | no shared tag word | 4 | 0.8131 | 0.7817 | -0.0314 |

On the `final` split the gain is **+0.1187** on queries that share a tag word and **-0.0104** on queries that do not. This split does not isolate the tag blend. Prompt ensembling alone, which never sees the tags, shows the same pattern on the same queries (+0.0691 against -0.0172). The tag blend's own step on top of ensembling is +0.0495 on tag-word queries and +0.0068 on the others, which fits the lexical-overlap concern. But the two groups also differ in difficulty: raw CLIP scores 0.6552 on the tag-word queries and 0.8063 on the others. Split at raw CLIP's median instead (harder half first), ensembling gains +0.0659 against -0.0053, and the tag blend's own step +0.0582 against +0.0023. On the `test` split the chosen configuration shows no gain in either group (-0.0074, n = 16; -0.0314, n = 4). With twenty queries per split, the data cannot tell a lexical-overlap effect from a difficulty effect, and for neither component does the 95% interval of its overall gain exclude zero (§3.4). The frozen configuration was not changed in response to this analysis. A future version should either drop the tag blend or validate it against judgments written without the tags in view.


### 3.6 Successes, failures and limitations

**Successes.** Raw CLIP is already strong on queries about concrete subject matter. 8 of the 40 held-out queries get a perfect nDCG@5 of 1.000 from raw CLIP, for example "flowers arranged in a vase on a table" and "a small boat on calm water". The improved configuration's largest gains are on "stylised human figures with simplified faces" (0.434 → 0.852) and "pink and lilac colours" (0.247 → 0.639).

**Failures.** The weakest queries describe technique, composition or colour rather than subject: "tiny separated brush dots in blue and green" (0.206 with raw CLIP, 0.000 improved), "strong diagonal perspective lines leading into the distance" (0.600 → 0.275), "harsh contrast between bold complementary colours" (0.362 → 0.266). A likely reason is that CLIP learned from web captions, which more often name what is shown than how it is painted. The gain is not consistent: on `final` the improved configuration is better than raw CLIP on 8 queries and worse on 7, and on `test` better on 4 and worse on 7. Prompt ensembling alone is better on 7 `final` queries and worse on 4, and its 95% interval [-0.018, 0.079] includes zero.

**Limitations.** Twenty paintings and twenty queries per split is a small evaluation, and the confidence intervals above show it. CLIP has almost certainly seen these canonical paintings during pretraining, so absolute scores are optimistic; the baseline and the improvement share the same encoder, so the *comparison* remains internally valid even though the absolute level is not a generalisation estimate.

**How the tag weight was chosen.** The tag weight 0.1 is the best of 6 values on the same 20 development queries it is scored on, and weight 0 is plain prompt ensembling, so the tag blend could not score below ensembling in this comparison. Its development advantage over ensembling is small (0.7893 against 0.7818) and comes from a best-of-6 pick, so it is not evidence that the tag blend helps. The configuration stays frozen; this is a limitation of the selection, not a result.


## Part 4 — Application integration

The UI is the file supplied with the assignment, unmodified. All inference lives in `ArtEngine`, which loads saved checkpoints and runs them; it never trains.

| screen | engine method | what happens |
| --- | --- | --- |
| Subject | `analyze_subject` | runs the final analyzer, returns the species/breed hierarchy and the five most likely breeds with their probabilities, or a rejection with a reason when the open-set score is below the calibrated threshold |
| Generate (manual) | `stylize` | one style transfer with the weights set in the sidebar; no search, which is what makes it useful for exploring weights by eye |
| Generate (baseline) | `generate(mode='baseline')` | one paint with the frozen baseline |
| Generate (enhanced) | `generate(mode='enhanced')` | the classifier-guided candidate search; if the search fails (for example, the painting is not one the classifier knows, or the classifier cannot be loaded) it paints the frozen baseline instead and sets `fallback_reason`; only if that also fails does the app show the error |
| Feature panel B | `match_style` | ranks the gallery for a text description; the user picks one and the normal Generate path paints it |
| Models tab | `model_card` | names the checkpoints actually loaded and their measured scores |

**Integration notes.** Models load lazily, so the first screen draws immediately and a tab only pays for the models it needs — loading VGG-19, CLIP and two ResNets at import time made startup unpleasant. The engine declares `style_policy['enhancement']['uses_search'] = True`, which is what makes the sidebar show a trials control and pass `trials=` through. Because the UI hands `generate` the painting's *title* rather than its filename, the engine maps titles back to gallery filenames, and falls back to the baseline when a painting is not one the style classifier knows.

**Tests.** `tests/run_tests.py` covers the mathematics (Gram matrices, ranking metrics, the image metrics, the open-set statistics), the style-transfer implementation (hooks fire, the backbone stays frozen, gradient reaches the pixels, losses fall, a zero style weight leaves the photo alone, repeat runs match), the data discipline (splits disjoint, duplicate groups intact, a SHA-1 check that the development and evaluation photos share no file, and a file-path check against a 40-photo sample of the style classifier's photo sources; that last check cannot detect a copied or resized photo, so it is not proof that the 20 photos are absent from every training source), the engine's API contract, and the Streamlit app driven headlessly end to end. `tests/smoke_mps.py` separately checks every MPS-dependent operation.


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

