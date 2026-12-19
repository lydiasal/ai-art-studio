# AI Art Studio — Introduction to Deep Learning, final project

Tel Aviv University · Introduction to Deep Learning, 2026–27 · Final project

Team 005: Ledia Salama, Adi Ben Moshe, May Raviv


## What we reused and what we built

| part | reused | built and evaluated in this project |
| --- | --- | --- |
| 1 | Oxford-IIIT Pet and its official test split (Parkhi et al., 2012); ResNet-18 (He et al., 2016) with ImageNet weights (Deng et al., 2009) from torchvision; Optuna (Akiba et al., 2019); Weights & Biases (Biewald, 2020); the MSP, max-logit and energy scores (Hendrycks & Gimpel, 2017; Hendrycks et al., 2022; Liu et al., 2020); Places365 (Zhou et al., 2018) and Flowers102 (Nilsback & Zisserman, 2008) images as non-pet sets | the splits with duplicate grouping, the frozen baseline, fine-tuning and its Optuna search, the species head, the choice of open-set score and its threshold |
| 2 | Gatys et al.'s method (Gatys, Ecker & Bethge, 2016); VGG-19 (Simonyan & Zisserman, 2015) with ImageNet weights from torchvision; the 20 course paintings (Art Institute of Chicago open access, CC0); Places365 validation photos for the development set; ResNet-18 ImageNet weights and the Part 1 model class for the style classifier | the hook-based style transfer, the baseline tuning, the 21-way style classifier, the candidate search and its objective, the evaluation |
| 3 | CLIP `ViT-B-32-quickgelu` with OpenAI weights (Radford et al., 2021), through `open_clip` (Ilharco et al., 2021), not fine-tuned; the same 20 paintings; the gallery's titles, artists and tags (course manifest, unchanged) | the 60 queries and relevance grades, the prompt ensemble, the tag blend, the trained rankers, the evaluation |
| App | the course's `app.py` (unmodified) and the `ArtEngine` method contracts | `student/engine.py` |

AI tools were used during the project, as the course allows; all numbers in this report come from the code and saved results in this repository.


## Part 1 — Smart Subject Analyzer


### 1.1 Dataset, splits and transforms

**Source.** Oxford-IIIT Pet (Parkhi et al., 2012), https://www.robots.ox.ac.uk/~vgg/data/pets/

The dataset was chosen because it is fine-grained enough to leave real room for fine-tuning — 37 visually similar cat and dog breeds with about 80 training images each — and because torchvision exposes both a breed label and a species label for every image, so the two levels of the hierarchy come from one source.

| split | images | classes | cats | dogs | min / max per class |
| --- | --- | --- | --- | --- | --- |
| train | 2942 | 37 | 949 | 1993 | 74 / 80 |
| val | 738 | 37 | 239 | 499 | 19 / 21 |
| test | 3669 | 37 | 1183 | 2486 | 88 / 100 |

**Keeping related images together.** The assignment requires duplicates and related versions of the same image to stay in one split. We fingerprinted every training/validation image with an 8×8 difference hash and grouped near-identical ones, which found **11 groups covering 23 images**. Splitting is then done over groups, never over individual images, so no near-duplicate pair straddles the train/validation boundary. The official `test` split is left exactly as published. It is never used for training or tuning. It is scored only after a model and its settings are fixed: once per saved model, and by the open-set calibration script for §1.5.

We did not compare the test split with trainval before training. A later check (`src/check_duplicates.py`) found **23 test images with a near-identical copy in trainval**. Removing them changes each model's test accuracy by less than 0.1 points (fine-tuned: 90.49% to 90.46%) and does not change their order. We did not re-split, because that would mean retraining.

**Transforms.** Training, both strengths: random resized crop to 224 px (scale 0.65–1.0) and horizontal flip, then ImageNet normalisation. The 'standard' strength adds colour jitter (0.25, 0.25, 0.25, 0.04), ±12° rotation and random erasing (p = 0.25). The frozen baseline used 'standard'. Optuna searched the strength and chose 'light' (crop and flip only), and both fine-tuned models use it. Evaluation: resize the short side to 255 px (224 × 1.14), centre crop 224 px, ImageNet normalisation.


![Class distribution of Oxford-IIIT Pet across the three splits.](figures/part1_class_distribution.png)

*Class distribution of Oxford-IIIT Pet across the three splits.*


### 1.2 Baseline and fine-tuned model

Both models share a ResNet-18 backbone (He et al., 2016) pretrained on ImageNet (Deng et al., 2009).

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

**Weights & Biases.** The training code logs the settings and the per-epoch metrics of each run to Weights & Biases. The curves below are re-plotted from the saved history of each model.


![Training and validation curves for every Part-1 model: dashed lines are training, solid are validation. Re-plotted from the per-epoch history in the saved result files.](figures/part1_training_curves.png)

*Training and validation curves for every Part-1 model: dashed lines are training, solid are validation. Re-plotted from the per-epoch history in the saved result files.*

**Which model is which.** Validation preferred the flat model by 2 of 738 photos, so it is the one we compare with the baseline. The app uses the hierarchical model (§1.5), because it also shows the species. It is 0.57 points less accurate on the test set.


### 1.3 Is the improvement real, and where does it come from?

The headline gap is 88.7% → 90.5% top-1, which sounds small. Stated as error rather than accuracy it is less modest: the frozen baseline gets 11.3% of the test set wrong and the fine-tuned model 9.5%, which removes 15% of the remaining errors.

Both models saw the same test photos, so we look only at the 238 photos where exactly one of them is right. If the models were equally good, each would be right on about half of these. The fine-tuned model is right on **151** and the baseline on **87** (McNemar's test, p = 0.00004).


**Where the gain comes from.** ImageNet already contains many cat and dog breeds: **25** of our 37 have their own ImageNet class and 12 do not. Splitting the test set along that line:

| test subset | breeds | images | baseline | fine-tuned | Δ | errors removed | McNemar p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| has imagenet class | 25 | 2483 | 90.8% | 91.4% | +0.6 pt | 7% | 0.203 |
| no imagenet class | 12 | 1186 | 84.4% | 88.5% | +4.1 pt | 26% | 6.78e-06 |

Fine-tuning helps mostly on the 12 breeds ImageNet does not have. On the other 25, the gain is too small to separate from chance (p = 0.203). Since 68% of the test photos show breeds ImageNet already has, the average gain is modest. We matched the breeds to ImageNet classes ourselves, and two matches were judgement calls. Not every breed improved: the largest gain is Birman (+18 points) and the largest loss is Beagle (−8 points).

**Limitation.** The comparison is not perfectly matched. The fine-tuned model also had tuned settings, with lighter augmentation and no label smoothing, so part of the gain may come from those and not from unfreezing layer4. We did not train a baseline with the same settings.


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

**Results.** The hierarchical model reaches 89.9% breed accuracy on the test set, against 88.7% for the baseline and 90.5% for the flat model. The species head is right on 99.5% of photos, but the species implied by the predicted breed is already right on 99.3%. So the head adds a line to the app's answer, not accuracy, and it was not the best rejection score either.

| species accuracy on the test set | value |
| --- | --- |
| from the species head | 99.5% |
| implied by the predicted breed | 99.3% |

**Protocol.** In-distribution: Oxford-IIIT Pet validation (738 images) for choosing, Oxford-IIIT Pet test (3669 images) for reporting. Out-of-distribution: Places365 val subset A (1000 images) for choosing, Places365 val subset B (1000 images) and Flowers102 test (500 images) for reporting. The threshold is set so that 95% of *validation* pet photos are accepted. The 20 personal photos are reported qualitatively only and never influenced the score choice or the threshold. The non-pet images come from Places365 (Zhou et al., 2018) and Flowers102 (Nilsback & Zisserman, 2008).

*Why max-logit.* Softmax only compares the breeds with each other, so a photo unlike any pet can still get a high probability for one breed (Hendrycks & Gimpel, 2017). Max-logit looks at the size of the top raw score, which tends to be lower when nothing matches (Hendrycks et al., 2022). Energy is a smooth version of the same idea that uses all the scores (Liu et al., 2020). The two species scores also ask whether the photo looks like a cat or a dog at all. We compare the five by AUROC: the chance that a random pet scores higher than a random non-pet.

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

The baseline is a classifier that accepts everything: it keeps every pet and lets in every non-pet. Flowers102 was not used to choose anything, so it is the fairest test. Scenery and flowers are easy to tell from pets, though. We did not measure other animals, which are the likeliest to be accepted by mistake.

Finally, a qualitative check that never influenced any choice: the 20 personal photos used for Part 2. **All 20 are rejected as not-a-pet.** For 17 of them (landscapes, streets, people, food and a parrot) that is correct. The other three do show a cat or a dog, so they are real errors:

| photo | what it shows | score | threshold | outcome | species head |
| --- | --- | --- | --- | --- | --- |
| content_06.jpg | a dog, close up | 2.805 | 2.982 | rejected | dog (correct) |
| content_10.jpg | a black and white cat, close up, lying on its side | 1.005 | 2.982 | rejected | cat (correct) |
| content_20.jpg | a dog on a bench, small in the scene | 0.371 | 2.982 | rejected | dog (correct) |

The close-up dog only just misses. An earlier crop of the same photo scored 3.798 and was accepted, so it is a borderline case. The other two miss clearly. The dog on the bench is small and partly hidden, unlike the centred portraits in Oxford-IIIT Pet. The cat fills the frame, so size does not explain it, and we do not know the cause. The species head is right on all three, but no breed gets a high enough score. Three photos are too few to estimate a rate, but they show that keeping 92.4% of the Oxford test photos does not guarantee the same on our own. We did not change the threshold after seeing this.


## Part 2 — Generative Engine


### 2.1 Implementation

What Part 2 reused and what it built is listed in "What we reused and what we built" at the start of the report.

Gatys, Ecker and Bethge's method (Gatys, Ecker & Bethge, 2016), written from scratch, on VGG-19 (Simonyan & Zisserman, 2015).

* **Activations via hooks.** A frozen VGG-19 is wrapped in a module that registers a `forward_hook` on each named convolution and collects its output during a single forward pass, rather than slicing the network into pieces. One pass yields every activation the losses need, and the hooks are removable, so the same instance serves different layer configurations.
* **Content loss.** Mean squared error between the activations of the generated image and the content photo at `conv4_2`.
* **Style loss.** For each style layer, the Gram matrix `G = F Fᵀ / (C·H·W)` of the activations is compared by mean squared error with the painting's. Our version averages over the entries of the Gram matrix, unlike the formula in the lecture, so layers with more channels count less.
* **What is optimised.** Only the pixels of the generated image. Every VGG-19 parameter has `requires_grad=False` and the network stays in `eval` mode; a unit test asserts both, and another asserts that gradient reaches the input pixels.
* **Pooling.** Max-pooling is replaced by average pooling, which Gatys et al. report gives slightly more pleasing results.


### 2.2 Tuning the baseline by visual inspection

The development set is **6 fixed pairs** of Places365 scenes and paintings, covering 6 of the 20 paintings. No final photo was used for tuning. We did know our first set of final photos when choosing the kinds of scenes, the paintings and the limit on photo shape (at most 1.6 times as long as wide), and 7 of those photos are still in today's set (§2.5). This affects both methods equally.

The style weight was swept over 10⁴, 10⁵, 10⁶, 10⁷, 10⁸ on 6 fixed pairs, and 10⁶ was chosen by visual inspection of the development sweep.

What the strips show (one is below; all 6 are in `reports/figures/style_grid/`): at 10⁴ and 10⁵ the photo's colours shift towards the painting's, with only a little brush texture. At 10⁶ the painting's colours and brushstrokes are clearly visible, and the scene is still easy to recognise. At 10⁷ and 10⁸ the texture takes over, and fine details, such as the church's rose window below, start to break up.


![One development pair (the church photo and Paul Cezanne's "The Bay of Marseille, Seen from L'Estaque") across the 5 style weights (10⁴ to 10⁸, left to right after the photo and the painting). The chosen weight is 10⁶.](figures/style_grid/strip_dev_church__cezanne-bay-of-marseille_adam.jpg)

*One development pair (the church photo and Paul Cezanne's "The Bay of Marseille, Seen from L'Estaque") across the 5 style weights (10⁴ to 10⁸, left to right after the photo and the painting). The chosen weight is 10⁶.*

| setting | value |
| --- | --- |
| resolution | 384 px (short side resized, centre cropped) |
| optimisation steps | 300 |
| optimiser | Adam, learning rate 0.02 |
| initialisation | content |
| content layer | conv4_2 |
| style layers | conv1_1, conv2_1, conv3_1, conv4_1, conv5_1 |
| content weight | 1 |
| style weight | 1e+06 |
| pooling | average |
| seed | 1337 |

This is the single shared baseline: it is identical for every content photo and every painting.


### 2.3 The classifier and how it improves the pipeline

**Task.** 21-way: which of the 20 gallery paintings is this patch from, or is it a photograph.

**Training data.** Random crops of the 20 paintings (160 per painting), plus a 21st 'photograph' class made of crops of ordinary photographs, including Oxford-IIIT Pet training images. None of them is a development photo or one of the 20 evaluation photos.

**Model and training.** The classifier reuses the Part 1 model class: an ImageNet-pretrained ResNet-18 with a new 21-way head, fine-tuned with only its last block (`layer4`) unfrozen. AdamW (learning rate 0.001 for the head, 0.0001 for the backbone), cross-entropy with label smoothing 0.05, batch 48, 6 epochs, 224 px crops with horizontal flips and mild colour jitter; training took about 4 minutes. To score a stylised output, it averages the softmax over 5 fixed crops (the centre and the four corners, each 55% of the image's side).

**Splits.** Each painting is cut into a 4×4 grid, and 3 of its 16 tiles are kept for validation. Crops are larger than tiles, so training crops overlap the validation area, and the same split also chose the best epoch. The validation accuracy below is therefore optimistic.

**Validation performance.** 99.66% accuracy (best of 6 epochs, at epoch 6), with 100.00% recall on the photograph class. This task is easy, and saying so matters: the number is not evidence that the enhancement works, only that the classifier distinguishes these particular paintings from photographs, which is exactly the signal the search needs.

**Role in the pipeline.** For a given content photograph and target painting, the enhancement paints a fixed set of nine candidates and scores each with

> `J = log p(target painting | output) + μ · SSIM(output, content photo)`

The first term is the classifier asking "has this actually taken on that painting's character, rather than staying a photograph?". The second is what stops the search from destroying the photograph to satisfy the first: SSIM compares the brightness, contrast and structure of two images; 1 means identical. The candidate with the highest `J` is returned.

| candidate axis | values |
| --- | --- |
| style-weight multiplier | ×0.25, ×1, ×4 |
| per-layer style profile | uniform, fine, coarse |
| candidates per image | 9 |
| μ (weight on SSIM in the objective) | 16.0 |
| screening | none; every candidate is painted at the full settings |

| profile | conv1_1 | conv2_1 | conv3_1 | conv4_1 | conv5_1 |
| --- | --- | --- | --- | --- | --- |
| uniform | 1 | 1 | 1 | 1 | 1 |
| fine | 2 | 1.5 | 1 | 0.5 | 0.25 |
| coarse | 0.25 | 0.5 | 1 | 1.5 | 2 |

The fine and coarse profiles add up to 5.25 and not 5, so they also make the style 5% stronger. We did not test the effect of this.


### 2.4 The first design, and what replaced it

We first painted each candidate for only 100 of the 300 steps and finished the best one. This picked the full run's winner only about half the time, so every candidate is now painted in full. Our first score also measured content loss relative to each photo's own baseline. At most of the settings we tried, that made the search choose the same style strength for every photo, so we replaced it with SSIM against the photo itself. Because SSIM is now part of the score, it is not evidence of quality. The main content measure in §2.5 is CLIP similarity, which uses a different network.

The weight μ = 16 was set during development, and we did not record how it was chosen. With it, the search chose 3 different style strengths across the 6 development pairs. We have no evidence that 16 is the best value, so it is a limitation and not a tuned optimum.


### 2.5 Final evaluation on 20 personal photographs

The 20 photos are our own, used with the consent of everyone shown.

**This is our second photo set.** We first ran this evaluation on 9 December with 20 other photos. Then we noticed that 9 of them were phone screenshots with black bars, which were painted and scored too, and that two showed the same scene. So we replaced the set: 7 photos were kept, without the bars and with the same paintings, and 13 are new. We had already seen the first results, so the 7 kept photos are not fully unseen. All photos and pairs were fixed before painting, the method was not changed because of the first results, and all 20 were painted again, once. The first set gave: CLIP similarity to the photo, better on 10/20, p = 1.0000; colour distance to the painting, better on 2/20, p = 0.0004.

**What was frozen.** The baseline, the style classifier, μ, the candidate set, the photos and the pairs were fixed before this run. `reports/FREEZE.json` holds a SHA-256 digest of 14 files with the time and the git commit. After the run we corrected comments in `src/enhance.py`; the code is identical. `python -m src.freeze_evidence --verify` therefore lists that one file as changed. The only thing that varies per image is which candidate the search picks, and that is automatic.

One thing differs from development: after the first evaluation we corrected the border handling in our SSIM function, which moved mean SSIM by about 0.005. All results below use the corrected version, but μ was set with the old one and we did not set it again.

**Content.** 20 personal photographs that were not used to train or tune any model or setting (see §2.2 for the choices they did influence). **Paintings.** 18 different paintings across the set (the assignment asks for at least 5). **Both methods** ran at the same resolution (384 px) and the same final step count (300).

**Metrics.** The search maximises the classifier probability and SSIM, so neither is evidence of quality. We judge the result with two primary measures that the search never sees:

* **content: CLIP similarity** between the output and the photo, from a network unrelated to VGG-19 and to the style classifier;
* **style: colour distance** (earth-mover distance) between the output and the painting.

The other measures are secondary: with seven metrics and six significance tests on 20 photos, one could look good by chance. The Gram distance uses VGG layers the objective does not use, but it is still the same network.

| metric | role | baseline | enhanced | mean Δ | better on | sign-test p | direction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **clip_content_sim** | primary | 0.7686 | 0.7638 | -0.0048 | 10/20 | 1.0000 | higher is better (content preserved) |
| **colour_emd_style** | primary | 0.0521 | 0.0675 | +0.0154 | 2/20 | 0.0004 | lower is better (palette matches the painting) |
| ssim_content | search objective | 0.4941 | 0.5495 | +0.0554 | 17/20 | 0.0026 | higher is better (structure preserved) |
| edge_iou_content | secondary | 0.1370 | 0.1547 | +0.0176 | 13/20 | 0.2632 | higher is better (edges preserved) |
| clip_style_sim | secondary | 0.6281 | 0.6198 | -0.0084 | 8/20 | 0.5034 | higher is better (looks like the painting) |
| gram_heldout_dist | secondary | 1.97e-07 | 1.99e-07 | +1.7e-09 | 10/20 | 1.0000 | lower is better (texture statistics match the painting) |
| tv_ratio | reported only | 2.3260 | 2.3558 | +0.0298 | — | — | closer to the baseline's value is better; much larger means noisier |
| content_loss | reported only | 0.0525 | 0.0622 | +0.0098 | — | — | (not a quality metric) |
| style_loss | reported only | 1.03e-07 | 6.24e-08 | -4.1e-08 | — | — | (not a quality metric) |
| search_objective_target_prob | search objective | 0.2105 | 0.2092 | -0.0012 | — | — | (not a quality metric) |

"Better on" counts the photos where the enhancement moved the metric in its better direction, and p comes from a sign test on that count. The last four rows are not quality measures, so they have no count.

**Extra computation.** The baseline takes 49 s per photo and the enhancement 442 s, **9.0 times** as much, because it paints all 9 candidates at the full 300 steps. The whole set took 164 minutes on an Apple M5.

| candidate chosen | images |
| --- | --- |
| coarsex0.25 | 9 |
| coarsex4 | 5 |
| coarsex1 | 2 |
| finex4 | 2 |
| uniformx4 | 1 |
| finex0.25 | 1 |

The search does not settle on one setting: it used six of the nine candidates and all three style strengths. But it picked the `coarse` layer profile on 16 of the 20 photos, which is our main explanation for the result (§2.6).


### 2.6 Discussion — what the enhancement actually achieved

**The enhancement did not improve the result.** On our two primary measures it shows no gain on content and is significantly worse on style, at nine times the computation.

* **Content, no clear change.** CLIP similarity to the photo: 0.7686 → 0.7638, better on 10/20, p = 1.0000.
* **Style, significantly worse.** Colour distance to the painting: 0.0521 → 0.0675, better on 2/20, p = 0.0004. On the 13 new photos alone it is worse on 12.
* **Secondary measures, no significant change.** Edge agreement with the photo: 0.1370 → 0.1547, better on 13/20, p = 0.2632. CLIP similarity to the painting: 0.6281 → 0.6198, better on 8/20, p = 0.5034.

We ran six sign tests, so we compare each p with 0.05 / 6 = 0.0083. The colour result stays significant. The only other one that does is SSIM, which is part of the search's own score.

**Our explanation: the search gave up colour for structure.** It maximised `log p(target) + 16·SSIM`. This is the change by the layer profile it chose:

| layer profile chosen | photos | mean change in colour distance | colour worse on | mean change in SSIM |
| --- | --- | --- | --- | --- |
| coarse | 16 | +0.0194 | 16/16 | +0.0667 |
| fine | 3 | -0.0011 | 1/3 | +0.0215 |
| uniform | 1 | +0.0007 | 1/1 | -0.0236 |

The `coarse` profile lowers the weight of the first style layer to 0.25, from 1 in the baseline. That layer carries much of the colour, so less of the painting's palette comes through, while more of the photo's structure stays, which SSIM rewards. Our SSIM uses brightness only, so it cannot see the lost colour. Colour got worse on every photo where `coarse` was chosen. It got better on only two photos, both with `fine`, the profile that raises the first layer to 2.

This fits the results but does not prove the cause. We did not repaint the same photos with the profile forced, and we did not test how much the style classifier itself relies on colour.

**What we would do differently.** The warning was already in the development data: the same score picks `coarse` on 5 of the 6 development pairs, and the colour distance gets worse on all 5. We should have checked this before freezing. The fix is to add a colour term to the score, and then judge style with a different measure, or to drop the layer profiles. We did not try either, because the method was already frozen.

**The search's own score is not evidence.** SSIM rose on 17 of 20 photos, but the classifier's probability of the target painting did not: 0.210 → 0.209, higher on 9 of 20. So the score went up mainly through SSIM. We report the enhancement as a negative result.


## Part 3 — Feature B, the Semantic Curator


### 3.1 What it does and how it is evaluated

What Part 3 reused and what it built is listed in "What we reused and what we built" at the start of the report.

**The gallery.** 20 Post-Impressionist and Neo-Impressionist paintings from the course starter kit (Art Institute of Chicago open access, CC0) by van Gogh (7), Cezanne (3), Seurat (2), Gauguin (2), Toulouse-Lautrec (2), Signac, Cross, Redon and Vuillard, 1883–1905; titles, artists and tags from the kit's `manifest.json`, unchanged.

The user describes the look they want — "short, visible brushstrokes and warm colours" — and the application ranks the 20 paintings by how well they match, so a painting can be found by description instead of by browsing. Retrieval uses a pretrained CLIP dual-encoder (Radford et al., 2021), `ViT-B-32-quickgelu` with the OpenAI weights through `open_clip` (Ilharco et al., 2021), which is never fine-tuned.

**Evaluation data.** Sixty queries, each with graded relevance judgments over the twenty paintings: 2 for clearly what the query asks for, 1 for a partial match, 0 otherwise. According to `eval/feature_b_queries.json`, the judgments were written from the paintings themselves: the `dev` and `test` queries before any retrieval model was run, and the 20 `final` queries later, after the first run (see §3.3), with no model output visible. A judgment written after seeing a ranking could be pulled towards it, so the evaluation is only as clean as that record. One caveat belongs here rather than buried later: the queries and the paintings' curator tags may share vocabulary. That matters for one component of the improvement.

| split | queries | role |
| --- | --- | --- |
| dev | 20 | develop and select (see §3.3 for how) |
| test | 20 | first held-out split (see 3.3) |
| final | 20 | main held-out split |

**Metrics.** Precision@1, Precision@5, nDCG@5, mean reciprocal rank and mean average precision, averaged over queries. nDCG@5 rewards putting the most relevant paintings near the top of the first five.


### 3.2 Baseline and the improvement

**Baseline.** The query is embedded as written and scored by cosine similarity against the paintings' image embeddings. Nothing is trained.

**Improvement, three components.**

1. *Prompt ensembling* — the query is placed into six natural-language templates and the normalised text embeddings are averaged, which is meant to make the score less sensitive to the exact wording (we did not test rephrasings directly). No parameters.
2. *Tag blend* — for each painting, its title, artist and curator tags from the gallery manifest are joined into one sentence (`<title> by <artist>: <tag>, <tag>, …`). That sentence is embedded as text and blended into the score with one weight.
3. *Trained rankers.* We also tried two small rankers. One mixes four similarity scores using 4 weights, and the other re-weights CLIP's 512 dimensions. Both were trained with a pairwise hinge loss, which pushes relevant paintings above non-relevant ones. Under cross-validation, neither beat plain CLIP.

| configuration | parameters fitted | dev nDCG@5 (5-fold CV if trained, else dev mean) | s.d. across 5 folds |
| --- | --- | --- | --- |
| baseline | 0 | 0.7745 | 0.154 |
| prompt_ensemble | 0 | 0.7818 | 0.159 |
| ensemble_tag_blend | 1 (picked from 6 values) | 0.7893 | 0.143 |
| fusion_ranker | 4 | 0.7625 | 0.103 |
| diagonal_head_512 | 512 | 0.7731 | 0.139 |


### 3.3 A protocol error, caught and corrected

We first chose the improvement by its score on the development queries, which picked the 512-weight ranker. In the saved run, the same design scores 0.975 on the 20 queries it was trained on, but only 0.773 with 5-fold cross-validation (train on 16 queries, score the other 4, and rotate). It had mostly memorised the queries. We switched to cross-validation for the trained rankers and added 20 new queries. The `test` split had already been scored under the old rule, so `final` is the main result. In the reported run, the configuration was chosen before either split was scored.

The tag weight is the best of 6 values on these same development queries, and weight 0 is plain prompt ensembling. So its small lead (0.789 against 0.782) is not evidence that the tags help.


![Development scores (5-fold CV if trained, else dev mean) against held-out `final` scores. The star is the in-sample fit of the 512-parameter head in the saved run.](figures/part3_feature_b.png)

*Development scores (5-fold CV if trained, else dev mean) against held-out `final` scores. The star is the in-sample fit of the 512-parameter head in the saved run.*


### 3.4 Held-out results

**Frozen configuration:** `ensemble_tag_blend` — prompt ensembling with a tag blend weight of 0.1, selected by the highest development nDCG@5 (see §3.3).


**`final` split** (main held-out result)

| metric | raw CLIP | improved | Δ | 95% bootstrap CI of Δ |
| --- | --- | --- | --- | --- |
| p_at_1 | 0.6000 | 0.8000 | +0.2000 | [+0.0000, +0.4500] |
| p_at_5 | 0.3600 | 0.3600 | +0.0000 | [-0.0700, +0.0600] |
| ndcg_at_5 | 0.7232 | 0.7838 | +0.0606 | [-0.0257, +0.1506] |
| mrr | 0.7767 | 0.8708 | +0.0942 | [-0.0200, +0.2108] |
| ap | 0.6495 | 0.7425 | +0.0930 | [+0.0209, +0.1674] |

P@5 cannot reach 1, because no held-out query has more than 4 relevant paintings; the best possible P@5 is 0.550 on `test` and 0.470 on `final`.

The intervals come from a bootstrap: we redraw the 20 queries with replacement 20,000 times and take the middle 95% of the average gains.

On `test`, the less clean split (§3.3), nDCG@5 went from 0.791 to 0.779 (95% interval −0.063 to +0.047), P@5 from 0.420 to 0.410, and P@1 did not change.

nDCG@5 rose by 0.061 on `final` and fell by 0.012 on `test`. Both intervals include zero, so with 20 queries per split we cannot show a reliable improvement. Only AP on `final` excludes zero, and with 10 intervals one such result can happen by chance. None of the other candidates had an nDCG@5 interval above zero on `final` either.


### 3.5 Successes, failures and limitations

**Successes.** Raw CLIP is already strong on queries about concrete subject matter. 8 of the 40 held-out queries get a perfect nDCG@5 of 1.000 from raw CLIP, for example "flowers arranged in a vase on a table" and "a small boat on calm water". The improved configuration's largest gains are on "stylised human figures with simplified faces" (0.434 → 0.852) and "pink and lilac colours" (0.247 → 0.639).

**Failures.** The weakest queries describe technique, composition or colour rather than subject: "tiny separated brush dots in blue and green" (0.206 with raw CLIP, 0.000 improved), "strong diagonal perspective lines leading into the distance" (0.600 → 0.275), "harsh contrast between bold complementary colours" (0.362 → 0.266). A likely reason is that CLIP learned from web captions, which more often name what is shown than how it is painted. The gain is not consistent: on `final` the improved configuration is better than raw CLIP on 8 queries and worse on 7, and on `test` better on 4 and worse on 7. Prompt ensembling alone is better on 7 `final` queries and worse on 4, and its 95% interval [-0.018, 0.079] includes zero.

**Limitations.** Twenty paintings and twenty queries per split is a small evaluation, and the confidence intervals above show it. CLIP has almost certainly seen these canonical paintings during pretraining, so absolute scores are optimistic; the baseline and the improvement share the same encoder, so the *comparison* remains internally valid even though the absolute level is not a generalisation estimate.


## Part 4 — Application integration

The UI is the file supplied with the assignment, unmodified. All inference lives in `ArtEngine`, which loads saved checkpoints and runs them; it never trains.

| screen | engine method | what happens |
| --- | --- | --- |
| Subject | `analyze_subject` | runs the final analyzer, returns the species/breed hierarchy and the five most likely breeds with their probabilities, or a rejection with a reason when the open-set score is below the calibrated threshold |
| Generate (manual) | `stylize` | one style transfer with the weights set in the sidebar; no search, which is what makes it useful for exploring weights visually |
| Generate (baseline) | `generate(mode='baseline')` | one paint with the frozen baseline |
| Generate (enhanced) | `generate(mode='enhanced')` | the classifier-guided candidate search; if the search fails (for example, the painting is not one the classifier knows, or the classifier cannot be loaded) it paints the frozen baseline instead and sets `fallback_reason`; only if that also fails does the app show the error |
| Feature panel B | `match_style` | ranks the gallery for a text description; the user picks one and the normal Generate path paints it |
| Models tab | `model_card` | names the checkpoints actually loaded and their measured scores |

**Integration notes.** Models load only when a tab needs them, so the app opens quickly. The app sends the painting's title, and the engine maps it back to the file.


## Visual appendix

For each of the 20 final content photographs: the content image, the style reference, the baseline output and the classifier-enhanced output, side by side and at the same resolution.

Positive Δ CLIP content is better; positive Δ colour distance is worse. Each Δ is the enhancement minus the baseline.

The short note at the end of each caption is chosen by a fixed rule from these two numbers, not by looking at the images. In order: *better on both primary measures* if Δ CLIP content is above 0 and Δ colour distance below 0; *the trade-off* if Δ CLIP content is above 0.02 and Δ colour distance above 0; *worse on content* if Δ CLIP content is below −0.02; *content within ±0.02, worse on colour* if Δ CLIP content is within ±0.02 and Δ colour distance above 0; otherwise *content within ±0.02, colour not worse*.


![1. content_01 × vangogh-moulin-de-blute-fin — content, style reference, baseline, enhanced (coarsex1). Δ CLIP content +0.027, Δ edge agreement +0.011, Δ colour distance +0.023 — the trade-off: better on content, worse on colour.](figures/eval20/pair_01.jpg)

*1. content_01 × vangogh-moulin-de-blute-fin — content, style reference, baseline, enhanced (coarsex1). Δ CLIP content +0.027, Δ edge agreement +0.011, Δ colour distance +0.023 — the trade-off: better on content, worse on colour.*


![2. content_02 × cross-beach-at-cabasson — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content +0.052, Δ edge agreement +0.034, Δ colour distance +0.023 — the trade-off: better on content, worse on colour.](figures/eval20/pair_02.jpg)

*2. content_02 × cross-beach-at-cabasson — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content +0.052, Δ edge agreement +0.034, Δ colour distance +0.023 — the trade-off: better on content, worse on colour.*


![3. content_03 × redon-still-life-with-flowers — content, style reference, baseline, enhanced (finex4). Δ CLIP content -0.043, Δ edge agreement -0.006, Δ colour distance -0.003 — worse on content by more than 0.02.](figures/eval20/pair_03.jpg)

*3. content_03 × redon-still-life-with-flowers — content, style reference, baseline, enhanced (finex4). Δ CLIP content -0.043, Δ edge agreement -0.006, Δ colour distance -0.003 — worse on content by more than 0.02.*


![4. content_04 × seurat-grande-jatte — content, style reference, baseline, enhanced (coarsex4). Δ CLIP content -0.083, Δ edge agreement -0.003, Δ colour distance +0.024 — worse on content by more than 0.02.](figures/eval20/pair_04.jpg)

*4. content_04 × seurat-grande-jatte — content, style reference, baseline, enhanced (coarsex4). Δ CLIP content -0.083, Δ edge agreement -0.003, Δ colour distance +0.024 — worse on content by more than 0.02.*


![5. content_05 × vangogh-la-berceuse — content, style reference, baseline, enhanced (uniformx4). Δ CLIP content -0.043, Δ edge agreement -0.020, Δ colour distance +0.001 — worse on content by more than 0.02.](figures/eval20/pair_05.jpg)

*5. content_05 × vangogh-la-berceuse — content, style reference, baseline, enhanced (uniformx4). Δ CLIP content -0.043, Δ edge agreement -0.020, Δ colour distance +0.001 — worse on content by more than 0.02.*


![6. content_06 × vangogh-self-portrait-1887 — content, style reference, baseline, enhanced (coarsex4). Δ CLIP content -0.002, Δ edge agreement -0.002, Δ colour distance +0.023 — content within ±0.02, worse on colour.](figures/eval20/pair_06.jpg)

*6. content_06 × vangogh-self-portrait-1887 — content, style reference, baseline, enhanced (coarsex4). Δ CLIP content -0.002, Δ edge agreement -0.002, Δ colour distance +0.023 — content within ±0.02, worse on colour.*


![7. content_07 × vangogh-fishing-in-spring — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content +0.024, Δ edge agreement +0.039, Δ colour distance +0.024 — the trade-off: better on content, worse on colour.](figures/eval20/pair_07.jpg)

*7. content_07 × vangogh-fishing-in-spring — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content +0.024, Δ edge agreement +0.039, Δ colour distance +0.024 — the trade-off: better on content, worse on colour.*


![8. content_08 × lautrec-at-the-moulin-rouge — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content -0.077, Δ edge agreement +0.053, Δ colour distance +0.019 — worse on content by more than 0.02.](figures/eval20/pair_08.jpg)

*8. content_08 × lautrec-at-the-moulin-rouge — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content -0.077, Δ edge agreement +0.053, Δ colour distance +0.019 — worse on content by more than 0.02.*


![9. content_09 × signac-les-andelys — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content +0.034, Δ edge agreement +0.044, Δ colour distance +0.027 — the trade-off: better on content, worse on colour.](figures/eval20/pair_09.jpg)

*9. content_09 × signac-les-andelys — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content +0.034, Δ edge agreement +0.044, Δ colour distance +0.027 — the trade-off: better on content, worse on colour.*


![10. content_10 × vangogh-self-portrait-1887 — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content +0.050, Δ edge agreement +0.033, Δ colour distance +0.027 — the trade-off: better on content, worse on colour.](figures/eval20/pair_10.jpg)

*10. content_10 × vangogh-self-portrait-1887 — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content +0.050, Δ edge agreement +0.033, Δ colour distance +0.027 — the trade-off: better on content, worse on colour.*


![11. content_11 × cezanne-basket-of-apples — content, style reference, baseline, enhanced (coarsex4). Δ CLIP content -0.023, Δ edge agreement +0.004, Δ colour distance +0.006 — worse on content by more than 0.02.](figures/eval20/pair_11.jpg)

*11. content_11 × cezanne-basket-of-apples — content, style reference, baseline, enhanced (coarsex4). Δ CLIP content -0.023, Δ edge agreement +0.004, Δ colour distance +0.006 — worse on content by more than 0.02.*


![12. content_12 × cezanne-vase-of-tulips — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content +0.011, Δ edge agreement -0.000, Δ colour distance +0.015 — content within ±0.02, worse on colour.](figures/eval20/pair_12.jpg)

*12. content_12 × cezanne-vase-of-tulips — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content +0.011, Δ edge agreement -0.000, Δ colour distance +0.015 — content within ±0.02, worse on colour.*


![13. content_13 × vuillard-window-overlooking-the-woods — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content +0.034, Δ edge agreement +0.035, Δ colour distance +0.008 — the trade-off: better on content, worse on colour.](figures/eval20/pair_13.jpg)

*13. content_13 × vuillard-window-overlooking-the-woods — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content +0.034, Δ edge agreement +0.035, Δ colour distance +0.008 — the trade-off: better on content, worse on colour.*


![14. content_14 × lautrec-moulin-de-la-galette — content, style reference, baseline, enhanced (coarsex4). Δ CLIP content -0.009, Δ edge agreement -0.001, Δ colour distance +0.014 — content within ±0.02, worse on colour.](figures/eval20/pair_14.jpg)

*14. content_14 × lautrec-moulin-de-la-galette — content, style reference, baseline, enhanced (coarsex4). Δ CLIP content -0.009, Δ edge agreement -0.001, Δ colour distance +0.014 — content within ±0.02, worse on colour.*


![15. content_15 × vangogh-bedroom — content, style reference, baseline, enhanced (coarsex1). Δ CLIP content +0.003, Δ edge agreement +0.030, Δ colour distance +0.015 — content within ±0.02, worse on colour.](figures/eval20/pair_15.jpg)

*15. content_15 × vangogh-bedroom — content, style reference, baseline, enhanced (coarsex1). Δ CLIP content +0.003, Δ edge agreement +0.030, Δ colour distance +0.015 — content within ±0.02, worse on colour.*


![16. content_16 × vangogh-drinkers — content, style reference, baseline, enhanced (finex4). Δ CLIP content -0.020, Δ edge agreement +0.003, Δ colour distance -0.002 — content within ±0.02, colour not worse.](figures/eval20/pair_16.jpg)

*16. content_16 × vangogh-drinkers — content, style reference, baseline, enhanced (finex4). Δ CLIP content -0.020, Δ edge agreement +0.003, Δ colour distance -0.002 — content within ±0.02, colour not worse.*


![17. content_17 × seurat-bathers-study — content, style reference, baseline, enhanced (finex0.25). Δ CLIP content +0.001, Δ edge agreement +0.011, Δ colour distance +0.002 — content within ±0.02, worse on colour.](figures/eval20/pair_17.jpg)

*17. content_17 × seurat-bathers-study — content, style reference, baseline, enhanced (finex0.25). Δ CLIP content +0.001, Δ edge agreement +0.011, Δ colour distance +0.002 — content within ±0.02, worse on colour.*


![18. content_18 × vangogh-moulin-de-blute-fin — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content +0.029, Δ edge agreement +0.035, Δ colour distance +0.045 — the trade-off: better on content, worse on colour.](figures/eval20/pair_18.jpg)

*18. content_18 × vangogh-moulin-de-blute-fin — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content +0.029, Δ edge agreement +0.035, Δ colour distance +0.045 — the trade-off: better on content, worse on colour.*


![19. content_19 × cezanne-bay-of-marseille — content, style reference, baseline, enhanced (coarsex4). Δ CLIP content -0.042, Δ edge agreement -0.004, Δ colour distance +0.013 — worse on content by more than 0.02.](figures/eval20/pair_19.jpg)

*19. content_19 × cezanne-bay-of-marseille — content, style reference, baseline, enhanced (coarsex4). Δ CLIP content -0.042, Δ edge agreement -0.004, Δ colour distance +0.013 — worse on content by more than 0.02.*


![20. content_20 × vangogh-poets-garden — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content -0.019, Δ edge agreement +0.057, Δ colour distance +0.006 — content within ±0.02, worse on colour.](figures/eval20/pair_20.jpg)

*20. content_20 × vangogh-poets-garden — content, style reference, baseline, enhanced (coarsex0.25). Δ CLIP content -0.019, Δ edge agreement +0.057, Δ colour distance +0.006 — content within ±0.02, worse on colour.*


## References

* Akiba, T., Sano, S., Yanase, T., Ohta, T. & Koyama, M. (2019). Optuna: a next-generation hyperparameter optimization framework. *KDD 2019*.
* Art Institute of Chicago. Open-access images, CC0 1.0. https://www.artic.edu — the source of the gallery paintings; each painting's page is listed in `materials/styles/manifest.json`.
* Biewald, L. (2020). Experiment tracking with Weights & Biases. https://wandb.ai
* Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K. & Fei-Fei, L. (2009). ImageNet: a large-scale hierarchical image database. *CVPR 2009*.
* Gatys, L. A., Ecker, A. S. & Bethge, M. (2016). Image style transfer using convolutional neural networks. *CVPR 2016*.
* He, K., Zhang, X., Ren, S. & Sun, J. (2016). Deep residual learning for image recognition. *CVPR 2016*.
* Hendrycks, D. & Gimpel, K. (2017). A baseline for detecting misclassified and out-of-distribution examples in neural networks. *ICLR 2017*.
* Hendrycks, D., Basart, S., Mazeika, M., Zou, A., Kwon, J., Mostajabi, M., Steinhardt, J. & Song, D. (2022). Scaling out-of-distribution detection for real-world settings. *ICML 2022*.
* Ilharco, G., Wortsman, M., Wightman, R., Gordon, C., Carlini, N., Taori, R., Dave, A., Shankar, V., Namkoong, H., Miller, J., Hajishirzi, H., Farhadi, A. & Schmidt, L. (2021). OpenCLIP. Zenodo, doi:10.5281/zenodo.5143773.
* Liu, W., Wang, X., Owens, J. & Li, Y. (2020). Energy-based out-of-distribution detection. *NeurIPS 2020*.
* Nilsback, M.-E. & Zisserman, A. (2008). Automated flower classification over a large number of classes. *ICVGIP 2008*.
* Parkhi, O. M., Vedaldi, A., Zisserman, A. & Jawahar, C. V. (2012). Cats and dogs. *CVPR 2012*.
* Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G. & Sutskever, I. (2021). Learning transferable visual models from natural language supervision. *ICML 2021*.
* Simonyan, K. & Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. *ICLR 2015*.
* Zhou, B., Lapedriza, A., Khosla, A., Oliva, A. & Torralba, A. (2018). Places: a 10 million image database for scene recognition. *IEEE TPAMI* 40(6). Places365 is also the source of the development photos and of the sample photos in `materials/content/`.

