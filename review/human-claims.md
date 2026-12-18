# Human-claims list

Every place where the report, README, EXPLAINER, the code or a results file says **a person** looked, chose, rated or wrote something. The three of us fill in **who really did it**. Only we can answer this.

**The rule (plan, Stage 2):** if an agent did it, we keep the method and change the text to say what really happened. May approves the wording.

| # | The claim | Where it is said | Who really did it? | What the report should say |
|---|---|---|---|---|
| H1 | The baseline style weight (1e6) was **chosen by eye** from the development sweep, and the sweep's images "look" a certain way at each weight | REPORT §2.3 (lines 273, 280), report intro (line 11), README line 88, EXPLAINER lines 55–57, 206–208, 476–482, `style_policy.json` → `notes.baseline_selection` | **Team, 18 Dec:** we chose it. | |
| H2 | **A human picked the best of the 9 candidates** on each development pair. These picks are used to justify the enhancement's objective and its weight μ. **The file itself says an agent made them:** "These picks were made by the agent that implemented the project, not by an independent rater." | REPORT §2.5 (lines 371–373), EXPLAINER line 358, README line 92, `reports/human_candidate_picks.json` | **Team, 18 Dec:** we made the picks. Note: `reports/human_candidate_picks.json` itself says the agent made them, so that line needs correcting. | |
| H3 | Other visual observations: L-BFGS images "looked less stylised"; outputs "acquire red speckle"; "a cathedral facade needs a quarter of the baseline weight … a backlit beach needs four times it" | REPORT lines 231, 371, 473 | | |
| H4 | Each of the 20 photos was **paired with a painting by subject**, and "no parameter … was chosen by looking at them" | REPORT line 269, `src/run_eval20.py` lines 44–47 | | |
| H5 | The **rater** of the first, discarded preference study ("a single rater … not independent of the implementation") | REPORT §2.7 (lines 460, 466) | | |
| H6 | The 60 Feature B **queries and relevance grades were written by hand**, from the paintings, **before any model was run**, with the paintings' tags visible. The third split was "freshly written" after the protocol error. | REPORT lines 519, 553, 606, README line 62, EXPLAINER line 245, `eval/feature_b_queries.json` → `about`, `src/run_feature_b.py` lines 5–6 | | |
| H7 | The reasons for choosing the Oxford-IIIT Pet dataset ("fine-grained enough to leave real room for fine-tuning"; "telling a Birman from a Ragdoll is genuinely hard") | REPORT line 25, EXPLAINER lines 48–49 | | |
| H8 | The breed → ImageNet class mapping was "reviewed by hand" | `src/analysis_part1.py` line 36 | | |
| H9 | The 20 final photos are **our personal photos**, and everyone shown in them agrees to appear in the report | REPORT §2.6 ("personal photographs"), `eval/content20_manifest.json` (WhatsApp images, 8 Dec 2026, 19:49) | **Confirmed by May, 18 Dec:** they are our own photos, and everyone shown has agreed. | §2.6: "The 20 photos are our own, used with the consent of everyone shown." |

## Defense note

"Who chose the style weight, and how?" is close to certain to come up. Whatever the answer is, all three of us give the same one.

If no person chose 1e6, the plan lets us look at the development strips (`reports/figures/style_grid/strip_*.jpg`) and write down our own pick, as an optional check. The report then says this was done after the freeze. **Only do this after all blind-rating ballots are in.** The strips show development photos only, but they show what the frozen setting looks like, which could give away which output is which.
