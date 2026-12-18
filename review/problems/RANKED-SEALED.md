**Do not open until you have done the blind rating (see review/blind-rating.md).**

# Stage 2 result: ranked list of the sealed Part 2 problems

**15 December 2026.** Merged from `part2-SEALED.md` and `part2-SEALED-second-pass.md` only. These problems depend on the results on the 20 final photos, or would tell a rater which output is which. The unsealed list is `RANKED.md`; the same rules apply (the second-pass verdict wins, overlapping fixes are one entry, frozen files are never edited, report text changes only in `src/build_report.py` (BR), and no number made only by a `review/` script goes into the report).

Every entry here is, by its nature, **after the blind rating**.

## 1. Summary

| | Mechanical | Changes results (May approves) | Team only | Limitation | Total |
|---|---|---|---|---|---|
| Must fix | 1 | 0 | 1 | 1 | **3** |
| Should fix | 0 | 0 | 1 | 0 | **1** |
| Nice to have | 1 | 0 | 1 | 0 | **2** |
| **Total** | **2** | **0** | **3** | **1** | **6** |

The 6 entries cover all 9 sealed problems (P2S-01 to P2S-08 and P2S-X1). Blocked: on a team answer 4 (RS-02 partly, RS-03, RS-04, RS-06); on an input 1 (RS-04); in sequence after an unsealed fix 1 (RS-05, after R-13).

**Lines shared with the unsealed list.** RS-01 edits the same intro paragraph as R-04; RS-04 edits the same §2.7 lines as R-02; RS-05 edits the same §2.6 paragraph as R-13; RS-03 goes with R-29 (the side-by-side examples). Merge each pair in sequence, the unsealed one first.

## 2. The ranked list

### Must fix

#### RS-01 · The headline says the enhancement "significantly improves structural fidelity"
- **Done 18 December:** introduction and §2.8 rewritten as in the fix; every count, p-value, the cost factor and the corrected threshold (0.05 divided by the number of sign tests) are computed in BR from `eval20_results.json`; "proposes a cause"; §2.1 "is our explanation for".
- **Covers:** P2S-02; P2S-04 (the `:104` and `:500–503` parts)
- **Fix type:** mechanical
- **Area:** report text BR `:100–104` (intro), `:500–503`, `:995–1000` (§2.9)
- **The fix:**
  - Intro `:101–104`: part2-SEALED.md P2S-02 text ("it keeps slightly more of the photograph's edges (a secondary measure: better on 15 of 20, p = 0.04, not significant after correcting for six tests), shows no change on the primary content measure, and makes the colours significantly less like the painting's (better on only 2 of 20, p = 0.0004), at nine times the computation"). `:104` "identifies the cause" → "proposes a cause".
  - §2.9 `:996–998`: "It keeps slightly more of the photograph's edges (not significant after correction) and makes the palette significantly less faithful to the painting".
  - `:503` "turns out to drive" → "is our explanation for".
  - Every count and p-value read from `eval20_results.json` in BR; the correction threshold computed from the number of sign tests.
- **Blocked by:** nothing (after R-04, which edits the same intro paragraph)
- **Evidence:** SSIM and edge IoU both p = 0.0414, neither below 0.05/6 = 0.0083; primary content measure 10/20, p = 1.0; colour 2/20, p = 0.0004 (`part2_SEALED_eval20_stats.py`).

#### RS-02 · §2.9: the development data already showed the colour problem, the cause is presented as proven, and the search's own numbers are misdescribed
- **Done 18 December:** §2.8 (was §2.9) rewritten with the second-pass wording. The development picks (coarse on 5 of 6, colour worse on all 5) are computed in BR from `enhance_tuning.json` and `style_policy.json`; the TS1 sentence is replaced by a neutral one ("The objective was frozen without a colour term."), with no claim about who looked. Probability figures and profile counts computed from `eval20_results.json`; §2.4 "16-fold" also computed.
- **Covers:** P2S-01, P2S-04 (the rest), P2S-05, P2S-X1
- **Fix type:** limitation (the objective is frozen; wording only)
- **Area:** report text BR `:646–648`, `:882–883`, `:1028–1110`
- **The fix (one PR, one text):**
  - `:1062–1068` (P2S-01, with the second-pass changes): "Neither could be tried after the freeze. The warning sign was already in the development data: recomputing the final objective on the six development pairs shows it picks the coarse profile on {five} of them, and those {five} picks increase the colour distance to the painting (our primary style measure), on one pair only slightly. [Team: did anyone look at this before the freeze?] … which is the real lesson of this part." At `:1106–1110`, delete "and the reason it can be diagnosed rather than merely regretted is that …".
  - P2S-04 with the second-pass changes: `:1079–1088` "One observation fits this explanation" and "With only two such photos this is consistent with the profile being the cause, not proof of it; the direct test (repainting the same photos with the profile forced) was not run, because the method was frozen." `:1028` → "Why: our explanation." `:1051–1055` → "we assumed the style classifier relies mainly on texture and brush shape, but we did not test this; if it does use colour, the explanation below is incomplete." (Keep "SSIM … luminance only": `metrics_style.py:89` uses `_luma`.) `:1058–1060` → "a classifier whose sensitivity to colour we did not test". `:647–648` → "and we did not test whether it contributes". `:883` → "is our main explanation (§2.9)".
  - `:1091–1096` (P2S-05, second-pass ending): "SSIM, one of the two terms, does rise (better on 15 of 20). The other, the classifier's probability of the target painting, does not: its mean falls slightly (0.166 to 0.159) and it is higher for the enhanced output on only 10 of 20 photos. The objective improved because SSIM rose, not because the classifier became more confident." Do not add "the SSIM term dominates the choice" (the pick is the highest-SSIM candidate on only 8 of 20).
  - `:882` and `:1056` (P2S-X1): `f"On {top_n} of the {len(profiles)} …"`, computed like the table.
- **Numbers:** computed in BR: the development picks from `enhance_tuning.json` (argmax of log(`full_target_prob`) + μ · `ssim_content`, μ from `style_policy.json`), their profile and their `colour_emd_style` against `uniformx1`; the target-probability figures and profile counts from `eval20_results.json`. Not from `review/checks/part2_SEALED_eval20_stats.py`.
- **Blocked by:** team answer (TS1) for one sentence
- **Evidence:** at μ = 16 the development picks are coarse on 5 of 6, and colour gets worse on all 5 (`part2_SEALED_eval20_stats.py`); the report's own "4 of 6" needs these same picks, so they were computed before the freeze (part2-SEALED-second-pass.md P2S-01).

#### RS-03 · The appendix captions say "visibly" and "over-stylised", but they are templates picked from two numbers
- **Done 18 December:** no per-pair look and no overrides. The captions keep a short note chosen by the same four rules (plus the fallback), now worded from the numbers only ("better on both primary measures", "the trade-off", "worse on content by more than 0.02", "content within ±0.02, worse on colour"), and the appendix says the note is chosen by a fixed rule, not by looking at the images. §2.7 no longer claims visible speckle (says it was not measured and names pairs 04 and 07, computed); §2.8 "visually convincing" → "covered by unit tests (Part 4)". The talk-through pairs for R-29 are left to the defense work.
- **Covers:** P2S-03
- **Fix type:** team only
- **Area:** report text BR `:1370–1390` (rules at `:1377–1385`), `:971–975`, `:1107`
- **The fix:** the three of us look at each `reports/figures/eval20/pair_XX.jpg`. For each pair, keep the verdict or write our own sentence in a per-pair override dict in BR (e.g. `CAPTION_OVERRIDES = {"content_09": "…"}`, used before the rule). Remove "visibly" and "over-stylised" from the templates unless a person confirmed them. Note there are four rules, not three: the second pass found a fourth, "wins on both axes", for pairs 11 and 15. Check the red speckle claim (`:973–975`) on pairs 04 and 07 and keep it only if we see it (H3). Change "visually convincing" (`:1107`) to what we judge, unless RS-02's deletion already removed it. Each of us prepares one win, one loss and one trade-off pair to talk through; the three for §2.9 go into R-29.
- **Blocked by:** team (TS2, H3)
- **Evidence:** the rule groups recompute exactly from `eval20_results.json`: over-stylised 01, 09, 10, 13, 19; "for nothing" 02, 04, 06, 12, 16, 17; trade-off 03, 05, 07, 08, 14, 18, 20; both axes 11, 15 (part2-SEALED-second-pass.md P2S-03).

### Should fix

#### RS-04 · The first preference-study attempt can't be checked, and its rater is not named
- **Dropped 18 December (R-02c):** the preference study, including the first attempt, is no longer in the report.
- **Covers:** P2S-06; H5
- **Fix type:** team only
- **Area:** report text BR `:888–921`, `:947–951`
- **The fix:** Lydia confirms who rated attempt 1 and provides `reports/preference_study_attempt1/`. If the folder is added, keep the paragraph (it then rebuilds; R-02 already makes a missing folder print `!!`). If not, rewrite it without numbers: "A first attempt, rated by one person who knew the methods, used a left/right coin flip that came out badly unbalanced; we discarded it and its result." Then report the new three-rater blind result (R-02) as the study.
- **Blocked by:** team (H5); input `reports/preference_study_attempt1/`
- **Evidence:** "11 to 1, p = 0.0063", "17 of 20 on the left" and "all 12 items" come only from the missing folder; `if attempt1:` drops the paragraph silently on rebuild.

### Nice to have

#### RS-05 · "Moves mean SSIM by about 0.005": the measured shift is about 0.003
- **Covers:** P2S-07
- **Fix type:** mechanical
- **Area:** report text BR `:789–790`
- **The fix:** "about 0.005" → "about 0.003", or better, computed in BR from the search traces (frozen-code SSIM) against `ssim_content` in `eval20_results.json`.
- **Blocked by:** in sequence after R-13 (same §2.6 paragraph)
- **Evidence:** trace vs recomputed: enhanced −0.0025, baseline −0.0034; nothing in the repo gives 0.005.

#### RS-06 · The app's Generate runs the enhanced mode by default, and the report never says why
- **Covers:** P2S-08
- **Fix type:** team only
- **Area:** report text BR Part 4 table or §2.9
- **The fix:** one sentence, wording by the team, e.g. "The Generate tab runs the enhanced pipeline because the assignment asks for the improved pipeline in the app; given the result in §2.9, the baseline mode is also available and is faster."
- **Blocked by:** team (TS3)
- **Evidence:** `engine.py:392` `mode="enhanced"`; `app.py:279` calls enhanced first; the enhancement is 9 times slower and worse on the primary style measure.

## 3. Team must answer

| # | Question | Unblocks |
|---|---|---|
| TS1 | Before the freeze, did anyone look at which kind of candidate the objective picked on the development pairs? | RS-02 |
| TS2 | For each of the 20 pairs: does the caption match what we see? Which pairs will each of us talk through (one win, one loss, one trade-off)? | RS-03, R-29 |
| H3 | Do we see the red speckle on pairs 04 and 07? | RS-03 |
| H5 | ~~Who rated the first preference study, and where is its folder?~~ Dropped with the study (R-02c). | RS-04 |
| TS3 | Why does the app run the enhanced mode by default, in our words? (also a likely defense question) | RS-06 |

## 4. Cheap wins

None from the sealed lists. The project's five are in `RANKED.md`.

## 5. Not checked

| Check | Waiting for | Entries |
|---|---|---|
| The first study's numbers and its rater | `reports/preference_study_attempt1/` and the team (Lydia) | RS-04 |
| The captions against the images | the team's own look, after the blind rating | RS-03 |
| Where the "0.005" came from (perhaps the intermediate `metrics_style.py` version `e1ea5466`) | nothing saved; that version is not in the repo | RS-05 |
