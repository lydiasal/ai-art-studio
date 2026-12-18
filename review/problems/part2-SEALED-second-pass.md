**Do not open until you have done the blind rating (see review/blind-rating.md).**

# Part 2 second pass: verdicts on `review/problems/part2-SEALED.md` (SEALED)

**Stage 2 ("Check"), 15 December 2026.** Second pass on the Part 2 list. This file contains results on the 20 final photos.

**How we checked.** Everything was read-only. We reran `review/checks/part2_SEALED_eval20_stats.py`, and its output matches the first-pass block exactly. We recomputed the appendix caption rules from `eval20_results.json`, the SSIM shift for both methods, and two extra quantities from the search traces:
- whether the baseline output is the `uniformx1` candidate: yes, its target probability equals that trace entry on 20/20;
- which term the search's pick follows: the pick is the highest-SSIM candidate on 8/20 photos, and the highest-probability candidate on 2/20.

---

## 1. Verdict table

| ID | First-pass severity | Verdict | Final severity | One-line reason |
|---|---|---|---|---|
| P2S-01 | must fix | holds, fix changed | must fix | The recompute is right: at μ = 16 the development picks are coarse on 5/6, and colour gets worse on all 5. The report itself must already have computed these picks to claim "4 of 6", so "did not surface" is weak. But "five of six" needs a saved source, and the new wording should name the measure. |
| P2S-02 | must fix | holds | must fix | p = 0.0414 for SSIM and edge IoU, and neither survives correction for 6 tests (Bonferroni or Holm). The primary content measure is 10/20, p = 1. The headline "significantly improves structural fidelity" overstates this. |
| P2S-03 | must fix | holds | must fix | The rule groups recompute exactly: over-stylised 01, 09, 10, 13, 19; "for nothing" 02, 04, 06, 12, 16, 17; trade-off 03, 05, 07, 08, 14, 18, 20; and a fourth rule, "wins on both axes", for 11 and 15. No human looked. |
| P2S-04 | should fix | holds, fix changed | should fix | "Settles the mechanism beyond argument" rests on 2 photos, with no intervention. The new wording for the classifier ("not trained to rely on colour") is itself doubtful, and `:1051–1055` makes the same untested claim and is not covered by the fix. |
| P2S-05 | should fix | holds, fix changed | should fix | The mean target probability falls (0.1660 → 0.1592) and rises on 10/20 only. The added clause "the SSIM term dominates the choice" is not shown: the pick equals the SSIM-only winner on only 8/20. |
| P2S-06 | should fix | holds | should fix | `reports/preference_study_attempt1/` is not in the repo, and `if attempt1:` (`:898`) silently drops the paragraph on rebuild. Who rated is a team fact, but the problem itself is verified. |
| P2S-07 | nice to have | holds | nice to have | Trace (frozen code) vs recomputed: baseline −0.0034, enhanced −0.0025. Nothing in the repo gives 0.005, which may come from the intermediate `e1ea5466` version, but no record of that exists. |
| P2S-08 | nice to have | holds | nice to have | `engine.py:392` uses `mode="enhanced"` by default, and the app calls enhanced first (`app.py:279`). The assignment asks for the improved pipeline in the app, so this is a wording item, as rated. |

**Missed problems added:** P2S-X1 (nice to have).

---

## 2. Details (every verdict that is not "holds")

### P2S-01: holds, fix changed
The evidence holds. One innocent reading was possible: that nobody computed the final objective on the development pairs before the freeze. It fails, because the report's "4 of 6" multiplier agreement at μ = 16 (`build_report.py:737–738`) can only come from computing exactly these six picks. So the picks were in front of whoever wrote the method.

Changes to the fix:
1. **Saved source.** "five of them" (and "those five picks") come only from `review/checks/`, which is not submitted. Compute them in `build_report.py` at build time from `enhance_tuning.json`: the argmax of `log(full_target_prob) + μ·ssim_content` per pair, its profile, and its `colour_emd_style` against `uniformx1`. P2-01 and P2-02 in the unsealed file get the same treatment.
2. **Name the measure.** "move the colour away from the painting" becomes "increase the colour distance to the painting (our primary style measure)". On florist the change is only +0.0011, so "slightly" is fair for that one.
3. Keep the team confirmation step. The sentence "We did not look at the development results that way before freezing" is a claim about people, and only the team can make it.

### P2S-04: holds, fix changed
The evidence holds: no forced-profile rerun, no μ variation on these photos, no test of the classifier's colour sensitivity, and the conv1_1 claim is not measured. Two changes to the fix:

1. The replacement for `:1058–1060`, "a classifier that we did not train to rely on colour", is doubtful in itself. A 21-way painting-identity classifier trained on crops with only mild jitter (`ColorJitter(0.15, 0.15, 0.15, 0.02)`) very likely *does* use palette, since palette is one of the easiest cues for telling paintings apart. Use: "a classifier whose sensitivity to colour we did not test".
2. The fix misses `:1051–1055`: "the style classifier can identify which of twenty paintings a patch came from using texture and brush shape without needing the palette to match. So neither term … rewards colour fidelity at all." Replace with: "we assumed the style classifier relies mainly on texture and brush shape, but we did not test this; if it does use colour, the explanation below is incomplete."

The SSIM half of that sentence ("luminance only") is correct: `metrics_style.py:89` uses `_luma`. Keep it.

### P2S-05: holds, fix changed
The evidence holds. In both methods the target probability comes from the same scorer, and the baseline equals the `uniformx1` candidate (20/20). So the search always has J(enhanced) ≥ J(baseline), and still the probability fell on average.

The proposed ending, "so at μ = 16 the SSIM term dominates the choice", goes further than the data. Across the 20 traces, the chosen candidate is the highest-SSIM candidate on 8 photos and the highest-probability candidate on 2. On the other 10 it is neither, so the choice is a real compromise. Corrected ending: "…and it is higher for the enhanced output on only 10 of 20 photos. The objective improved because SSIM rose, not because the classifier became more confident." That part is directly supported. If the 8/20 and 2/20 counts are wanted in the report, compute them in `build_report.py` from `search_trace`.

---

## 3. Missed problems

### P2S-X1 Two counts of the chosen profile are typed into the text instead of computed

- **Severity:** nice to have
- **Fix type:** mechanical
- **Location:** `src/build_report.py:882` ("On seventeen of the twenty it picked the same layer profile") and `:1056` ("and it did, on 17 of 20 images")
- **Evidence:** both numbers are correct today: coarse is chosen on 17 of 20 in `eval20_results.json`. But they are plain text, while the paragraph between them already computes `top_n` from the data (`:1017–1018`). The plan's rule: every number comes from a saved result, and numbers typed into the source need a source or come out.
- **Why it matters:** if any fix changes how the table is built, or the JSON is regenerated, these two sentences would silently disagree with the table next to them. They are also exactly the numbers a defense question will probe.
- **Exact fix:** in `:882` use `f"On {top_n} of the {len(profiles)} it picked the same layer profile"` (move the `profiles` and `top_n` computation above §2.6's paragraph, or recompute them there). In `:1056` use `f"on {top_n} of {len(profiles)} images"`.
- **Status:** checked
- **Stage 1 claim IDs:** none
