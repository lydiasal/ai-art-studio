# Blind preference rating

**Why:** the report's §2.7 says the blind study was never run and calls this "the clearest gap in the project". None of us has seen which output is which yet, so we can still rate blind. This only works if we do it before looking at any Part 2 results.

## Until you have rated, do not open

- `reports/figures/eval20/` (the file names say "baseline" and "enhanced")
- the report's Part 2 result sections (§2.6–2.9) and its Visual appendix
- `review/claims/part2-eval20-SEALED.md`
- `reports/preference_study/_key_do_not_open_before_rating.json`
- `reports/figures/style_grid/` and `reports/figures/candidate_sheets/`, and the report's §2.3–2.5 figures. They show development photos only, but they show what the frozen settings and the enhancement's candidates look like, which could give away which output is which.
- `review/problems/part2-SEALED.md` and `review/problems/part2-SEALED-skeptic.md`

## What it needs (blocked)

The study script (`python -m src.preference_study build`) makes 20 sheets: the original photo, the painting, and the two outputs as **A** and **B** in a balanced random order. It needs files that are **not in the repo**:

- **`eval/content20/`, the 20 original photos.** Lydia has them. Or:
- **`reports/preference_study/`, the study folder the draft already prepared** (sheets, blank ballots, key). If Lydia has it, use it as is.

## The rater count

The script has ballots for 2 raters (`rater1`, `rater2`). For all three of us to rate, a third ballot needs a one-line change (`RATERS` in `src/preference_study.py`). This is a mechanical change to the study script, not to the method.

## How to rate (once the sheets exist)

1. Each of us rates alone, without talking about it.
2. Open `reports/preference_study/sheets/item_01.jpg` … `item_20.jpg`.
3. In your ballot (`reports/preference_study/ballots/raterN.csv`), answer three questions per item with `A`, `B` or `tie`:
   - **content:** which keeps the original photo's subject and structure better?
   - **style:** which looks more like the painting?
   - **overall:** which do you prefer as a piece of art?
4. Nobody opens the key. When all ballots are done, `python -m src.preference_study score` does the scoring.
5. The result goes into §2.7 as it is. It changes nothing in the method.
