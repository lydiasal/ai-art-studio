# Blind preference rating

**Why:** the report's §2.7 says the blind study was never run and calls this "the clearest gap in the project". None of us has seen which output is which yet, so we can still rate blind. This only works if we do it before looking at any Part 2 results.

## Until you have rated, do not open

- `reports/figures/eval20/` (the file names say "baseline" and "enhanced")
- the report's Part 2 result sections (§2.6–2.9) and its Visual appendix
- `review/claims/part2-eval20-SEALED.md`
- `reports/preference_study/_key_do_not_open_before_rating.json`
- `reports/figures/style_grid/` and `reports/figures/candidate_sheets/`, and the report's §2.3–2.5 figures. They show development photos only, but they show what the frozen settings and the enhancement's candidates look like, which could give away which output is which.
- `review/problems/part2-SEALED.md` and `review/problems/part2-SEALED-second-pass.md`

## The rater bundle (checked 17 December)

Lydia sent `preference-study-for-raters.zip` (3.2 MB, sha256 starts `b6c2badfdfd1c4f9`), built from the draft's prepared `reports/preference_study/` folder (dated 9 December). Checked before rating:
- It holds only the 20 sheets, two blank ballots (`rater1.csv`, `rater2.csv`, identical and empty) and `INSTRUCTIONS.md`. **No key.**
- The sheets carry only the labels "the original photo", "the reference painting", "A", "B" and the item number. There is no metadata (EXIF or text chunks) and no method name anywhere in the files.
- `src/preference_study.py` builds the sheets with a balanced, seeded left/right order (exactly half of the items each way). `INSTRUCTIONS.md` still says "coin flip per item"; that wording is fixed in R-02 and does not matter for rating.

So we don't need the 20 original photos or a rebuild for the rating. We still need the photos for the manifest and consent checks (`inputs.md`, H9).

## Who rates

**One rater: May** (`rater1.csv`; decided 18 December). Adi does not rate. Lydia built the evaluation and has seen its results, so she doesn't rate. With one rater the by-item result is simply May's answers. May decided the report does not state the number of raters (R-02b): §2.7 keeps the "small sample … indicative, not conclusive" caveat, and nothing in it claims or implies more than one rater. If asked at the defense, any of us says plainly that May rated alone.

Before rating, May had read one message from Lydia that mentioned a Part 2 result in general terms. It did not say which side is which on any sheet. The report should say this in one clause.

**Order (so the ballot is provably done before the key is seen):**
1. May fills in `rater1.csv`. The sheets are unpacked outside the repo, in `project/inputs/preference_study/`.
2. The finished ballot is committed to `reports/preference_study/ballots/rater1.csv` **before** anyone opens the key.
3. Then the key is used: Lydia runs `python -m src.preference_study score` on the `review` branch (R-02 is merged, commit `fa7daf9`), or she sends the key file and it is scored on the inputs machine.

## How to rate (once the sheets exist)

1. Each of us rates alone, without talking about it.
2. Unzip the bundle and open `reports/preference_study/sheets/item_01.jpg` … `item_20.jpg`.
3. In your ballot (`reports/preference_study/ballots/raterN.csv`), answer three questions per item with `A`, `B` or `tie`:
   - **content:** which keeps the original photo's subject and structure better?
   - **style:** which looks more like the painting?
   - **overall:** which do you prefer as a piece of art?
4. Nobody who rates opens the key. Don't show your ballot to the other rater. When both ballots are done, send them to Lydia, who runs `python -m src.preference_study score` (after R-02 is merged).
5. The result goes into §2.7 as it is. It changes nothing in the method.

## Done

**18 December:** May completed `rater1.csv` (20 items, every answer A, B or tie; sha256 starts `e177470168f562de`). It was committed before anyone opened the key. Next: scoring with the key.

## Dropped (18 December)

May decided to drop the preference study (R-02c): the brief asks only for side-by-side images and a discussion. The report no longer has the study section, the ballot is **not** scored, and the key is not needed. `rater1.csv` stays in the repo as the record of the rating.
