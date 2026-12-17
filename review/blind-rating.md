# Blind preference rating

**Why:** the report's §2.7 says the blind study was never run and calls this "the clearest gap in the project". None of us has seen which output is which yet, so we can still rate blind. This only works if we do it before looking at any Part 2 results.

## Until you have rated, do not open

- `reports/figures/eval20/` (the file names say "baseline" and "enhanced")
- the report's Part 2 result sections (§2.6–2.9) and its Visual appendix
- `review/claims/part2-eval20-SEALED.md`
- `reports/preference_study/_key_do_not_open_before_rating.json`
- `reports/figures/style_grid/` and `reports/figures/candidate_sheets/`, and the report's §2.3–2.5 figures. They show development photos only, but they show what the frozen settings and the enhancement's candidates look like, which could give away which output is which.
- `review/problems/part2-SEALED.md` and `review/problems/part2-SEALED-skeptic.md`

## The rater bundle (checked 17 December)

Lydia sent `preference-study-for-raters.zip` (3.2 MB, sha256 starts `b6c2badfdfd1c4f9`), built from the draft's prepared `reports/preference_study/` folder (dated 9 December). Checked before rating:
- It holds only the 20 sheets, two blank ballots (`rater1.csv`, `rater2.csv`, identical and empty) and `INSTRUCTIONS.md`. **No key.**
- The sheets carry only the labels "the original photo", "the reference painting", "A", "B" and the item number. There is no metadata (EXIF or text chunks) and no method name anywhere in the files.
- `src/preference_study.py` builds the sheets with a balanced, seeded left/right order (exactly half of the items each way). `INSTRUCTIONS.md` still says "coin flip per item"; that wording is fixed in R-02 and does not matter for rating.

So we don't need the 20 original photos or a rebuild for the rating. We still need the photos for the manifest and consent checks (`inputs.md`, H9).

## Who rates

**May and Adi**, one ballot each (`rater1.csv`, `rater2.csv`). Lydia built the evaluation and has seen its results, so she doesn't rate. With two raters, no `RATERS` change is needed.

Lydia keeps the key. **Scoring waits until the R-02 scoring fix is merged**, and its commit is written here: ______.

## How to rate (once the sheets exist)

1. Each of us rates alone, without talking about it.
2. Unzip the bundle and open `reports/preference_study/sheets/item_01.jpg` … `item_20.jpg`.
3. In your ballot (`reports/preference_study/ballots/raterN.csv`), answer three questions per item with `A`, `B` or `tie`:
   - **content:** which keeps the original photo's subject and structure better?
   - **style:** which looks more like the painting?
   - **overall:** which do you prefer as a piece of art?
4. Nobody who rates opens the key. Don't show your ballot to the other rater. When both ballots are done, send them to Lydia, who runs `python -m src.preference_study score` (after R-02 is merged).
5. The result goes into §2.7 as it is. It changes nothing in the method.
