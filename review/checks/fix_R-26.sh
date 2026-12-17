#!/usr/bin/env bash
# Check for R-26: git ignores the personal photos, datasets, app outputs and the study key,
# and still tracks the committed sample photos, the ballots and the weights' pointer files.
set -u
cd "$(dirname "$0")/../.."
fail=0
for p in data/pets_splits.json data/oxford_pet/x.jpg eval/content20/photo.jpg materials/content/my_photo.jpg \
         outputs/a.png student/outputs/a.png reports/REPORT.html \
         reports/preference_study/_key_do_not_open_before_rating.json reports/preference_study/sheets/item_01.jpg \
         reports/preference_study_attempt1/ballots/rater1.csv weights.pth model.ckpt; do
  if git check-ignore -q --no-index "$p"; then echo "PASS  ignored      $p"; else echo "FAIL  not ignored  $p"; fail=1; fi
done
for p in materials/content/README.md materials/content/dev_church.jpg reports/preference_study/ballots/rater1.csv \
         reports/REPORT.md eval/content20_manifest.json student/checkpoints/analyzer_final.pt; do
  if git check-ignore -q --no-index "$p"; then echo "FAIL  ignored      $p"; fail=1; else echo "PASS  not ignored  $p"; fi
done
n=$(git ls-files -ci --exclude-standard | wc -l | tr -d ' ')
if [[ $n == 0 ]]; then echo "PASS  no tracked file is now ignored"; else echo "FAIL  $n tracked files match an ignore rule:"; git ls-files -ci --exclude-standard; fail=1; fi
exit $fail
