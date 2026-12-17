"""Part 2 — a small blinded human preference study.

The assignment says quantitative style-transfer metrics are optional and warns
that classifier confidence proves nothing. Human preference is therefore the
most direct evidence available, so it is collected properly rather than
casually:

  * the protocol below is fixed before any rating happens;
  * each of the 20 pairs is shown as one image with the two outputs side by
    side. The left/right order is balanced: exactly half of the items have the
    baseline on the left, in a seeded random order. The filenames carry no hint
    of which side is which;
  * raters answer three questions per pair, each with A, B or tie: which
    preserves the photo better, which looks more like the painting, and which
    they prefer overall;
  * the key that maps each pair to its left/right condition is written to a
    separate file that raters do not open;
  * results are reported per rater and pooled by item: for each item and
    question, the method with more votes (ties ignored) wins the item, and an
    equal count drops it. A two-sided sign test runs over items, so each item
    counts once however many raters there are. Raw agreement is reported for
    every pair of raters, with the mean. The results are labelled indicative
    rather than conclusive, because a few raters is a small sample.

Usage
  python -m src.preference_study build     # make the blinded sheets + empty ballots
  python -m src.preference_study score     # read the ballots and report
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
EVAL_FIG = ROOT / "reports" / "figures" / "eval20"
STUDY = ROOT / "reports" / "preference_study"
SHEETS = STUDY / "sheets"
KEY_FILE = STUDY / "_key_do_not_open_before_rating.json"
BALLOT = STUDY / "ballots"
RESULT = ROOT / "reports" / "preference_study_results.json"

QUESTIONS = {
    "content": "Which image keeps the original photo's subject and structure better?",
    "style": "Which image looks more like the reference painting?",
    "overall": "Which image do you prefer overall as a piece of art?",
}
ANSWERS = ("A", "B", "tie")
RATERS = ("rater1", "rater2")


def build(seed: int = 20270108) -> None:
    rng = random.Random(seed)
    pairs = sorted(p.name.replace("_baseline.png", "")
                   for p in EVAL_FIG.glob("content_*_baseline.png"))
    if not pairs:
        raise SystemExit(f"no evaluation outputs in {EVAL_FIG}; run src.run_eval20 first")

    SHEETS.mkdir(parents=True, exist_ok=True)
    BALLOT.mkdir(parents=True, exist_ok=True)
    key = {}
    order = pairs[:]
    rng.shuffle(order)

    # A balanced assignment, not an independent coin flip per item. The first
    # version flipped a coin per item and happened to put the baseline on the left
    # in 17 of 20 items; with an imbalance like that, a rater with any preference
    # for one side produces a result that is indistinguishable from a real effect.
    # Forcing exactly half of the items to each side removes that failure mode.
    sides = [True] * (len(order) // 2) + [False] * (len(order) - len(order) // 2)
    rng.shuffle(sides)

    for display_index, stem in enumerate(order, 1):
        baseline = Image.open(EVAL_FIG / f"{stem}_baseline.png").convert("RGB")
        enhanced = Image.open(EVAL_FIG / f"{stem}_enhanced.png").convert("RGB")
        content = Image.open(next(
            p for p in (ROOT / "eval" / "content20").glob(f"{stem}.*")
        )).convert("RGB")
        style_file = json.loads((ROOT / "reports" / "eval20_results.json").read_text())
        style_name = next(r["style"] for r in style_file["pairs"] if r["content"] == stem)
        style = Image.open(ROOT / "materials" / "styles" / style_name).convert("RGB")

        baseline_on_left = sides[display_index - 1]
        left, right = (baseline, enhanced) if baseline_on_left else (enhanced, baseline)
        key[f"item_{display_index:02d}"] = {
            "content": stem, "style": style_name,
            "left": "baseline" if baseline_on_left else "enhanced",
            "right": "enhanced" if baseline_on_left else "baseline",
        }

        cell = 420
        sheet = Image.new("RGB", (cell * 4, cell + 46), (255, 255, 255))
        draw = ImageDraw.Draw(sheet)
        for i, (label, img) in enumerate([
            ("the original photo", content), ("the reference painting", style),
            ("A", left), ("B", right),
        ]):
            thumb = img.copy()
            thumb.thumbnail((cell - 10, cell - 10))
            sheet.paste(thumb, (i * cell + (cell - thumb.width) // 2,
                                (cell - thumb.height) // 2))
            draw.text((i * cell + 8, cell + 10), label, fill=(0, 0, 0))
        draw.text((8, cell + 28), f"item_{display_index:02d}", fill=(90, 90, 90))
        sheet.save(SHEETS / f"item_{display_index:02d}.jpg", quality=92)

    on_left = sum(1 for v in key.values() if v["left"] == "baseline")
    assert abs(on_left - len(key) / 2) <= 0.5, \
        f"assignment is not balanced: baseline is on the left in {on_left}/{len(key)}"
    KEY_FILE.write_text(json.dumps(key, indent=2))
    print(f"balanced assignment: the baseline is on the left in {on_left}/{len(key)} items")
    for rater in RATERS:
        path = BALLOT / f"{rater}.csv"
        if path.is_file():
            print(f"-- keeping existing ballot {path.name}")
            continue
        with open(path, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["item", "content", "style", "overall"])
            for display_index in range(1, len(order) + 1):
                writer.writerow([f"item_{display_index:02d}", "", "", ""])
    (STUDY / "INSTRUCTIONS.md").write_text(f"""# Blinded preference study — instructions

Fixed before any result was generated. Do not open `{KEY_FILE.name}` until every
ballot is complete.

For each `sheets/item_XX.jpg` you see four images: the original photo, the
reference painting, and two stylised results labelled **A** and **B**. Which of
A and B came from which method is hidden. The order is balanced: exactly half of the\nitems have the baseline on the left, in a seeded random order.

Fill in `ballots/<your name>.csv`. For each item answer three questions with
`A`, `B`, or `tie`:

| column | question |
| --- | --- |
| content | {QUESTIONS['content']} |
| style | {QUESTIONS['style']} |
| overall | {QUESTIONS['overall']} |

Rules: judge each item on its own, do not go back and revise earlier items, and
use `tie` only when you genuinely cannot choose. There are {len(order)} items.

When both ballots are done, run `python -m src.preference_study score`.
""")
    print(f"built {len(order)} blinded sheets in {SHEETS}")
    print(f"ballots to fill: {', '.join(str(BALLOT / f'{r}.csv') for r in RATERS)}")
    print(f"instructions: {STUDY / 'INSTRUCTIONS.md'}")


def _sign_test(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    try:
        from scipy.stats import binomtest

        return float(binomtest(max(wins, losses), n=n, p=0.5, alternative="two-sided").pvalue)
    except Exception:  # noqa: BLE001
        from math import comb

        k = max(wins, losses)
        return float(min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2**n))


def score() -> None:
    key = json.loads(KEY_FILE.read_text())
    ballots: dict[str, dict[str, dict[str, str]]] = {}
    for path in sorted(BALLOT.glob("*.csv")):
        rows = {}
        # utf-8-sig: a ballot saved as "CSV UTF-8" by Excel or Numbers starts with a
        # byte-order mark, which would otherwise end up in the first column's name.
        with open(path, newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                if any((row.get(q) or "").strip() for q in QUESTIONS):
                    rows[row["item"]] = {q: (row.get(q) or "").strip().lower()
                                         for q in QUESTIONS}
        if rows:
            ballots[path.stem] = rows
    if not ballots:
        raise SystemExit(f"no completed ballots in {BALLOT}")

    results: dict = {"protocol": {
        "questions": QUESTIONS, "answers": list(ANSWERS), "n_items": len(key),
        "blinding": "balanced: exactly half of the items have the baseline on the left, "
                    "in a seeded random order; raters never saw which method produced "
                    "which side",
        "pooling": "by item: for each item and question, the method with more votes "
                   "(ties ignored) wins the item; an equal count drops the item. The sign "
                   "test runs over items, so each item counts once.",
        "caveat": f"{len(ballots)} raters is a small sample; these results are indicative, "
                  "not conclusive",
    }, "raters": {}}

    for rater, rows in ballots.items():
        per_question = {}
        for q in QUESTIONS:
            enhanced = baseline = tie = invalid = 0
            for item, answers in rows.items():
                choice = answers.get(q, "")
                if choice == "tie":
                    tie += 1
                elif choice in ("a", "b"):
                    side = "left" if choice == "a" else "right"
                    picked = key[item][side]
                    if picked == "enhanced":
                        enhanced += 1
                    else:
                        baseline += 1
                elif choice:
                    invalid += 1
            per_question[q] = {
                "enhanced_preferred": enhanced, "baseline_preferred": baseline,
                "ties": tie, "invalid": invalid,
                "p_value_sign_test": _sign_test(enhanced, baseline),
            }
        # A rater who always picks the same side tells you about the layout, not the
        # images. This is reported next to their answers so it cannot pass unnoticed.
        side_counts = {"A": 0, "B": 0, "tie": 0}
        for answers in rows.values():
            for q in QUESTIONS:
                choice = answers.get(q, "")
                if choice in ("a", "b"):
                    side_counts[choice.upper()] += 1
                elif choice == "tie":
                    side_counts["tie"] += 1
        decided = side_counts["A"] + side_counts["B"]
        results["raters"][rater] = {
            "n_rated": len(rows), "per_question": per_question,
            "position_bias_check": {
                **side_counts,
                "share_of_decided_answers_on_the_left": (side_counts["A"] / decided)
                if decided else None,
                "warning": ("this rater chose the same side for almost every decided "
                            "answer, so their answers may reflect position rather than "
                            "image quality")
                if decided and (side_counts["A"] / decided > 0.85
                                or side_counts["A"] / decided < 0.15) else "",
            },
        }

    # inter-rater agreement on the raw A/B/tie answers, for every pair of raters
    names = sorted(ballots)
    if len(names) >= 2:
        pairs = {}
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = ballots[names[i]], ballots[names[j]]
                common = sorted(set(a) & set(b))
                pairs[f"{names[i]}-{names[j]}"] = {
                    q: {"items": len(common),
                        "agreed": sum(1 for item in common if a[item].get(q) == b[item].get(q))}
                    for q in QUESTIONS}
        agreement = {}
        for q in QUESTIONS:
            rates = [p[q]["agreed"] / p[q]["items"] for p in pairs.values() if p[q]["items"]]
            agreement[q] = {
                "pairs": {k: {**p[q], "raw_agreement": p[q]["agreed"] / p[q]["items"]
                              if p[q]["items"] else 0.0} for k, p in pairs.items()},
                "raw_agreement": sum(rates) / len(rates) if rates else 0.0,
            }
        results["inter_rater_agreement"] = agreement

    # pooled by item: each item counts once, however many raters there are
    def method_of(item: str, choice: str) -> str | None:
        if choice not in ("a", "b") or item not in key:
            return None
        return key[item]["left" if choice == "a" else "right"]

    pooled = {}
    for q in QUESTIONS:
        enhanced = baseline = no_majority = 0
        for item in sorted(key):
            votes = [method_of(item, ballots[r].get(item, {}).get(q, "")) for r in names]
            e, b = votes.count("enhanced"), votes.count("baseline")
            if e == 0 and b == 0 and not any(item in ballots[r] for r in names):
                continue  # nobody rated this item
            if e > b:
                enhanced += 1
            elif b > e:
                baseline += 1
            else:
                no_majority += 1
        pooled[q] = {"enhanced_preferred": enhanced, "baseline_preferred": baseline,
                     "no_majority": no_majority,
                     "p_value_sign_test": _sign_test(enhanced, baseline)}
    results["pooled"] = pooled

    RESULT.write_text(json.dumps(results, indent=2))
    print("=== blinded preference study ===")
    for q, row in pooled.items():
        print(f"  {q:8s} items won: enhanced {row['enhanced_preferred']:3d} · baseline "
              f"{row['baseline_preferred']:3d} · no majority {row['no_majority']:3d} "
              f"· sign test over items p={row['p_value_sign_test']:.4f}")
    if "inter_rater_agreement" in results:
        for q, row in results["inter_rater_agreement"].items():
            per_pair = ", ".join(f"{k} {v['agreed']}/{v['items']}" for k, v in row["pairs"].items())
            print(f"  agreement on {q:8s} mean {row['raw_agreement']:.0%} ({per_pair})")
    print(f"wrote {RESULT}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "score"])
    args = ap.parse_args()
    build() if args.cmd == "build" else score()


if __name__ == "__main__":
    main()
