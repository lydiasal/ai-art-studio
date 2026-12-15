"""Check 5: how 'held-out' are the held-out queries? With a fixed 20-painting gallery, a test or
final query can target the same painting(s) as a dev query. For each held-out query, find the
dev query with the same set of grade-2 paintings, and the dev query with the highest word overlap
(Jaccard on content words). Also counts how often each painting is a grade-2 target per split.
Read-only."""
import re
from collections import Counter
from part3_common import Q, GALLERY

STOP = {"a", "an", "the", "of", "and", "or", "with", "in", "on", "at", "by", "for", "to", "from", "into",
        "that", "its", "as", "is", "are", "very", "one", "single", "many", "small", "seen", "over", "full"}


def words(t):
    return {w.rstrip("s") for w in re.findall(r"[a-z]+", t.lower()) if w not in STOP and len(w) > 2}


def top(q):
    return frozenset(f for f, g in q["rel"].items() if g == 2)


dev = [q for q in Q.values() if q["split"] == "dev"]
same_target = 0; n = 0
for split in ("test", "final"):
    for q in [x for x in Q.values() if x["split"] == split]:
        n += 1
        twins = [d["id"] for d in dev if top(d) == top(q)]
        best = max(dev, key=lambda d: len(words(d["text"]) & words(q["text"])) / len(words(d["text"]) | words(q["text"])))
        j = len(words(best["text"]) & words(q["text"])) / len(words(best["text"]) | words(q["text"]))
        same_target += bool(twins)
        if twins or j >= 0.2:
            print(f"   {q['id']} ({split}) '{q['text']}'  same grade-2 set as dev {twins or '-'};"
                  f" closest dev wording {best['id']} '{best['text']}' (Jaccard {j:.2f})")
print(f"held-out queries whose grade-2 painting set equals some dev query's: {same_target}/{n}")
for split in ("dev", "test", "final"):
    c = Counter(f for q in Q.values() if q["split"] == split for f in top(q))
    print(f"{split}: paintings that are a grade-2 target at least once {len(c)}/20; never: "
          f"{sorted(set(GALLERY) - set(c))}")
