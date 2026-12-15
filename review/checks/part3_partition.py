"""Check 3: does the section 3.5 tag-overlap partition isolate the tag blend?
Re-derives the partition (same word rule as src/analysis_part3.py) and splits each component's
gain by it, on both held-out splits; also with title/artist words, since the tag text the blend
embeds is 'title by artist: tags'. Then a pooled 40-query bootstrap (python random, not numpy,
so the interval differs slightly from analysis_part3's). Read-only."""
import random, re
from part3_common import FB, P3, Q, GALLERY, mean, rows

STOP = {"a", "an", "the", "of", "and", "or", "with", "in", "on", "at", "by", "for", "to", "from", "into",
        "that", "this", "it", "its", "as", "is", "are", "was", "were", "be", "been", "very", "more", "most",
        "some", "any", "no", "not", "one", "two", "painting", "artwork", "picture", "image", "scene", "seen",
        "looking", "main", "subject", "whole", "almost", "like", "own", "full", "single", "many", "small",
        "big", "large", "across", "over", "under", "through", "their", "them"}  # copied from analysis_part3.py


def words(t):
    return {w for w in re.findall(r"[a-z']+", t.lower()) if w not in STOP and len(w) > 2}


def group(qid, with_title):
    q = Q[qid]; tw = set()
    for f in q["rel"]:
        for t in GALLERY[f]["tags"]:
            tw |= words(t)
        if with_title:
            tw |= words(GALLERY[f]["title"]) | words(GALLERY[f]["artist"])
    return "shares" if words(q["text"]) & tw else "no_share"


def report(split, a, b, label, with_title=False):
    A, B = rows(split, a), rows(split, b)
    out = []
    for g in ("shares", "no_share"):
        ids = [i for i in A if group(i, with_title) == g]
        d = mean(A[i]["ndcg_at_5"] - B[i]["ndcg_at_5"] for i in ids)
        out.append(f"{g} n={len(ids)} base={mean(rows(split,'baseline')[i]['ndcg_at_5'] for i in ids):.3f} delta={d:+.4f}")
    print(f"[{split}] {label:32s} " + " | ".join(out))


print("-- tags only (the report's rule) --")
report("final", "improved", "baseline", "chosen vs raw CLIP (report table)")
report("final", "prompt_ensemble", "baseline", "prompt ensemble vs raw CLIP")
report("final", "ensemble_tag_blend", "prompt_ensemble", "tag blend vs prompt ensemble")
report("test", "improved", "baseline", "chosen vs raw CLIP (NOT reported)")
print("check vs saved P3 tag_overlap.final:",
      {k: round(v["bootstrap_difference"]["mean"], 4) for k, v in P3["tag_overlap"]["final"].items()},
      " test:", {k: round(v["bootstrap_difference"]["mean"], 4) for k, v in P3["tag_overlap"]["test"].items()})
print("-- tags + title + artist words (what the blend actually embeds) --")
report("final", "ensemble_tag_blend", "prompt_ensemble", "tag blend vs prompt ensemble", True)
report("final", "improved", "baseline", "chosen vs raw CLIP", True)
report("test", "improved", "baseline", "chosen vs raw CLIP", True)

print("-- is the partition just easy vs hard queries? gain vs baseline nDCG@5 on final --")
B = rows("final", "baseline")
for cand in ("prompt_ensemble", "ensemble_tag_blend"):
    C = rows("final", cand)
    lo = [i for i in B if B[i]["ndcg_at_5"] < 0.75]; hi = [i for i in B if B[i]["ndcg_at_5"] >= 0.75]
    print(f"   {cand:20s} gain on baseline<0.75 (n={len(lo)}) {mean(C[i]['ndcg_at_5']-B[i]['ndcg_at_5'] for i in lo):+.4f}"
          f" | baseline>=0.75 (n={len(hi)}) {mean(C[i]['ndcg_at_5']-B[i]['ndcg_at_5'] for i in hi):+.4f}")
E = rows("final", "prompt_ensemble")
d = [E[i]["ndcg_at_5"] - B[i]["ndcg_at_5"] for i in B]
print(f"prompt ensemble vs raw CLIP on final: better {sum(x>1e-12 for x in d)}, worse {sum(x<-1e-12 for x in d)}, same {sum(abs(x)<=1e-12 for x in d)}")
for split in ("test", "final"):
    I, Bs = rows(split, "improved"), rows(split, "baseline")
    d = [I[i]["ndcg_at_5"] - Bs[i]["ndcg_at_5"] for i in Bs]
    print(f"chosen vs raw CLIP on {split}: better {sum(x>1e-12 for x in d)}, worse {sum(x<-1e-12 for x in d)}, same {sum(abs(x)<=1e-12 for x in d)}")

print("-- pooled test+final (40 queries), chosen minus raw CLIP, percentile bootstrap 20000 --")
rng = random.Random(1337)
for metric in ("ndcg_at_5", "ap", "p_at_1", "mrr"):
    diffs = []
    for split in ("test", "final"):
        I, Bs = rows(split, "improved"), rows(split, "baseline")
        diffs += [I[i][metric] - Bs[i][metric] for i in Bs]
    n = len(diffs)
    ms = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(20000))
    print(f"   {metric:10s} n={n} mean {mean(diffs):+.4f}  95% CI [{ms[499]:+.4f}, {ms[19499]:+.4f}]")
