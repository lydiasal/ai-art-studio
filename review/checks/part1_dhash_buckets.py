"""Part 1 check: does the bucket shortcut in src/data_pets.py:71-85 compare every pair of
hashes within Hamming distance 4?

The draft splits each 64-bit hash into 4 blocks of 16 bits and only compares two images
if at least one block is identical. Pigeonhole guarantees a shared block only when the
number of differing bits is smaller than the number of blocks (distance <= 3).
This script re-implements just the bucket rule in plain Python (no torch) and counts.
Read-only. Usage: python3 review/checks/part1_dhash_buckets.py
"""
import random
from itertools import combinations
from math import comb

BLOCKS = (0, 16, 32, 48)


def shares_bucket(a: str, b: str) -> bool:
    return any(a[s:s + 16] == b[s:s + 16] for s in BLOCKS)


print("1. Constructed pair")
a = "0" * 64
b = list(a)
for pos in (0, 16, 32, 48):
    b[pos] = "1"
b = "".join(b)
print(f"   hamming = {sum(x != y for x, y in zip(a, b))}, shares a bucket = {shares_bucket(a, b)}")

print("\n2. Exact share of pairs at each distance that are never compared")
for d in range(0, 6):
    # a pair is missed iff every block has >= 1 differing bit
    missed = 0
    total = comb(64, d)
    if d >= 4:
        # count placements of d bits over 4 blocks of 16 with every block non-empty
        # inclusion-exclusion over empty blocks
        missed = sum((-1) ** k * comb(4, k) * comb(16 * (4 - k), d) for k in range(0, 5))
    print(f"   distance {d}: {missed}/{total} = {missed / total:.4f} of pairs never compared")

print("\n3. Monte Carlo confirmation at distance 4")
random.seed(0)
n, miss = 200_000, 0
for _ in range(n):
    pos = random.sample(range(64), 4)
    bb = list(a)
    for p in pos:
        bb[p] = "1"
    miss += not shares_bucket(a, "".join(bb))
print(f"   {miss}/{n} = {miss / n:.4f} missed")

print("\n4. With 5 blocks (e.g. 13+13+13+13+12 bits) every pair at distance <= 4 shares a block")
cuts = [(0, 13), (13, 26), (26, 39), (39, 52), (52, 64)]
ok = all(any(all(p < s or p >= e for p in pos) for s, e in cuts)
         for pos in combinations(range(64), 4))
print(f"   all C(64,4) = {comb(64, 4)} placements share a block: {ok}")
