"""Re-create the painting-crop plan of src/style_classifier.py:123-144 with Python's
`random` (numpy is not installed, so this is the same scheme, not the same seed) and
measure how much training crops overlap the validation tiles.
Usage: python3 tile_leak_sim.py <repo root>"""
import json, random, struct, sys
root = sys.argv[1]
def jpeg_size(p):
    data = open(p, 'rb').read(); i = 2
    while i < len(data):
        if data[i] != 0xFF: i += 1; continue
        m = data[i + 1]
        if m in (0xC0, 0xC1, 0xC2):
            h, w = struct.unpack('>HH', data[i + 5:i + 9]); return w, h
        i += 2 + struct.unpack('>H', data[i + 2:i + 4])[0]
man = json.load(open(f'{root}/materials/styles/manifest.json'))
sizes = {m['file']: jpeg_size(f"{root}/materials/styles/{m['file']}") for m in man}
G = 4; tot_train = tot_overlap = 0; cover = []
for seed in range(20):
    rng = random.Random(seed)
    for f, (w, h) in sizes.items():
        tiles = [(r, c) for r in range(G) for c in range(G)]; rng.shuffle(tiles); val = set(tiles[:3])
        covered = set()
        for _ in range(160):
            frac = rng.uniform(0.18, 0.45); cw, ch = int(w * frac), int(h * frac)
            x = rng.randrange(0, max(1, w - cw)); y = rng.randrange(0, max(1, h - ch))
            tile = (min(G - 1, (y + ch // 2) * G // h), min(G - 1, (x + cw // 2) * G // w))
            if tile in val: continue
            tot_train += 1
            tot_overlap += any(x < (c + 1) * w / G and x + cw > c * w / G and
                               y < (r + 1) * h / G and y + ch > r * h / G for r, c in val)
            for gx in range(64):
                for gy in range(64):
                    px, py = (gx + .5) * w / 64, (gy + .5) * h / 64
                    if (min(G - 1, int(py * G // h)), min(G - 1, int(px * G // w))) in val \
                            and x <= px < x + cw and y <= py < y + ch:
                        covered.add((gx, gy))
        cells = sum(1 for gx in range(64) for gy in range(64)
                    if (min(G - 1, int(((gy + .5) * h / 64) * G // h)),
                        min(G - 1, int(((gx + .5) * w / 64) * G // w))) in val)
        cover.append(len(covered) / cells)
print('training crops that overlap a validation tile: %.1f%%' % (100 * tot_overlap / tot_train))
print('share of validation-tile area inside >=1 training crop: %.1f%%' % (100 * sum(cover) / len(cover)))
