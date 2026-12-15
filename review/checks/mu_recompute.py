"""Recompute the final objective J = log p(target) + mu * SSIM on the six development
pairs from the saved full-run numbers in reports/enhance_tuning.json, and compare the
pick with reports/human_candidate_picks.json. Usage: python3 mu_recompute.py <repo root>"""
import json, math, sys
root = sys.argv[1]
e = json.load(open(f'{root}/reports/enhance_tuning.json'))
h = json.load(open(f'{root}/reports/human_candidate_picks.json'))['picks']
mult = lambda c: c.split('x')[1]
for mu in [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 32]:
    picks = []; am = ac = 0
    for p in e['pairs']:
        key = p['content'] + '__' + p['style'][:-4]
        best = max(p['candidates'], key=lambda r: math.log(max(r['full_target_prob'], 1e-9)) + mu * r['ssim_content'])
        picks.append(best['candidate']); am += mult(best['candidate']) == mult(h[key]); ac += best['candidate'] == h[key]
    print(f"mu={mu:<3} multiplier agreement {am}/6  exact-candidate agreement {ac}/6  "
          f"distinct multipliers {len(set(map(mult, picks)))}  distinct candidates {len(set(picks))}")
