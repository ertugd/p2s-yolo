"""VisDrone: staged control vs P2S-YOLO with three seeds each. Two-level bootstrap and clustered McNemar."""
import os
import sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from config import DATA, OUT, weights

ids, gt, wh, fn = load_gt('vis')
G = gt_counts(ids, gt, 10)
C = [f'visdrone__stage2__control_s{i}' for i in range(3)]
S = [f'visdrone__stage2__p2s_s{i}' for i in range(3)]
preds = {t: load_pred(t) for t in C + S}
eng = {t: APEngine(build_dets(ids, gt, preds[t]), G) for t in preds}
out = {'n_img': len(ids), 'n_obj': int(G.sum()), 'map': {t: maps(eng[t].ap()) for t in preds}}
ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
rng = np.random.default_rng(0); B = 1000; n = len(ids)
d = np.zeros((B, 2))
for b in range(B):
    w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
    i, j = rng.integers(0, 3, 2)
    d[b] = np.array(maps(eng[S[i]].ap(w))) - np.array(maps(eng[C[j]].ap(w)))
mS = np.mean([out['map'][t] for t in S], 0); mC = np.mean([out['map'][t] for t in C], 0)
out['boot2'] = {'d50': float(mS[0] - mC[0]), 'ci50': ci(d[:, 0]), 'd': float(mS[1] - mC[1]), 'ci': ci(d[:, 1]), 'p': float((d[:, 1] <= 0).mean())}
print('boot2', out['boot2'], flush=True)
oc = {t: object_outcomes(ids, gt, preds[t], 0.25) for t in preds}
area = oc[S[0]]['area']; img = oc[S[0]]['img']
size = np.where(area < 32 ** 2, 0, np.where(area < 96 ** 2, 1, 2))
out['n_size'] = np.bincount(size).tolist()
out['recall_size'] = {t: [float((oc[t]['o'][size == s] == 0).mean()) for s in range(3)] for t in preds}
out['outcomes'] = {t: {'correct': int((o['o'] == 0).sum()), 'fp': int(o['fp'].sum())} for t, o in oc.items()}
out['mcn'] = {}
for s_, c_ in zip(S, C):
    out['mcn'][f'{s_}|{c_}'] = {k: mcnemar_all(oc[s_]['o'] == 0, oc[c_]['o'] == 0, img, sel) for k, sel in
                                [('all', np.ones(len(size), bool)), ('small', size == 0), ('medium', size == 1), ('large', size == 2)]}
    print(s_, {k: (v['n01'], v['n10'], round(v['p_durk'], 4), round(v['d_recall'], 4)) for k, v in out['mcn'][f'{s_}|{c_}'].items()}, flush=True)
json.dump(out, open(f'{OUT}/p1_vis.json', 'w'), indent=1, default=float)
print(json.dumps(out['map']))
