import os
"""Paper 1 (DIOR): seed x image bootstrap, clustered McNemar, RM-ANOVA/Friedman, size and class analyses."""
import sys, json, pickle, numpy as np, pandas as pd, pingouin as pg
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from config import DATA, OUT, weights

ds = 'dior'; NCL = 20
M = {'B': [f'dior__stage1__baseline_s{i}' for i in range(3)],
     'P2C': [f'dior__stage1__p2_s{i}' for i in range(3)],
     'C': [f'dior__stage2__control_s{i}' for i in range(3)],
     'S': [f'dior__stage2__p2s_s{i}' for i in range(3)],
     'S16': ['dior__stage2__p2s_b16_s0']}
LAB = {'B': 'YOLOv11n', 'P2C': 'YOLOv11n-P2', 'C': 'YOLOv11n-control', 'S': 'P2S-YOLO', 'S16': 'P2S-YOLO b16'}
ids, gt, wh, fn = load_gt(ds)
G = gt_counts(ids, gt, NCL)
out = {'n_img': len(ids), 'n_obj': int(G.sum())}
eng, apc, preds = {}, {}, {}
for k, tags in M.items():
    for t in tags:
        preds[t] = load_pred(t)
        eng[t] = APEngine(build_dets(ids, gt, preds[t]), G)
        apc[t] = eng[t].ap()
        print(t, maps(apc[t]), flush=True)
out['map_run'] = {t: maps(apc[t]) for t in apc}

# seed SD of the baseline (repeated CPU evaluation) as proxy for the single-seed control
bm = np.array([maps(apc[t]) for t in M['B']])
sd_proxy = bm.std(0, ddof=1)
out['sd_proxy'] = sd_proxy.tolist()

# ---------- two-level bootstrap (seed x image) ----------
rng = np.random.default_rng(0)
B = 1000; n = len(ids)
keys = ['B', 'P2C', 'C', 'S']
boot = {k: np.zeros((B, 2)) for k in keys}
boot_img = {t: np.zeros((B, 2)) for t in ['dior__stage1__baseline_s0', 'dior__stage1__p2_s0', 'dior__stage2__control_s0', 'dior__stage2__p2s_s0']}
for b in range(B):
    w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
    cache = {}
    for t in boot_img:
        cache[t] = maps(eng[t].ap(w)); boot_img[t][b] = cache[t]
    for k in keys:
        t = M[k][rng.integers(len(M[k]))]
        v = np.array(cache[t] if t in cache else maps(eng[t].ap(w)))
        if len(M[k]) == 1:
            v = v + rng.normal(0, sd_proxy)
        boot[k][b] = v
    if b % 100 == 0:
        print('boot', b, flush=True)
ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
pt = {k: np.mean([maps(apc[t]) for t in M[k]], 0) for k in M}
out['point'] = {k: pt[k].tolist() for k in M}
out['boot2'] = {k: {'ci50': ci(boot[k][:, 0]), 'ci': ci(boot[k][:, 1])} for k in keys}
out['boot2_diff'] = {}
for a, c in [('S', 'C'), ('S', 'B'), ('C', 'B'), ('P2C', 'B'), ('S', 'P2C')]:
    d = boot[a] - boot[c]
    out['boot2_diff'][f'{a}-{c}'] = {'d50': float(pt[a][0] - pt[c][0]), 'ci50': ci(d[:, 0]), 'p50': float((d[:, 0] <= 0).mean()),
                                     'd': float(pt[a][1] - pt[c][1]), 'ci': ci(d[:, 1]), 'p': float((d[:, 1] <= 0).mean())}
out['boot_img_diff'] = {}
for a, c in [('dior__stage2__p2s_s0', 'dior__stage2__control_s0'), ('dior__stage1__p2_s0', 'dior__stage1__baseline_s0')]:
    d = boot_img[a] - boot_img[c]
    out['boot_img_diff'][f'{a}-{c}'] = {'d50': float(maps(apc[a])[0] - maps(apc[c])[0]), 'ci50': ci(d[:, 0]),
                                        'd': float(maps(apc[a])[1] - maps(apc[c])[1]), 'ci': ci(d[:, 1]), 'p': float((d[:, 1] <= 0).mean())}
np.save(f'{OUT}/p1_boot.npy', np.stack([boot[k] for k in keys]))

# ---------- object outcomes ----------
oc = {t: object_outcomes(ids, gt, preds[t], 0.25) for t in preds}
area = oc[M['S'][0]]['area']; img = oc[M['S'][0]]['img']
size = np.where(area < 32 ** 2, 0, np.where(area < 96 ** 2, 1, 2))
out['n_size'] = np.bincount(size).tolist()
out['outcomes'] = {t: {'correct': int((o['o'] == 0).sum()), 'wrong': int((o['o'] == 1).sum()), 'missed': int((o['o'] == 2).sum()),
                       'fp': int(o['fp'].sum()), 'fp_bg': int(o['fp_bg'].sum()), 'fp_loc': int(o['fp_loc'].sum()),
                       'recall_size': [float((o['o'][size == s] == 0).mean()) for s in range(3)]} for t, o in oc.items()}
out['mcn'] = {}
pairs = [(M['S'][i], M['C'][i]) for i in range(3)] + [(M['P2C'][i], M['B'][i]) for i in range(3)] + [(M['S16'][0], M['C'][0])]
for a, c in pairs:
    res = {}
    for s, sel in [('all', np.ones(len(size), bool)), ('small', size == 0), ('medium', size == 1), ('large', size == 2)]:
        res[s] = mcnemar_all(oc[a]['o'] == 0, oc[c]['o'] == 0, img, sel)
    out['mcn'][f'{a}|{c}'] = res
    print(a, c, res['all']['n01'], res['all']['n10'], res['all']['p_durk'], res['small']['p_durk'], res['all']['icc'], flush=True)


# ---------- sensitivity of the object-level test to the operating point ----------
out['sens'] = {}
rng_f = np.random.default_rng(0); fold = rng_f.integers(0, 2, len(ids)); grid = np.round(np.arange(0.05, 0.551, 0.05), 3)
def xfit(t):
    res = {tau: object_outcomes(ids, gt, preds[t], tau) for tau in grid}
    f1 = np.array([[2 * r['tp'][fold == f].sum() / (2 * r['tp'][fold == f].sum() + r['fp'][fold == f].sum() + r['fn'][fold == f].sum()) for r in res.values()] for f in range(2)])
    th = [grid[f1[1].argmax()], grid[f1[0].argmax()]]
    r0, r1 = res[th[0]], res[th[1]]
    return np.where(fold[r0['img']] == 0, r0['o'], r1['o']), [float(x) for x in th]
for i in range(3):
    a, c = M['S'][i], M['C'][i]
    r = {}
    for tau in [0.15, 0.35]:
        oa = object_outcomes(ids, gt, preds[a], tau)['o']; oc_ = object_outcomes(ids, gt, preds[c], tau)['o']
        r[f'tau{tau}'] = {g: mcnemar_all(oa == 0, oc_ == 0, img, sel) for g, sel in [('all', np.ones(len(size), bool)), ('small', size == 0)]}
    xa, tha = xfit(a); xc, thc = xfit(c)
    r['xfit'] = {g: mcnemar_all(xa == 0, xc == 0, img, sel) for g, sel in [('all', np.ones(len(size), bool)), ('small', size == 0)]}
    r['thr'] = [tha, thc]
    out['sens'][f'{a}|{c}'] = r
    print('sens', i, {k: (round(v['all']['p_durk'], 4), round(v['small']['p_durk'], 4)) for k, v in r.items() if k != 'thr'}, r['thr'], flush=True)
# ---------- blocked designs: per-class AP (seed means) and per-image F1 (seed means) ----------
def f1img(t):
    o = oc[t]; return 2 * o['tp'] / np.maximum(2 * o['tp'] + o['fp'] + o['fn'], 1)
F1 = {k: np.mean([f1img(t) for t in M[k]], 0) for k in keys}
CAP50 = {k: np.mean([apc[t][:, 0] for t in M[k]], 0) for k in keys}
CAP = {k: np.mean([apc[t].mean(1) for t in M[k]], 0) for k in keys}


def rm(df_wide, name):
    df = df_wide.reset_index().melt(id_vars='index', var_name='model', value_name='y')
    a = pg.rm_anova(data=df, dv='y', within='model', subject='index', correction=True, detailed=True)
    fr = pg.friedman(data=df, dv='y', within='model', subject='index')
    post = pg.pairwise_tests(data=df, dv='y', within='model', subject='index', parametric=True, padjust='holm')
    postw = pg.pairwise_tests(data=df, dv='y', within='model', subject='index', parametric=False, padjust='holm')
    r = a.iloc[0]
    ss = a['SS']
    pcol = [c for c in a.columns if 'GG' in c and 'corr' in c]
    res = {'n': len(df_wide), 'F': float(r['F']), 'df1': int(r['DF']), 'df2': int(a.iloc[1]['DF']), 'eps': float(r.get('eps', np.nan)),
           'p_gg': float(r[pcol[0]]) if pcol else float('nan'), 'np2': float(ss.iloc[0] / (ss.iloc[0] + ss.iloc[1])),
           'Q': float(fr['Q'].iloc[0]), 'p_fr': float(fr.filter(like='p').iloc[0, -1]), 'W': float(fr['W'].iloc[0]),
           'means': df_wide.mean().to_dict(), 'post_t': post.to_dict('records'), 'post_w': postw.to_dict('records')}
    out.setdefault('anova', {})[name] = res
    print(name, res['F'], res['p_gg'], res['Q'], res['p_fr'], res['W'], flush=True)


lab = lambda d: pd.DataFrame({LAB[k]: v * 100 for k, v in d.items()})
rm(lab(CAP50), 'AP50'); rm(lab(CAP), 'AP'); rm(lab(F1), 'F1')
img_small = np.array([(((gt[i][1][:, 2] - gt[i][1][:, 0]) * (gt[i][1][:, 3] - gt[i][1][:, 1])) < 1024).any() for i in ids])
rm(lab({k: v[img_small] for k, v in F1.items()}), 'F1_small')
out['n_img_small'] = int(img_small.sum())

# ---------- class level ----------
med = []
for c in range(NCL):
    a = np.concatenate([np.sqrt(((gt[i][1][:, 2] - gt[i][1][:, 0]) * (gt[i][1][:, 3] - gt[i][1][:, 1]))[gt[i][0] == c]) for i in ids])
    med.append(float(np.median(a)))
out['cls_med_side'] = med
out['cap50'] = {k: v.tolist() for k, v in CAP50.items()}
out['cap'] = {k: v.tolist() for k, v in CAP.items()}
out['seed_sd_cap50'] = np.std([apc[t][:, 0] for t in M['B']], 0, ddof=1).tolist()
out['seed_sd_cap'] = np.std([apc[t].mean(1) for t in M['B']], 0, ddof=1).tolist()
out['seed_sd_cap50_S'] = np.std([apc[t][:, 0] for t in M['S']], 0, ddof=1).tolist()
for a, c in [('S', 'C'), ('P2C', 'B')]:
    g = (CAP[a] - CAP[c]) * 100
    r = stats.spearmanr(g, med)
    out[f'spear_{a}-{c}'] = [float(r.statistic), float(r.pvalue)]
json.dump(out, open(f'{OUT}/p1_stats.json', 'w'), indent=1, default=float)
pickle.dump({'size': size, 'img': img, 'oc': {t: v['o'] for t, v in oc.items()}, 'F1': F1, 'img_small': img_small},
            open(f'{OUT}/p1_obj.pkl', 'wb'))
print('done')
