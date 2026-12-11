import os, json, io, contextlib, glob, platform, time
import numpy as np, pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
R = '/content/drive/MyDrive/litter_paper'; EV = R + '/data/eval'; E = '/content/eval'; OUTD = EV + '/stats_v3'
os.makedirs(OUTD, exist_ok=True)
B = 1000
MODELS = ['yolov8s', 'yolo26s', 'rtdetr-l']
def pred_file(m, data, seed, ds):
    if seed == 0:
        return f'{EV}/preds_{m}_{ds}.json' if data == 'taco' else f'{EV}/preds_{m}_taco_plastopol_{ds}.json'
    return f'{EV}/preds_{m}_tacoonly_seed{seed}_{ds}.json' if data == 'taco' else f'{EV}/preds_{m}_plastopol_seed{seed}_{ds}.json'
CONF = [(m, d) for m in MODELS for d in ('taco', 'plastopol')]
tt = pd.read_csv(R + '/data/taco_scene_tags.csv'); tt = tt[tt['split'] == 'test']
road = set(tt[(tt.scene == 'road') & (tt.p_road >= 0.7)].file); shore = set(tt[(tt.scene == 'water') & (tt.p_water >= 0.7)].file)
def gtfix(ds):
    j = json.load(open(f'{E}/{ds}/{ds}.json'))
    for a in j['annotations']:
        a['area'] = a['bbox'][2] * a['bbox'][3]; a['iscrowd'] = 0
    p = f'/content/gt_{ds}.json'; json.dump(j, open(p, 'w'))
    with contextlib.redirect_stdout(io.StringIO()):
        g = COCO(p)
    return g
GT = {ds: gtfix(ds) for ds in ['taco_test', 'floatwaste_indo']}
IMG = {ds: sorted(GT[ds].getImgIds()) for ds in GT}
# manual verification of the CLIP subsets (contact sheets in stats_v2): indices judged correct
cr = pd.read_csv(EV + '/stats_v2/clip_check_road.csv'); cs = pd.read_csv(EV + '/stats_v2/clip_check_shore.csv')
road_ver = set(cr[~cr.idx.isin([5, 6, 12])].file)
shore_ver = set(cs[cs.idx.isin([1, 2, 3, 8, 10, 11, 12, 13, 14, 15, 21, 26, 27, 30, 31, 32])].file)
print('verified', len(road_ver), len(shore_ver), flush=True)
SUB = {'taco_all': ('taco_test', lambda f: True), 'taco_road': ('taco_test', lambda f: f in road),
       'taco_shore': ('taco_test', lambda f: f in shore), 'floatwaste_indo': ('floatwaste_indo', lambda f: True),
       'taco_road_ver': ('taco_test', lambda f: f in road_ver), 'taco_shore_ver': ('taco_test', lambda f: f in shore_ver)}
MASK = {s: np.array([fn(GT[ds].imgs[i]['file_name']) for i in IMG[ds]]) for s, (ds, fn) in SUB.items()}
NGT = {ds: np.array([len(GT[ds].getAnnIds(imgIds=[i])) for i in IMG[ds]]) for ds in GT}
REC = np.linspace(0, 1, 101)
class Fast:
    # per-image COCO matches -> AP for any image weighting (bootstrap counts), identical to COCOeval.accumulate
    def __init__(self, ev, aidx):
        I = len(ev.params.imgIds); T = len(ev.params.iouThrs); md = ev.params.maxDets[-1]
        sc, tp, fp, im = [], [], [], []; self.ngt = np.zeros(I)
        for i in range(I):
            e = ev.evalImgs[aidx * I + i]
            if e is None: continue
            s = np.array(e['dtScores'][:md]); dm = np.array(e['dtMatches'])[:, :md]; di = np.array(e['dtIgnore'])[:, :md]
            self.ngt[i] = np.sum(np.array(e['gtIgnore']) == 0)
            if len(s) == 0: continue
            sc.append(s); tp.append((dm != 0) & ~di); fp.append((dm == 0) & ~di); im.append(np.full(len(s), i))
        if sc:
            sc = np.concatenate(sc); o = np.argsort(-sc, kind='mergesort')
            self.tp = np.concatenate(tp, 1)[:, o].astype(float); self.fp = np.concatenate(fp, 1)[:, o].astype(float); self.im = np.concatenate(im)[o]
        else:
            self.tp = self.fp = np.zeros((T, 0)); self.im = np.zeros(0, int)
    def ap(self, w):
        npig = np.sum(w * self.ngt)
        if npig == 0: return np.nan
        wd = w[self.im]
        tpc = np.cumsum(self.tp * wd, 1); fpc = np.cumsum(self.fp * wd, 1)
        rc = tpc / npig; pr = tpc / (tpc + fpc + np.spacing(1))
        pr = np.maximum.accumulate(pr[:, ::-1], 1)[:, ::-1]
        out = []
        for t in range(rc.shape[0]):
            ii = np.searchsorted(rc[t], REC, side='left'); q = np.zeros(len(REC)); ok = ii < rc.shape[1]; q[ok] = pr[t][ii[ok]]; out.append(q.mean())
        return float(np.mean(out))
def coco(ds, pf, img_ids):
    with contextlib.redirect_stdout(io.StringIO()):
        dt = GT[ds].loadRes(pf); ev = COCOeval(GT[ds], dt, 'bbox'); ev.params.imgIds = img_ids; ev.evaluate(); ev.accumulate(); ev.summarize()
    assert len(ev.params.catIds) == 1, ev.params.catIds
    return ev
# --- bootstrap index draws (shared across all models and seeds)
rng = np.random.default_rng(0)
W = {}
for s in SUB:
    ds = SUB[s][0]; pos = np.where(MASK[s])[0]; n = len(pos)
    draws = rng.integers(0, n, size=(B, n)); Wm = np.zeros((B, len(IMG[ds])))
    for b in range(B): np.add.at(Wm[b], pos[draws[b]], 1)
    W[s] = Wm
# density strata on FloatWaste (boxes per image)
ng = NGT['floatwaste_indo']; q1, q2 = np.quantile(ng, [1 / 3, 2 / 3])
STRATA = {'fw_low': ng <= q1, 'fw_mid': (ng > q1) & (ng <= q2), 'fw_high': ng > q2}
for k, msk in STRATA.items():
    pos = np.where(msk)[0]; n = len(pos); draws = rng.integers(0, n, size=(B, n)); Wm = np.zeros((B, len(ng)))
    for b in range(B): np.add.at(Wm[b], pos[draws[b]], 1)
    W[k] = Wm; MASK[k] = msk; SUB[k] = ('floatwaste_indo', None)
print('density cut points', q1, q2, {k: (int(v.sum()), int(ng[v].sum())) for k, v in STRATA.items()}, flush=True)
AREA = {'all': 0, 'small': 1, 'medium': 2, 'large': 3}
point, boot, check = [], {}, []
for (m, d) in CONF:
    for seed in (0, 1, 2):
        for ds in GT:
            pf = pred_file(m, d, seed, ds)
            if not os.path.exists(pf): continue
            ev = coco(ds, pf, IMG[ds])
            F = {a: Fast(ev, ai) for a, ai in AREA.items()}
            full = F['all'].ap(np.ones(len(IMG[ds])))
            check.append(dict(model=m, data=d, seed=seed, ds=ds, fast=full, coco=ev.stats[0]))
            for s in [k for k in SUB if SUB[k][0] == ds]:
                msk = MASK[s].astype(float)
                areas = ['all', 'small', 'medium', 'large'] if s in ('taco_all', 'floatwaste_indo') else ['all']
                for a in areas:
                    point.append(dict(model=m, data=d, seed=seed, subset=s, area=a, AP=F[a].ap(msk)))
                    if a in ('all', 'large'):
                        boot[(m, d, seed, s, a)] = np.array([F[a].ap(W[s][b]) for b in range(B)])
            print('done', m, d, seed, ds, round(full, 4), round(ev.stats[0], 4), flush=True)
pd.DataFrame(check).to_csv(OUTD + '/fast_vs_coco.csv', index=False)
P = pd.DataFrame(point); P.to_csv(OUTD + '/point_estimates.csv', index=False)
np.savez_compressed(OUTD + '/boot_vectors.npz', **{'|'.join(map(str, k)): v for k, v in boot.items()})
def ci(v): v = v[~np.isnan(v)]; return np.percentile(v, 2.5), np.percentile(v, 97.5)
# 1) seed-0 intervals (B=1000)
rows = []
for (m, d, seed, s, a), v in boot.items():
    if seed != 0: continue
    pt = P[(P.model == m) & (P.data == d) & (P.seed == 0) & (P.subset == s) & (P.area == a)].AP.iloc[0]
    lo, hi = ci(v); rows.append(dict(model=m, data=d, subset=s, area=a, AP=pt, lo=lo, hi=hi))
pd.DataFrame(rows).to_csv(OUTD + '/seed0_ci.csv', index=False)
# 2) seed-0 paired differences
PAIRS = [((m, 'plastopol'), (m, 'taco')) for m in MODELS] + [(('yolo26s', 'plastopol'), ('rtdetr-l', 'plastopol')), (('yolo26s', 'plastopol'), ('yolov8s', 'plastopol')), (('rtdetr-l', 'plastopol'), ('yolov8s', 'plastopol'))]
rows = []
for A, Bm in PAIRS:
    for s in SUB:
        ka, kb = (*A, 0, s, 'all'), (*Bm, 0, s, 'all')
        if ka in boot and kb in boot:
            dv = boot[ka] - boot[kb]
            pa = P[(P.model == A[0]) & (P.data == A[1]) & (P.seed == 0) & (P.subset == s) & (P.area == 'all')].AP.iloc[0]
            pb = P[(P.model == Bm[0]) & (P.data == Bm[1]) & (P.seed == 0) & (P.subset == s) & (P.area == 'all')].AP.iloc[0]
            lo, hi = ci(dv); rows.append(dict(A='_'.join(A), B='_'.join(Bm), subset=s, diff=pa - pb, lo=lo, hi=hi, frac_pos=np.nanmean(dv > 0)))
pd.DataFrame(rows).to_csv(OUTD + '/seed0_paired.csv', index=False)
# 3) hierarchical bootstrap over seeds and images (configs with 3 seeds)
rng2 = np.random.default_rng(1)
SEEDDRAW = rng2.integers(0, 3, size=(B, 3))
def hier(m, d, s, a='all'):
    ks = [(m, d, sd, s, a) for sd in (0, 1, 2)]
    if not all(k in boot for k in ks): return None, None
    M = np.stack([boot[k] for k in ks])  # 3 x B
    pts = [P[(P.model == m) & (P.data == d) & (P.seed == sd) & (P.subset == s) & (P.area == a)].AP.iloc[0] for sd in (0, 1, 2)]
    hv = np.array([M[SEEDDRAW[b], b].mean() for b in range(B)])
    return np.array(pts), hv
rows = []; HV = {}
for (m, d) in CONF:
    for s in SUB:
        for a in ('all', 'large'):
            pts, hv = hier(m, d, s, a)
            if pts is None: continue
            HV[(m, d, s, a)] = hv; lo, hi = ci(hv)
            rows.append(dict(model=m, data=d, subset=s, area=a, s0=pts[0], s1=pts[1], s2=pts[2], mean=pts.mean(), sd=pts.std(ddof=1), lo=lo, hi=hi))
pd.DataFrame(rows).to_csv(OUTD + '/seedmean_hier.csv', index=False)
rows = []
for A, Bm in PAIRS:
    for s in SUB:
        ka, kb = (*A, s, 'all'), (*Bm, s, 'all')
        if ka in HV and kb in HV:
            dv = HV[ka] - HV[kb]
            ma = P[(P.model == A[0]) & (P.data == A[1]) & (P.subset == s) & (P.area == 'all')].AP.mean()
            mb = P[(P.model == Bm[0]) & (P.data == Bm[1]) & (P.subset == s) & (P.area == 'all')].AP.mean()
            per = [P[(P.model == A[0]) & (P.data == A[1]) & (P.seed == sd) & (P.subset == s) & (P.area == 'all')].AP.iloc[0] - P[(P.model == Bm[0]) & (P.data == Bm[1]) & (P.seed == sd) & (P.subset == s) & (P.area == 'all')].AP.iloc[0] for sd in (0, 1, 2)]
            lo, hi = ci(dv); rows.append(dict(A='_'.join(A), B='_'.join(Bm), subset=s, diff=ma - mb, lo=lo, hi=hi, frac_pos=np.nanmean(dv > 0), d0=per[0], d1=per[1], d2=per[2]))
pd.DataFrame(rows).to_csv(OUTD + '/seedmean_paired_hier.csv', index=False)
print('STATS DONE', flush=True)
