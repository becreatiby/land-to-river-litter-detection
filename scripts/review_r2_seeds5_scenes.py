"""Review round 2: five-seed check of the decisive comparisons and final rater-verified scene subsets.

Part A  River (FloatWaste-Indonesia), models trained with TACO + PlastOPol, seeds 0-4.
        Pooled AP and unweighted site mean on the 859 frames with a known site; two-level bootstrap
        (clips resampled within each site, five seeds resampled with replacement), shared draws, so
        differences between models are paired.
Part B  TACO test split, final scene subsets agreed by two independent raters (road, shore), all 18
        main runs (3 models x 2 training sets x seeds 0-2) plus seeds 3-4 of the PlastOPol runs.
        Image bootstrap (TACO photographs are independent) x seed bootstrap, as in the paper.

Inputs on Drive: data/eval/{floatwaste_indo,taco_test}.json, prediction JSONs,
data/eval/review_r1/rater_key_PRIVATE.csv (id -> TACO file) and the final labels below.
Outputs: data/eval/review_r2/*.csv and a compact '@@R2' summary on stdout.
"""
import os, re, io, json, contextlib
import numpy as np, pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

B = int(os.environ.get('B', 1000))
R = os.environ.get('R', '/content/drive/MyDrive/litter_paper')
EV = R + '/data/eval'; OUTD = EV + '/review_r2'; os.makedirs(OUTD, exist_ok=True)
MODELS = ['yolov8s', 'yolo26s', 'rtdetr-l']
T, RECS = 10, np.linspace(0.0, 1.00, 101)
# final labels of the two raters (identical, rated independently), img_01..img_56
FINAL = ('road shore road neither neither road road road road neither neither shore road shore neither neither '
         'neither road neither neither road road road neither shore neither road road shore neither road neither '
         'neither neither shore road shore neither road road neither shore shore neither shore shore shore neither '
         'shore road road shore neither neither road road').split()
assert len(FINAL) == 56 and FINAL.count('road') == 21 and FINAL.count('shore') == 14, (len(FINAL), FINAL.count('road'), FINAL.count('shore'))


def pred_file(m, data, seed, ds):
    if seed == 0:
        return f'{EV}/preds_{m}_{ds}.json' if data == 'taco' else f'{EV}/preds_{m}_taco_plastopol_{ds}.json'
    return (f'{EV}/preds_{m}_tacoonly_seed{seed}_{ds}.json' if data == 'taco'
            else f'{EV}/preds_{m}_plastopol_seed{seed}_{ds}.json')


def load_gt(ds):
    J = json.load(open(f'{EV}/{ds}.json'))
    for a in J['annotations']:
        a['area'] = a['bbox'][2] * a['bbox'][3]; a['iscrowd'] = 0
    p = f'/tmp/gt_r2_{ds}.json'; json.dump(J, open(p, 'w'))
    with contextlib.redirect_stdout(io.StringIO()):
        return COCO(p)


def coco_ap(G, dt, ids):
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(G, dt, 'bbox'); ev.params.imgIds = list(ids); ev.evaluate(); ev.accumulate(); ev.summarize()
    return ev.stats[0]


def tables(G, dt, ids):
    """per-image (scores, tp, fp, n_gt) at area 'all', maxDet 100"""
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(G, dt, 'bbox'); ev.params.imgIds = list(ids); ev.evaluate()
    md = ev.params.maxDets[-1]; tab = {}
    for e in ev.evalImgs:
        if e is None or e['aRng'] != ev.params.areaRng[0] or e['maxDet'] != md:
            continue
        m = np.asarray(e['dtMatches'][:, :md]) > 0; ig = np.asarray(e['dtIgnore'][:, :md]).astype(bool)
        tab[e['image_id']] = (np.asarray(e['dtScores'][:md], float), m & ~ig, ~m & ~ig, int(np.sum(np.asarray(e['gtIgnore']) == 0)))
    empty = (np.zeros(0), np.zeros((T, 0), bool), np.zeros((T, 0), bool), 0)
    return {i: tab.get(i, empty) for i in ids}


def ap_from(bl):
    ng = sum(b[3] for b in bl)
    if ng == 0:
        return np.nan
    sc = np.concatenate([b[0] for b in bl]); o = np.argsort(-sc, kind='mergesort')
    tps = np.cumsum(np.concatenate([b[1] for b in bl], axis=1)[:, o], axis=1, dtype=float)
    fps = np.cumsum(np.concatenate([b[2] for b in bl], axis=1)[:, o], axis=1, dtype=float)
    nd = tps.shape[1]
    if nd == 0:
        return 0.0
    q = np.zeros((T, len(RECS)))
    for t in range(T):
        rc = tps[t] / ng; pr = np.maximum.accumulate((tps[t] / (fps[t] + tps[t] + np.spacing(1)))[::-1])[::-1]
        k = np.searchsorted(rc, RECS, side='left'); ok = k < nd; q[t, ok] = pr[k[ok]]
    return q.mean()


SUMMARY = []
# ---------------- Part A: river, five seeds ----------------
GW = load_gt('floatwaste_indo'); IW = sorted(GW.getImgIds()); NW = {i: GW.imgs[i]['file_name'] for i in IW}
KNOWN = [i for i in IW if '_2024' in NW[i]]
SITE = {i: NW[i].split('_2024')[0] for i in KNOWN}; CLIP = {i: re.sub(r'frame_[0-9]+.*$', '', NW[i]) for i in KNOWN}
SITES = sorted(set(SITE.values())); CLIPS = {s: sorted({CLIP[i] for i in KNOWN if SITE[i] == s}) for s in SITES}
print(len(KNOWN), 'frames', len(SITES), 'sites', sum(len(v) for v in CLIPS.values()), 'clips', flush=True)
SEEDS5 = [0, 1, 2, 3, 4]
BLK, rows = {}, []
for m in MODELS:
    for sd in SEEDS5:
        with contextlib.redirect_stdout(io.StringIO()):
            dt = GW.loadRes(pred_file(m, 'plastopol', sd, 'floatwaste_indo'))
        tab = tables(GW, dt, KNOWN)
        bl = {}
        for c in [c for s in SITES for c in CLIPS[s]]:
            ims = [i for i in KNOWN if CLIP[i] == c]
            bl[c] = (np.concatenate([tab[i][0] for i in ims]), np.concatenate([tab[i][1] for i in ims], 1),
                     np.concatenate([tab[i][2] for i in ims], 1), sum(tab[i][3] for i in ims))
        BLK[(m, sd)] = bl
        site = [ap_from([bl[c] for c in CLIPS[s]]) for s in SITES]
        pooled = ap_from([bl[c] for s in SITES for c in CLIPS[s]])
        ref = coco_ap(GW, dt, KNOWN); assert abs(pooled - ref) < 2e-3, (m, sd, pooled, ref)
        p862 = coco_ap(GW, dt, IW)
        rows.append(dict(model=m, seed=sd, pooled862=p862, pooled859=pooled, site_mean=np.nanmean(site)))
        print(f'A {m} s{sd} pooled862 {p862:.4f} pooled859 {pooled:.4f} sitemean {np.nanmean(site):.4f}', flush=True)
RA = pd.DataFrame(rows); RA.round(4).to_csv(f'{OUTD}/river_5seeds_runs.csv', index=False)
rng = np.random.default_rng(0); SDR = rng.integers(0, 5, size=(B, 5))
bootA = {m: np.zeros((B, 2)) for m in MODELS}
for b in range(B):
    draw = {s: [CLIPS[s][k] for k in rng.integers(0, len(CLIPS[s]), len(CLIPS[s]))] for s in SITES}
    cache = {}
    for m in MODELS:
        vals = []
        for sd in SDR[b]:
            key = (m, int(sd))
            if key not in cache:
                bl = BLK[key]; site = [ap_from([bl[c] for c in draw[s]]) for s in SITES]
                cache[key] = (ap_from([bl[c] for s in SITES for c in draw[s]]), np.nanmean(site))
            vals.append(cache[key])
        bootA[m][b] = np.mean(vals, axis=0)
    if (b + 1) % 200 == 0:
        print('A replicate', b + 1, flush=True)
out = []
est = {m: RA[RA.model == m][['pooled859', 'site_mean']].mean().values for m in MODELS}
sdv = {m: RA[RA.model == m][['pooled859', 'site_mean']].std(ddof=1).values for m in MODELS}
for m in MODELS:
    lo, hi = np.percentile(bootA[m], [2.5, 97.5], axis=0)
    for j, sc in enumerate(['pooled', 'site_mean']):
        out.append(dict(quantity=m, scope=sc, estimate=est[m][j], sd=sdv[m][j], lo=lo[j], hi=hi[j]))
        SUMMARY.append(f'A {m} {sc} {est[m][j]:.4f} sd{sdv[m][j]:.4f} [{lo[j]:.4f},{hi[j]:.4f}]')
for a, c in [('yolo26s', 'rtdetr-l'), ('yolo26s', 'yolov8s'), ('rtdetr-l', 'yolov8s')]:
    x = bootA[a] - bootA[c]; lo, hi = np.percentile(x, [2.5, 97.5], axis=0)
    num = ['pooled862', 'pooled859', 'site_mean']
    per = RA[RA.model == a].set_index('seed')[num] - RA[RA.model == c].set_index('seed')[num]
    for j, sc in enumerate(['pooled', 'site_mean']):
        col = 'pooled859' if sc == 'pooled' else 'site_mean'
        out.append(dict(quantity=f'{a} - {c}', scope=sc, estimate=est[a][j] - est[c][j], lo=lo[j], hi=hi[j],
                        share_gt0=float(np.mean(x[:, j] > 0)), per_seed=' '.join(f'{v:+.3f}' for v in per[col].values)))
        SUMMARY.append(f'AD {a}-{c} {sc} {est[a][j]-est[c][j]:+.4f} [{lo[j]:+.4f},{hi[j]:+.4f}] seeds {" ".join(f"{v:+.3f}" for v in per[col].values)}')
pd.DataFrame(out).round(4).to_csv(f'{OUTD}/river_5seeds_summary.csv', index=False)

# ---------------- Part B: final scene subsets on TACO test ----------------
GT = load_gt('taco_test'); IT = sorted(GT.getImgIds()); FN = {i: GT.imgs[i]['file_name'] for i in IT}
key = pd.read_csv(EV + '/review_r1/rater_key_PRIVATE.csv').sort_values('id').reset_index(drop=True)
assert list(key.id) == [f'img_{k:02d}' for k in range(1, 57)]
key['final'] = FINAL
def find(f):
    hits = [i for i in IT if FN[i] == f or FN[i].replace('/', '_') == f.replace('/', '_') or os.path.basename(FN[i]) == os.path.basename(f)]
    assert len(hits) == 1, (f, hits); return hits[0]
key['img'] = [find(f) for f in key.file]
SUBS = {'road_final': sorted([int(i) for i in key[key.final == 'road'].img]), 'shore_final': sorted([int(i) for i in key[key.final == 'shore'].img])}
NB = {s: sum(len(GT.getAnnIds(imgIds=[i])) for i in v) for s, v in SUBS.items()}
SUMMARY.append(f'B counts road {len(SUBS["road_final"])}img {NB["road_final"]}box shore {len(SUBS["shore_final"])}img {NB["shore_final"]}box')
key.drop(columns=['img']).to_csv(f'{OUTD}/scene_final_labels.csv', index=False)
RUNS = [(m, d, sd) for m in MODELS for d in ('taco', 'plastopol') for sd in (0, 1, 2)] + [(m, 'plastopol', sd) for m in MODELS for sd in (3, 4)]
TB, rows = {}, []
for (m, d, sd) in RUNS:
    with contextlib.redirect_stdout(io.StringIO()):
        dt = GT.loadRes(pred_file(m, d, sd, 'taco_test'))
    for s, ids in SUBS.items():
        tab = tables(GT, dt, ids); TB[(m, d, sd, s)] = tab
        pt = ap_from([tab[i] for i in ids]); ref = coco_ap(GT, dt, ids); assert abs(pt - ref) < 2e-3, (m, d, sd, s, pt, ref)
        rows.append(dict(model=m, data=d, seed=sd, subset=s, AP=pt))
RB = pd.DataFrame(rows); RB.round(4).to_csv(f'{OUTD}/scene_final_runs.csv', index=False)
rng = np.random.default_rng(0); SD3 = rng.integers(0, 3, size=(B, 3))
DRAW = {s: rng.integers(0, len(ids), size=(B, len(ids))) for s, ids in SUBS.items()}
CONF = [(m, d) for m in MODELS for d in ('taco', 'plastopol')]
bootB = {(c, s): np.zeros(B) for c in CONF for s in SUBS}
for b in range(B):
    for s, ids in SUBS.items():
        sel = [ids[k] for k in DRAW[s][b]]; cache = {}
        for c in CONF:
            v = []
            for sd in SD3[b]:
                k = (*c, int(sd))
                if k not in cache:
                    cache[k] = ap_from([TB[(*k, s)][i] for i in sel])
                v.append(cache[k])
            bootB[(c, s)][b] = np.mean(v)
out = []
for c in CONF:
    for s in SUBS:
        v = RB[(RB.model == c[0]) & (RB.data == c[1]) & (RB.seed <= 2) & (RB.subset == s)].AP.values
        lo, hi = np.nanpercentile(bootB[(c, s)], [2.5, 97.5])
        out.append(dict(quantity=f'{c[0]}_{c[1]}', subset=s, estimate=v.mean(), sd=v.std(ddof=1), lo=lo, hi=hi, per_seed=' '.join(f'{x:.3f}' for x in v)))
        SUMMARY.append(f'B {c[0]}_{c[1]} {s} {v.mean():.4f} [{lo:.4f},{hi:.4f}] seeds {" ".join(f"{x:.3f}" for x in v)}')
PAIRS = [((m, 'plastopol'), (m, 'taco')) for m in MODELS] + [(('yolo26s', 'plastopol'), ('rtdetr-l', 'plastopol')),
         (('yolo26s', 'plastopol'), ('yolov8s', 'plastopol')), (('rtdetr-l', 'plastopol'), ('yolov8s', 'plastopol'))]
for a, c in PAIRS:
    for s in SUBS:
        x = bootB[(a, s)] - bootB[(c, s)]; lo, hi = np.nanpercentile(x, [2.5, 97.5])
        ea = RB[(RB.model == a[0]) & (RB.data == a[1]) & (RB.seed <= 2) & (RB.subset == s)].AP.mean()
        ec = RB[(RB.model == c[0]) & (RB.data == c[1]) & (RB.seed <= 2) & (RB.subset == s)].AP.mean()
        out.append(dict(quantity=f'{a[0]}_{a[1]} - {c[0]}_{c[1]}', subset=s, estimate=ea - ec, lo=lo, hi=hi))
        SUMMARY.append(f'BD {a[0]}{a[1][0]}-{c[0]}{c[1][0]} {s} {ea-ec:+.4f} [{lo:+.4f},{hi:+.4f}]')
for m in MODELS:  # five-seed means on the scene subsets, PlastOPol only (point estimates)
    for s in SUBS:
        v = RB[(RB.model == m) & (RB.data == 'plastopol') & (RB.subset == s)].sort_values('seed').AP.values
        SUMMARY.append(f'B5 {m} {s} mean{v.mean():.4f} sd{v.std(ddof=1):.4f} seeds {" ".join(f"{x:.3f}" for x in v)}')
pd.DataFrame(out).round(4).to_csv(f'{OUTD}/scene_final_summary.csv', index=False)
open(f'{OUTD}/summary.txt', 'w').write('\n'.join(SUMMARY) + '\n')
print('@@R2'); print('\n'.join(SUMMARY)); print('@@R2END', flush=True)
