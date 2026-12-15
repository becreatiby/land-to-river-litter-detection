"""Per-site river AP for the 18 main land-trained runs (3 models x {TACO, TACO+PlastOPol} x 3 seeds).

The pooled river AP is dominated by one site (citarik5 holds 78% of the boxes), so each run is
also scored per site and as the unweighted mean over the 9 sites, on the same 859 frames used
by the water baseline (3 frames without a site in their name are left out).

Intervals use the same two-level bootstrap as the paper: clips are resampled with replacement
within each site (stratified, so every site is present) and seeds are resampled with replacement;
the same clip and seed draws are used for every configuration, so differences are paired.
AP is re-accumulated from per-image COCOeval match tables with the 101-point interpolation of
COCOeval.accumulate; the result is checked against COCOeval before bootstrapping.

Outputs (data/eval/water_baseline/):
  main_runs_per_site.csv   AP50:95 per run, per site, site mean and pooled (point estimates)
  main_runs_summary.csv    3-seed means with 95% intervals, and paired differences
"""
import os, re, io, json, contextlib
import numpy as np, pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

B = int(os.environ.get('B', 1000))
R = os.environ.get('R', '/content/drive/MyDrive/litter_paper')
EV = R + '/data/eval'
OUTD = EV + '/water_baseline'
GTJ = os.environ.get('GTJ', f'{EV}/floatwaste_indo.json')
MODELS = ['yolov8s', 'yolo26s', 'rtdetr-l']
DATA = ['taco', 'plastopol']
SEEDS = [0, 1, 2]


def pred_file(m, data, seed, ds='floatwaste_indo'):
    if seed == 0:
        return f'{EV}/preds_{m}_{ds}.json' if data == 'taco' else f'{EV}/preds_{m}_taco_plastopol_{ds}.json'
    return (f'{EV}/preds_{m}_tacoonly_seed{seed}_{ds}.json' if data == 'taco'
            else f'{EV}/preds_{m}_plastopol_seed{seed}_{ds}.json')


J = json.load(open(GTJ))
for a in J['annotations']:
    a['area'] = a['bbox'][2] * a['bbox'][3]
    a['iscrowd'] = 0
GTP = '/tmp/gt_main_site.json'
json.dump(J, open(GTP, 'w'))
with contextlib.redirect_stdout(io.StringIO()):
    GT = COCO(GTP)
IMGS = sorted(GT.getImgIds())
NAME = {i: GT.imgs[i]['file_name'] for i in IMGS}
KNOWN = [i for i in IMGS if '_2024' in NAME[i]]
SITE = {i: NAME[i].split('_2024')[0] for i in KNOWN}
CLIP = {i: re.sub(r'frame_[0-9]+.*$', '', NAME[i]) for i in KNOWN}
SITES = sorted(set(SITE.values()))
CLIPS = {s: sorted({CLIP[i] for i in KNOWN if SITE[i] == s}) for s in SITES}
ALLCLIPS = [c for s in SITES for c in CLIPS[s]]
print(len(KNOWN), 'frames,', len(SITES), 'sites,', len(ALLCLIPS), 'clips', flush=True)
T, RECS = 10, np.linspace(0.0, 1.00, 101)


def coco_ap(dt, ids):
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(GT, dt, 'bbox'); ev.params.imgIds = list(ids)
        ev.evaluate(); ev.accumulate(); ev.summarize()
    return ev.stats[0]


def blocks_for(dt):
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(GT, dt, 'bbox'); ev.params.imgIds = KNOWN
        ev.evaluate()
    md = ev.params.maxDets[-1]
    tab = {}
    for e in ev.evalImgs:
        if e is None or e['aRng'] != ev.params.areaRng[0] or e['maxDet'] != md:
            continue
        m = np.asarray(e['dtMatches'][:, :md]) > 0
        ig = np.asarray(e['dtIgnore'][:, :md]).astype(bool)
        tab[e['image_id']] = (np.asarray(e['dtScores'][:md], float), m & ~ig, ~m & ~ig,
                              int(np.sum(np.asarray(e['gtIgnore']) == 0)))
    out = {}
    for c in ALLCLIPS:
        ims = [i for i in KNOWN if CLIP[i] == c and i in tab]
        if ims:
            out[c] = (np.concatenate([tab[i][0] for i in ims]),
                      np.concatenate([tab[i][1] for i in ims], axis=1),
                      np.concatenate([tab[i][2] for i in ims], axis=1), sum(tab[i][3] for i in ims))
        else:
            out[c] = (np.zeros(0), np.zeros((T, 0), bool), np.zeros((T, 0), bool), 0)
    return out


def ap_from(bl):
    ng = sum(b[3] for b in bl)
    if ng == 0:
        return np.nan
    sc = np.concatenate([b[0] for b in bl])
    o = np.argsort(-sc, kind='mergesort')
    tps = np.cumsum(np.concatenate([b[1] for b in bl], axis=1)[:, o], axis=1, dtype=float)
    fps = np.cumsum(np.concatenate([b[2] for b in bl], axis=1)[:, o], axis=1, dtype=float)
    nd = tps.shape[1]
    if nd == 0:
        return 0.0
    q = np.zeros((T, len(RECS)))
    for t in range(T):
        rc = tps[t] / ng
        pr = np.maximum.accumulate((tps[t] / (fps[t] + tps[t] + np.spacing(1)))[::-1])[::-1]
        k = np.searchsorted(rc, RECS, side='left'); ok = k < nd
        q[t, ok] = pr[k[ok]]
    return q.mean()


def scores(bl, draw):
    """draw: site -> list of clips. Returns array [pooled, site_mean, site_1..site_9]."""
    site = [ap_from([bl[c] for c in draw[s]]) for s in SITES]
    pooled = ap_from([bl[c] for s in SITES for c in draw[s]])
    return np.array([pooled, np.nanmean(site)] + site)


COLS = ['pooled', 'site_mean'] + [s.replace('bandung_', '') for s in SITES]
RUNS = [(m, d, sd) for m in MODELS for d in DATA for sd in SEEDS]
BLK, rows = {}, []
full = {s: CLIPS[s] for s in SITES}
for k, (m, d, sd) in enumerate(RUNS):
    with contextlib.redirect_stdout(io.StringIO()):
        dt = GT.loadRes(pred_file(m, d, sd))
    BLK[(m, d, sd)] = blocks_for(dt)
    pt = scores(BLK[(m, d, sd)], full)
    ref = coco_ap(dt, KNOWN)
    assert abs(pt[0] - ref) < 2e-3, (m, d, sd, pt[0], ref)
    if k == 0:  # per-site check on one run
        for j, s in enumerate(SITES):
            r = coco_ap(dt, [i for i in KNOWN if SITE[i] == s])
            assert abs(pt[2 + j] - r) < 2e-3, (s, pt[2 + j], r)
    rows.append(dict(model=m, data=d, seed=sd, **dict(zip(COLS, pt))))
    print(f'run {m} {d} s{sd}: pooled {pt[0]:.4f} site-mean {pt[1]:.4f}', flush=True)
runs = pd.DataFrame(rows)
runs.round(4).to_csv(f'{OUTD}/main_runs_per_site.csv', index=False)

CONF = [(m, d) for m in MODELS for d in DATA]
rng = np.random.default_rng(0)
SD = rng.integers(0, 3, size=(B, 3))
boot = {c: np.zeros((B, len(COLS))) for c in CONF}
for b in range(B):
    draw = {s: [CLIPS[s][k] for k in rng.integers(0, len(CLIPS[s]), len(CLIPS[s]))] for s in SITES}
    cache = {}
    for (m, d) in CONF:
        vals = []
        for sd in SD[b]:
            key = (m, d, int(sd))
            if key not in cache:
                cache[key] = scores(BLK[key], draw)
            vals.append(cache[key])
        boot[(m, d)][b] = np.mean(vals, axis=0)
    if (b + 1) % 100 == 0:
        print('replicate', b + 1, flush=True)

est = {c: runs[(runs.model == c[0]) & (runs.data == c[1])][COLS].mean().values for c in CONF}
out = []
for c in CONF:
    lo, hi = np.nanpercentile(boot[c], [2.5, 97.5], axis=0)
    for j, col in enumerate(COLS):
        out.append(dict(quantity=f'{c[0]}_{c[1]}', scope=col, estimate=est[c][j], lo=lo[j], hi=hi[j]))
PAIRS = [(('yolo26s', 'plastopol'), ('rtdetr-l', 'plastopol')),
         (('yolo26s', 'plastopol'), ('yolov8s', 'plastopol')),
         (('rtdetr-l', 'plastopol'), ('yolov8s', 'plastopol'))] + \
        [((m, 'plastopol'), (m, 'taco')) for m in MODELS]
for a, c in PAIRS:
    x = boot[a] - boot[c]
    lo, hi = np.nanpercentile(x, [2.5, 97.5], axis=0)
    for j, col in enumerate(COLS):
        out.append(dict(quantity=f'{a[0]}_{a[1]} - {c[0]}_{c[1]}', scope=col,
                        estimate=est[a][j] - est[c][j], lo=lo[j], hi=hi[j],
                        share_gt0=float(np.mean(x[:, j] > 0))))
df = pd.DataFrame(out).round(4)
df.insert(0, 'n_boot', B)
df.to_csv(f'{OUTD}/main_runs_summary.csv', index=False)
print('MAIN PER-SITE DONE', flush=True)
