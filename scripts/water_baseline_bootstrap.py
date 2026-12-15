"""Paired cluster bootstrap for the water baseline (land vs water-only vs finetune).

Frames from the same video clip are correlated, so clips are resampled, not frames.
Resampling is stratified by site: in every replicate each of the 9 sites keeps its own
number of clips, drawn with replacement from that site's clips. The same replicate is
applied to all three variants (paired), so differences between variants get their own
intervals.

COCO matching is run once with pycocotools; each replicate only re-accumulates the
per-image match tables, using the same 101-point interpolation as COCOeval.accumulate.
Before bootstrapping, the re-accumulated AP on the original frames is checked against
COCOeval's own number for every variant and every site.

Outputs (in data/eval/water_baseline/):
  bootstrap_summary.csv  point estimate and 95% percentile interval per quantity
"""
import os, re, io, json, contextlib, sys
import numpy as np, pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

B = int(os.environ.get('B', 2000))
SEED = 0
R = os.environ.get('R', '/content/drive/MyDrive/litter_paper')
EV = R + '/data/eval'
OUTD = EV + '/water_baseline'
GTJ = os.environ.get('GTJ', f'{EV}/floatwaste_indo.json')
PRED = {
    'land': f'{OUTD}/preds_land_reference.json',
    'wateronly': f'{OUTD}/preds_wateronly_loso_pooled.json',
    'finetune': f'{OUTD}/preds_finetune_loso_pooled.json',
}

# ---------------------------------------------------------------- ground truth
J = json.load(open(GTJ))
for a in J['annotations']:
    a['area'] = a['bbox'][2] * a['bbox'][3]
    a['iscrowd'] = 0
GTP = '/tmp/gt_boot.json'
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
print(len(KNOWN), 'frames,', len(SITES), 'sites,', sum(map(len, CLIPS.values())), 'clips', flush=True)

T = 10
RECS = np.linspace(0.0, 1.00, 101)


def coco_stats(dt, ids):
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(GT, dt, 'bbox'); ev.params.imgIds = list(ids)
        ev.evaluate(); ev.accumulate(); ev.summarize()
    return ev.stats[0], ev.stats[1]


def per_image_tables(dt):
    """COCOeval.evaluate once on all known frames; keep area='all', maxDet=100 records."""
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(GT, dt, 'bbox'); ev.params.imgIds = KNOWN
        ev.evaluate()
    md = ev.params.maxDets[-1]
    tab = {}
    for e in ev.evalImgs:
        if e is None or e['aRng'] != ev.params.areaRng[0] or e['maxDet'] != md:
            continue
        s = np.asarray(e['dtScores'][:md], float)
        m = np.asarray(e['dtMatches'][:, :md]) > 0
        ig = np.asarray(e['dtIgnore'][:, :md]).astype(bool)
        tab[e['image_id']] = (s, m & ~ig, ~m & ~ig, int(np.sum(np.asarray(e['gtIgnore']) == 0)))
    return tab


def clip_blocks(tab):
    """Concatenate the per-image tables of each clip once (images in id order)."""
    out = {}
    for s in SITES:
        for c in CLIPS[s]:
            ims = [i for i in KNOWN if CLIP[i] == c and i in tab]
            if ims:
                sc = np.concatenate([tab[i][0] for i in ims])
                tp = np.concatenate([tab[i][1] for i in ims], axis=1)
                fp = np.concatenate([tab[i][2] for i in ims], axis=1)
                ng = sum(tab[i][3] for i in ims)
            else:
                sc, tp, fp, ng = np.zeros(0), np.zeros((T, 0), bool), np.zeros((T, 0), bool), 0
            out[c] = (sc, tp, fp, ng)
    return out


def ap_from(blocks):
    """Same arithmetic as COCOeval.accumulate + summarize for one category, area all."""
    ng = sum(b[3] for b in blocks)
    if ng == 0:
        return np.nan, np.nan
    sc = np.concatenate([b[0] for b in blocks])
    o = np.argsort(-sc, kind='mergesort')
    tp = np.concatenate([b[1] for b in blocks], axis=1)[:, o]
    fp = np.concatenate([b[2] for b in blocks], axis=1)[:, o]
    tps = np.cumsum(tp, axis=1, dtype=float)
    fps = np.cumsum(fp, axis=1, dtype=float)
    q = np.zeros((T, len(RECS)))
    for t in range(T):
        nd = tps.shape[1]
        if nd == 0:
            continue
        rc = tps[t] / ng
        pr = tps[t] / (fps[t] + tps[t] + np.spacing(1))
        pr = np.maximum.accumulate(pr[::-1])[::-1]
        k = np.searchsorted(rc, RECS, side='left')
        ok = k < nd
        q[t, ok] = pr[k[ok]]
    return q.mean(), q[0].mean()


# ------------------------------------------------- check against COCOeval itself
BLK, POINT = {}, {}
for v, p in PRED.items():
    with contextlib.redirect_stdout(io.StringIO()):
        dt = GT.loadRes(p)
    tab = per_image_tables(dt)
    BLK[v] = clip_blocks(tab)
    for scope, ids in [('pooled', KNOWN)] + [(s, [i for i in KNOWN if SITE[i] == s]) for s in SITES]:
        ref = coco_stats(dt, ids)
        cl = CLIPS[scope] if scope != 'pooled' else [c for s in SITES for c in CLIPS[s]]
        mine = ap_from([BLK[v][c] for c in cl])
        POINT[(v, scope)] = mine
        assert abs(mine[0] - ref[0]) < 2e-3 and abs(mine[1] - ref[1]) < 2e-3, (v, scope, mine, ref)
    print(f'check ok {v}: pooled AP {POINT[(v, "pooled")][0]:.4f}', flush=True)

V = list(PRED)


def stats_for(draw):
    """draw: dict site -> list of clips. Returns {(variant, quantity): (AP, AP50)}."""
    out = {}
    for v in V:
        site_ap = {s: ap_from([BLK[v][c] for c in draw[s]]) for s in SITES}
        out[(v, 'pooled')] = ap_from([BLK[v][c] for s in SITES for c in draw[s]])
        out[(v, 'site_mean')] = tuple(np.nanmean([site_ap[s][j] for s in SITES]) for j in (0, 1))
        for s in SITES:
            out[(v, s)] = site_ap[s]
    return out


orig = stats_for({s: CLIPS[s] for s in SITES})
rng = np.random.default_rng(SEED)
reps = []
for b in range(B):
    draw = {s: [CLIPS[s][k] for k in rng.integers(0, len(CLIPS[s]), len(CLIPS[s]))] for s in SITES}
    reps.append(stats_for(draw))
    if (b + 1) % 200 == 0:
        print('replicate', b + 1, flush=True)

QUANT = ['pooled', 'site_mean'] + SITES
PAIRS = [('wateronly', 'land'), ('finetune', 'land'), ('finetune', 'wateronly')]
rows = []
for j, met in [(0, 'AP50_95'), (1, 'AP50')]:
    for qn in QUANT:
        for v in V:
            x = np.array([r[(v, qn)][j] for r in reps])
            lo, hi = np.nanpercentile(x, [2.5, 97.5])
            rows.append(dict(metric=met, scope=qn, quantity=v, estimate=orig[(v, qn)][j], lo=lo, hi=hi))
        for a, c in PAIRS:
            x = np.array([r[(a, qn)][j] - r[(c, qn)][j] for r in reps])
            lo, hi = np.nanpercentile(x, [2.5, 97.5])
            rows.append(dict(metric=met, scope=qn, quantity=f'{a}-{c}',
                             estimate=orig[(a, qn)][j] - orig[(c, qn)][j], lo=lo, hi=hi,
                             share_gt0=float(np.mean(x > 0))))
df = pd.DataFrame(rows).round(4)
df.insert(0, 'n_boot', B)
df.to_csv(f'{OUTD}/bootstrap_summary.csv', index=False)
pd.set_option('display.width', 200)
show = df[(df.metric == 'AP50_95')][['scope', 'quantity', 'estimate', 'lo', 'hi']]
print(show.to_string(index=False), flush=True)
print('BOOTSTRAP DONE', flush=True)
