import os, json, io, contextlib, glob, platform, time
import numpy as np, pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
R = '/content/drive/MyDrive/litter_paper'; EV = R + '/data/eval'; E = '/content/eval'; OUTD = EV + '/stats_v5'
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
    j = json.load(open(f'{EV}/{ds}.json'))
    for a in j['annotations']:
        a['area'] = a['bbox'][2] * a['bbox'][3]; a['iscrowd'] = 0
    p = f'/content/gt_{ds}.json'; json.dump(j, open(p, 'w'))
    with contextlib.redirect_stdout(io.StringIO()):
        g = COCO(p)
    return g
GT = {ds: gtfix(ds) for ds in ['taco_test', 'floatwaste_indo']}
IMG = {ds: sorted(GT[ds].getImgIds()) for ds in GT}
SUB = {'taco_all': ('taco_test', lambda f: True), 'taco_road': ('taco_test', lambda f: f in road),
       'taco_shore': ('taco_test', lambda f: f in shore), 'floatwaste_indo': ('floatwaste_indo', lambda f: True)}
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

import re
ds='floatwaste_indo'; imgs=IMG[ds]; names=[GT[ds].imgs[i]['file_name'] for i in imgs]
clip=np.array([re.sub(r'frame_[0-9]+.*$','',n) for n in names]); site=np.array([n.split('_2024')[0] for n in names])
uc=np.unique(clip); cidx={c:k for k,c in enumerate(uc)}; cl=np.array([cidx[c] for c in clip])
ng=NGT[ds]; STR={'fw':np.ones(len(imgs),bool),'lo':ng<=2,'mi':(ng>2)&(ng<=6),'hi':ng>6}
rng=np.random.default_rng(0); B=1000
W={}
for k,msk in STR.items():
    cs=np.unique(cl[msk]); Wm=np.zeros((B,len(imgs)))
    for b in range(B):
        d=rng.choice(cs,size=len(cs),replace=True); cnt=np.bincount(d,minlength=len(uc)); Wm[b]=cnt[cl]*msk
    W[k]=Wm
SD=np.random.default_rng(1).integers(0,3,size=(B,3))
AP={}; PT={}
for (m,d) in CONF:
    for sd in (0,1,2):
        ev=coco(ds,pred_file(m,d,sd,ds),imgs); F=Fast(ev,0)
        for k,msk in STR.items():
            PT[(m,d,sd,k)]=F.ap(msk.astype(float)); AP[(m,d,sd,k)]=np.array([F.ap(W[k][b]) for b in range(B)])
        print('done',m,d,sd,flush=True)
def hv(m,d,k):
    M=np.stack([AP[(m,d,s,k)] for s in (0,1,2)]); return np.array([M[SD[b],b].mean() for b in range(B)])
out=['#SITES '+' '.join(f'{a}:{(site==a).sum()}img:{len(np.unique(clip[site==a]))}clip' for a in np.unique(site)),'#NCLIP '+str(len(uc))]
for (m,d) in CONF:
    for k in STR:
        v=hv(m,d,k); out.append(f'H {m} {d} {k} {np.percentile(v,2.5):.4f} {np.percentile(v,97.5):.4f}')
PAIRS=[((m,'plastopol'),(m,'taco')) for m in MODELS]+[(('yolo26s','plastopol'),('rtdetr-l','plastopol')),(('yolo26s','plastopol'),('yolov8s','plastopol')),(('rtdetr-l','plastopol'),('yolov8s','plastopol'))]
for A,Bm in PAIRS:
    for k in STR:
        dv=hv(*A,k)-hv(*Bm,k); pt=np.mean([PT[(*A,s,k)] for s in (0,1,2)])-np.mean([PT[(*Bm,s,k)] for s in (0,1,2)])
        out.append(f'P {A[0]}{A[1][0]} {Bm[0]}{Bm[1][0]} {k} {pt:.4f} {np.percentile(dv,2.5):.4f} {np.percentile(dv,97.5):.4f}')
    dv0=AP[(*A,0,'fw')]-AP[(*Bm,0,'fw')]; out.append(f'S0 {A[0]}{A[1][0]} {Bm[0]}{Bm[1][0]} fw {np.percentile(dv0,2.5):.4f} {np.percentile(dv0,97.5):.4f}')
print('@@V5'+'|'.join(out)+'@@V5END')
