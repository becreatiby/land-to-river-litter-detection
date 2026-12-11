import json, io, contextlib, re, collections
import numpy as np, pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
E = '/content/drive/MyDrive/litter_paper/data/eval'
out = []
# 1) AP50 of seeds 1-2 (seed 0 is in cross_surface_results.csv)
S = pd.read_csv(E + '/seed_results.csv')
S = S[S.subset.isin(['taco_all', 'floatwaste_indo'])]
out.append('#AP50 ' + ' '.join(f"{r.model.replace('_seed','.s').replace('plastopol','P').replace('tacoonly','T')}:{r.subset[:2]}:{r.AP50:.4f}" for r in S.itertuples()))
# 2) lenient scene subsets (sensitivity analysis)
j = json.load(open(E + '/taco_test.json'))
for a in j['annotations']:
    a['area'] = a['bbox'][2] * a['bbox'][3]; a['iscrowd'] = 0
json.dump(j, open('/tmp/gt_taco_v4.json', 'w'))
with contextlib.redirect_stdout(io.StringIO()):
    G = COCO('/tmp/gt_taco_v4.json')
fn = {i: m['file_name'] for i, m in G.imgs.items()}
cr = pd.read_csv(E + '/stats_v2/clip_check_road.csv'); cs = pd.read_csv(E + '/stats_v2/clip_check_shore.csv')
SUBS = {'rdL': set(cr[~cr.idx.isin([12])].file), 'shL': set(cs[~cs.idx.isin([9, 16, 17, 18, 28, 29])].file)}
IDS = {k: [i for i in G.imgs if fn[i] in v] for k, v in SUBS.items()}
nb = {k: sum(len(G.getAnnIds(imgIds=[i])) for i in v) for k, v in IDS.items()}
out.append('#LEN ' + ' '.join(f'{k}:{len(v)}img:{nb[k]}box' for k, v in IDS.items()))
def pf(m, d, s):
    if s == 0: return f'{E}/preds_{m}_taco_test.json' if d == 'T' else f'{E}/preds_{m}_taco_plastopol_taco_test.json'
    return f'{E}/preds_{m}_tacoonly_seed{s}_taco_test.json' if d == 'T' else f'{E}/preds_{m}_plastopol_seed{s}_taco_test.json'
for m in ('yolov8s', 'yolo26s', 'rtdetr-l'):
    for d in ('T', 'P'):
        vals = []
        for s in (0, 1, 2):
            with contextlib.redirect_stdout(io.StringIO()):
                dt = G.loadRes(pf(m, d, s))
                for k in ('rdL', 'shL'):
                    ev = COCOeval(G, dt, 'bbox'); ev.params.imgIds = IDS[k]; ev.evaluate(); ev.accumulate(); ev.summarize()
                    vals.append(f'{k}{s}:{ev.stats[0]:.4f}')
        out.append(f'#L {m}{d} ' + ' '.join(vals))
# 3) is FloatWaste-Indonesia clustered (same scene / sequence)?
F = json.load(open(E + '/floatwaste_indo.json'))
im = F['images']; keys = sorted(im[0].keys())
names = [x['file_name'] for x in im]
pref = collections.Counter(re.sub(r'[0-9]+(\.[A-Za-z]+)?$', '', n) for n in names)
out.append('#FW keys=' + ','.join(keys) + ' n=' + str(len(names)) + ' uniqprefix=' + str(len(pref)) + ' top=' + ';'.join(f'{k}:{v}' for k, v in pref.most_common(6)))
out.append('#FWnames ' + ';'.join(names[:5] + names[400:403] + names[-3:]))
sizes = collections.Counter((x['width'], x['height']) for x in im)
out.append('#FWsizes ' + ';'.join(f'{w}x{h}:{c}' for (w, h), c in sizes.most_common(5)))
print('@@V4' + '|'.join(out) + '@@V4END')
