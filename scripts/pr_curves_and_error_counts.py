import json, io, contextlib, os, subprocess, urllib.request
import numpy as np, pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from PIL import Image, ImageDraw
E = '/content/drive/MyDrive/litter_paper/data/eval'; OUT = E + '/stats_v6'; os.makedirs(OUT, exist_ok=True)
def gt(ds):
    j = json.load(open(f'{E}/{ds}.json'))
    for a in j['annotations']:
        a['area'] = a['bbox'][2] * a['bbox'][3]; a['iscrowd'] = 0
    p = f'/tmp/gt6_{ds}.json'; json.dump(j, open(p, 'w'))
    with contextlib.redirect_stdout(io.StringIO()):
        return COCO(p)
G = {ds: gt(ds) for ds in ('taco_test', 'floatwaste_indo')}
def pf(m, d, s, ds):
    if s == 0: return f'{E}/preds_{m}_{ds}.json' if d == 'T' else f'{E}/preds_{m}_taco_plastopol_{ds}.json'
    return f'{E}/preds_{m}_tacoonly_seed{s}_{ds}.json' if d == 'T' else f'{E}/preds_{m}_plastopol_seed{s}_{ds}.json'
out = []
REC = np.linspace(0, 1, 101)
for m in ('yolov8s', 'yolo26s', 'rtdetr-l'):
    for ds in G:
        curves = []; counts = []
        for s in (0, 1, 2):
            with contextlib.redirect_stdout(io.StringIO()):
                dt = G[ds].loadRes(pf(m, 'P', s, ds)); ev = COCOeval(G[ds], dt, 'bbox'); ev.evaluate(); ev.accumulate()
            pr = ev.eval['precision'][0, :, 0, 0, -1]; curves.append(np.where(pr < 0, 0, pr))
            I = len(ev.params.imgIds); tp = fp = ng = 0
            for i in range(I):
                e = ev.evalImgs[i]
                if e is None: continue
                sc = np.array(e['dtScores']); dm = np.array(e['dtMatches'])[0]; di = np.array(e['dtIgnore'])[0]
                ng += int(np.sum(np.array(e['gtIgnore']) == 0))
                k = (sc >= 0.25) & ~di.astype(bool)
                tp += int(np.sum((dm != 0) & k)); fp += int(np.sum((dm == 0) & k))
            counts.append((tp, fp, ng - tp, ng))
        c = np.mean(curves, 0); n = np.mean(counts, 0)
        out.append(f'PR {m} {ds[:2]} ' + ' '.join(f'{v:.3f}' for v in c[::5]) + f' | TP {n[0]:.0f} FP {n[1]:.0f} FN {n[2]:.0f} GT {n[3]:.0f}')
# qualitative examples: YOLO26s + PlastOPol, seed 0, conf >= 0.25 (red); ground truth (green)
if not os.path.exists('/content/TACO'):
    subprocess.run('git clone -q https://github.com/pedropro/TACO /content/TACO', shell=True)
ta = json.load(open('/content/TACO/data/annotations.json')); url = {im['file_name']: im.get('flickr_url') for im in ta['images']}
tags = pd.read_csv(E.replace('/eval', '') + '/taco_scene_tags.csv'); cr = pd.read_csv(E + '/stats_v2/clip_check_road.csv'); cs = pd.read_csv(E + '/stats_v2/clip_check_shore.csv')
road = sorted(cr[~cr.idx.isin([5, 6, 12])].file); shore = sorted(cs[cs.idx.isin([1, 2, 3, 8, 10, 11, 12, 13, 14, 15, 21, 26, 27, 30, 31, 32])].file)
rng = np.random.default_rng(3)
pick_t = [road[int(rng.integers(len(road)))], shore[int(rng.integers(len(shore)))]]
fw = G['floatwaste_indo']; ng = {i: len(fw.getAnnIds(imgIds=[i])) for i in fw.imgs}
lo = [i for i, n in ng.items() if n <= 2]; hi = [i for i, n in ng.items() if n > 6]; mi = [i for i, n in ng.items() if 2 < n <= 6]
pick_w = [lo[int(rng.integers(len(lo)))], mi[int(rng.integers(len(mi)))], hi[int(rng.integers(len(hi)))]]
from huggingface_hub import hf_hub_download
def tile(gtc, ds, iid, path, label):
    im = Image.open(path).convert('RGB'); d = ImageDraw.Draw(im); W = im.width; lw = max(3, W // 300)
    for a in gtc.loadAnns(gtc.getAnnIds(imgIds=[iid])):
        x, y, w, h = a['bbox']; d.rectangle([x, y, x + w, y + h], outline=(0, 200, 0), width=lw)
    P = [p for p in json.load(open(pf('yolo26s', 'P', 0, ds))) if p['image_id'] == iid and p['score'] >= 0.25]
    for p in P:
        x, y, w, h = p['bbox']; d.rectangle([x, y, x + w, y + h], outline=(230, 30, 30), width=lw)
    im.thumbnail((900, 900)); return im, label
tiles = []
for k, f in enumerate(pick_t):
    iid = [i for i, m in G['taco_test'].imgs.items() if m['file_name'] == f][0]
    p = '/tmp/' + f; parts = f.split('_', 2); src = url.get(parts[0] + '_' + parts[1] + '/' + parts[2])
    urllib.request.urlretrieve(src, p)
    tiles.append(tile(G['taco_test'], 'taco_test', iid, p, ['TACO road', 'TACO shoreline'][k])); tiles[-1][0].save(OUT + f'/qual_{len(tiles)}.jpg', quality=92)
for k, iid in enumerate(pick_w):
    fn = fw.imgs[iid]['file_name']
    p = hf_hub_download('OliviaWuYJ/sc-floatwaste', 'images/Indonesia/' + fn, repo_type='dataset')
    tiles.append(tile(fw, 'floatwaste_indo', iid, p, ['Water, sparse', 'Water, medium', 'Water, dense'][k])); tiles[-1][0].save(OUT + f'/qual_{len(tiles)}.jpg', quality=92)
H = 360; row = []
for im, lab in tiles:
    r = H / im.height; im = im.resize((int(im.width * r), H)); row.append(im)
Wt = sum(i.width for i in row[:2]) + 10; Ww = sum(i.width for i in row[2:]) + 20
canvas = Image.new('RGB', (max(Wt, Ww), 2 * H + 10), 'white'); x = 0
for im in row[:2]: canvas.paste(im, (x, 0)); x += im.width + 10
x = 0
for im in row[2:]: canvas.paste(im, (x, H + 10)); x += im.width + 10
canvas.save(OUT + '/fig_qualitative.png')
out.append('QUAL taco ' + ';'.join(pick_t) + ' water ' + ';'.join(fw.imgs[i]['file_name'] for i in pick_w) + f' size {canvas.size[0]}x{canvas.size[1]}')
print('@@V6' + '|'.join(out) + '@@V6END')
