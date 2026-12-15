"""Leave-one-site-out 'trained on water' baseline on FloatWaste-Indonesia.

Two variants of YOLO26s, seed 0, 40 epochs, identical folds:
  wateronly - started from the COCO-pretrained yolo26s.pt, like the land runs
  finetune  - started from the TACO+PlastOPol seed-0 checkpoint

Sites and clips are derived from the file name exactly as in stats_v5.py, so the
folds match the clip/site grouping used by the bootstrap. Each fold trains on 8
sites and predicts on the 9th, so every one of the 862 frames gets a prediction
from a model that never saw its site. The pooled out-of-fold predictions are
scored on the same image set as the land-trained runs, which makes the two
numbers directly comparable.

No model selection is performed: validation during training is switched off and
the last epoch's weights are used. The land-trained runs selected best.pt on the
TACO validation split, which is independent of the river frames; here no such
independent split exists, so a fixed budget is used instead.
"""
import os, re, io, json, glob, time, gc, contextlib, traceback
import numpy as np, pandas as pd, torch
from ultralytics import YOLO
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

assert torch.cuda.is_available(), 'NO GPU'
print(torch.cuda.get_device_name(0), flush=True)

R = '/content/drive/MyDrive/litter_paper'
EV = R + '/data/eval'
E = '/content/eval/floatwaste_indo'
GTJ = f'{EV}/floatwaste_indo.json'
PROJ = R + '/runs/water_loso'
OUTD = EV + '/water_baseline'
WORK = '/content/water'
EPOCHS, SEED, IMGSZ, BATCH = 40, 0, 640, 16
os.makedirs(OUTD, exist_ok=True)

# ---------------------------------------------------------------- ground truth
J = json.load(open(GTJ))
for a in J['annotations']:
    a['area'] = a['bbox'][2] * a['bbox'][3]
    a['iscrowd'] = 0
GTP = '/content/gt_floatwaste_indo.json'
json.dump(J, open(GTP, 'w'))
with contextlib.redirect_stdout(io.StringIO()):
    GT = COCO(GTP)

IMGS = sorted(GT.getImgIds())
NAME = {i: GT.imgs[i]['file_name'] for i in IMGS}
SITE = {i: NAME[i].split('_2024')[0] for i in IMGS}
CLIP = {i: re.sub(r'frame_[0-9]+.*$', '', NAME[i]) for i in IMGS}
# Frames whose file name carries no site/date (e.g. img_0017.jpg) cannot be assigned to a site.
# They are kept out of every fold, both training and testing, so they cannot leak into the
# fold of the site they actually come from. Pooled scores are on the remaining frames, and the
# land model is re-scored on exactly the same frames for a like-for-like comparison.
UNK = [i for i in IMGS if '_2024' not in NAME[i]]
KNOWN = [i for i in IMGS if i not in set(UNK)]
print('frames without a site in their name (excluded):', [NAME[i] for i in UNK], flush=True)
assert len(UNK) <= 5, 'more unassignable frames than expected'
SITES = sorted({SITE[i] for i in KNOWN})
BY_SITE = {s: [i for i in KNOWN if SITE[i] == s] for s in SITES}
print(len(IMGS), 'frames', len(set(CLIP.values())), 'clips;', len(KNOWN), 'frames in', len(SITES), 'sites', flush=True)
for s in SITES:
    print(f'  {s}: {len(BY_SITE[s])} frames, '
          f'{len({CLIP[i] for i in BY_SITE[s]})} clips, '
          f'{sum(len(GT.getAnnIds(imgIds=[i])) for i in BY_SITE[s])} boxes', flush=True)
assert len(SITES) == 9, f'expected 9 sites, found {len(SITES)}: {SITES}'
assert min(len(v) for v in BY_SITE.values()) >= 20, 'a site is too small for its own fold'

ANN = {i: GT.getAnnIds(imgIds=[i]) for i in IMGS}


# ------------------------------------------------- land checkpoint for finetune
def find_land_ckpt():
    """Locate the YOLO26s TACO+PlastOPol seed-0 40-epoch weights.

    Verified against the training arguments stored inside each checkpoint (ckpt['train_args']),
    not args.yaml, because args.yaml in runs/stage2 was overwritten by a later seed-1 run while
    the weights themselves were restored to the seed-0 revision. Backup copies are ignored.
    Returns one entry per matching run, preferring best.pt (the file used for the main results).
    """
    hits = {}
    for w in sorted(glob.glob(R + '/runs/*/*/weights/best.pt') + glob.glob(R + '/runs/*/*/weights/last.pt')):
        run = os.path.dirname(os.path.dirname(w))
        if 'backup' in run.lower() or run in hits:
            continue
        try:
            a = torch.load(w, map_location='cpu', weights_only=False).get('train_args', {}) or {}
        except Exception as e:
            print('   cannot read', w, type(e).__name__, flush=True); continue
        if ('yolo26s' in str(a.get('model')) and 'taco_plastopol' in str(a.get('data'))
                and str(a.get('seed')) == '0' and str(a.get('epochs')) == '40'):
            hits[run] = (w, run, a.get('data'), a.get('seed'), a.get('epochs'))
    return list(hits.values())


# ------------------------------------------------------------- dataset per fold
def write_fold(ids, out):
    """Write a YOLO-format split: image symlinks plus one label file per image."""
    os.makedirs(out + '/images', exist_ok=True)
    os.makedirs(out + '/labels', exist_ok=True)
    n = 0
    for i in ids:
        fn = NAME[i]
        src, dst = f'{E}/{fn}', f'{out}/images/{fn}'
        assert os.path.exists(src), src
        if not os.path.exists(dst):
            os.symlink(src, dst)
        W, H = GT.imgs[i]['width'], GT.imgs[i]['height']
        lines = []
        for a in GT.loadAnns(ANN[i]):
            x, y, w, h = a['bbox']
            if w < 2 or h < 2:
                continue
            lines.append(f'0 {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}\n')
        open(f'{out}/labels/{os.path.splitext(fn)[0]}.txt', 'w').writelines(lines)
        n += 1
    return n


def fold_yaml(k, train_ids):
    d = f'{WORK}/fold{k}'
    write_fold(train_ids, d + '/train')
    y = f'{d}/data.yaml'
    open(y, 'w').write(f'path: {d}\ntrain: train/images\nval: train/images\nnames:\n  0: litter\n')
    return y


# ----------------------------------------------------------------- train / eval
def predict(weights, ids, tag):
    """Predict on the held-out site; returns COCO-format detections."""
    m = YOLO(weights)
    fid = {NAME[i]: i for i in ids}
    files = [f'{E}/{NAME[i]}' for i in ids]
    out = []
    for r in m.predict(source=files, conf=0.001, iou=0.7, imgsz=IMGSZ, max_det=300,
                       half=True, batch=16, device=0, verbose=False, stream=True):
        iid = fid.get(os.path.basename(r.path))
        if iid is None:
            continue
        for b in r.boxes:
            x, y, w, h = b.xywh[0].cpu().numpy().tolist()
            out.append({'image_id': iid, 'category_id': 1,
                        'bbox': [round(x - w / 2, 2), round(y - h / 2, 2), round(w, 2), round(h, 2)],
                        'score': round(float(b.conf[0].cpu()), 5)})
    del m
    torch.cuda.empty_cache(); gc.collect()
    print(f'  {tag}: {len(out)} detections on {len(ids)} frames', flush=True)
    return out


def score(pred_path, ids):
    with contextlib.redirect_stdout(io.StringIO()):
        dt = GT.loadRes(pred_path)
        ev = COCOeval(GT, dt, 'bbox')
        ev.params.imgIds = list(ids)
        ev.evaluate(); ev.accumulate(); ev.summarize()
    s = ev.stats
    return dict(AP=s[0], AP50=s[1], AP75=s[2], APs=s[3], APm=s[4], APl=s[5])


VARIANTS = {'wateronly': 'yolo26s.pt'}
hits = find_land_ckpt()
if len(hits) == 1:
    VARIANTS['finetune'] = hits[0][0]
    print('finetune starts from', hits[0][0], flush=True)
else:
    print(f'SKIPPING finetune: expected 1 matching land checkpoint, found {len(hits)}', flush=True)
    for h in hits:
        print('   candidate:', h, flush=True)

rows = []
# Land reference: the TACO+PlastOPol YOLO26s seed-0 model scored on the same frames.
if len(hits) == 1:
    try:
        lp = f'{OUTD}/preds_land_reference.json'
        if os.path.exists(lp):
            p = json.load(open(lp))
        else:
            p = predict(hits[0][0], IMGS, 'land reference')
            json.dump(p, open(lp, 'w'))
        rows.append(dict(variant='land_reference', scope='same_frames', frames=len(KNOWN), **score(lp, KNOWN)))
        rows.append(dict(variant='land_reference', scope='all_862_check', frames=len(IMGS), **score(lp, IMGS)))
        print(f'== land reference: AP50:95 {rows[-2]["AP"]:.4f} on {len(KNOWN)} frames, '
              f'{rows[-1]["AP"]:.4f} on all {len(IMGS)}', flush=True)
    except Exception:
        traceback.print_exc(); print('LAND REFERENCE FAILED', flush=True)
for var, w0 in VARIANTS.items():
    preds, per_site = [], []
    for k, s in enumerate(SITES):
        held = BY_SITE[s]
        train_ids = [i for i in KNOWN if SITE[i] != s]
        run = f'yolo26s_{var}_fold{k}'
        rd = f'{PROJ}/{run}'
        pf = f'{OUTD}/preds_{var}_fold{k}.json'
        t0 = time.time()
        try:
            if os.path.exists(pf):
                print(f'[{var} fold{k} {s}] already done', flush=True)
                p = json.load(open(pf))
            else:
                if not (os.path.exists(rd + '/weights/last.pt')
                        and os.path.exists(rd + '/results.csv')
                        and len(pd.read_csv(rd + '/results.csv')) >= EPOCHS):
                    y = fold_yaml(k, train_ids)
                    print(f'[{var} fold{k} {s}] training on {len(train_ids)} frames, '
                          f'holding out {len(held)}', flush=True)
                    m = YOLO(w0)
                    m.train(data=y, imgsz=IMGSZ, epochs=EPOCHS, seed=SEED, deterministic=True,
                            batch=BATCH, workers=2, patience=100, amp=True, val=False,
                            project=PROJ, name=run, exist_ok=True, plots=False, verbose=False)
                    assert str(m.trainer.save_dir) == rd, (m.trainer.save_dir, rd)
                    del m
                    torch.cuda.empty_cache(); gc.collect()
                p = predict(rd + '/weights/last.pt', held, f'{var} fold{k} {s}')
                json.dump(p, open(pf, 'w'))
            preds += p
            if p:
                json.dump(p, open('/content/_fold.json', 'w'))
                per_site.append(dict(variant=var, fold=k, site=s, frames=len(held),
                                     **score('/content/_fold.json', held)))
            print(f'[{var} fold{k} {s}] {round((time.time() - t0) / 60, 1)} min', flush=True)
        except Exception:
            traceback.print_exc()
            print(f'FOLD FAILED {var} {k} {s}', flush=True)

    if len(preds) and len(per_site) == len(SITES):
        allp = f'{OUTD}/preds_{var}_loso_pooled.json'
        json.dump(preds, open(allp, 'w'))
        r = dict(variant=var, scope='pooled_out_of_fold', frames=len(KNOWN), **score(allp, KNOWN))
        rows.append(r)
        pd.DataFrame(per_site).round(4).to_csv(f'{OUTD}/per_site_{var}.csv', index=False)
        ap = [x['AP'] for x in per_site]
        print(f'== {var}: pooled AP50:95 {r["AP"]:.4f}  AP50 {r["AP50"]:.4f}  '
              f'per-site AP {min(ap):.3f}-{max(ap):.3f}', flush=True)
    else:
        print(f'== {var}: incomplete ({len(per_site)}/{len(SITES)} folds), no pooled score', flush=True)

if rows:
    pd.DataFrame(rows).round(4).to_csv(f'{OUTD}/water_baseline_pooled.csv', index=False)
    print(pd.DataFrame(rows).round(4).to_string(), flush=True)
print('WATER BASELINE DONE', flush=True)
