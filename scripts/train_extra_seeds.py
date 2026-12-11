import os, sys, json, time, gc, io, contextlib, traceback
import pandas as pd, torch
from ultralytics import YOLO, RTDETR
assert torch.cuda.is_available(), 'NO GPU'
print(torch.cuda.get_device_name(0), flush=True)
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
R = '/content/drive/MyDrive/litter_paper'; PROJ = R + '/runs/seeds'; EV = R + '/data/eval'; E = '/content/eval'
OUT = EV + '/seed_results.csv'
open('/content/data/taco.yaml', 'w').write('path: /content/data' + chr(10) + 'train: taco/train/images' + chr(10) + 'val: taco/val/images' + chr(10) + 'test: taco/test/images' + chr(10) + 'names:' + chr(10) + ' 0: litter' + chr(10))
YAMLS = {'tacoonly': '/content/data/taco.yaml', 'plastopol': '/content/data/taco_plastopol.yaml'}
# (name, weights, class, seed, data); run dir: tacoonly -> <name>_tacoonly_seed<n>; plastopol -> <name>_seed<n>
jobs = []
for name, w, cls, data in [('yolo26s', 'yolo26s.pt', YOLO, 'tacoonly'), ('rtdetr-l', 'rtdetr-l.pt', RTDETR, 'tacoonly'),
                           ('yolov8s', 'yolov8s.pt', YOLO, 'plastopol'), ('yolov8s', 'yolov8s.pt', YOLO, 'tacoonly')]:
    for seed in (1, 2):
        jobs.append((name, w, cls, seed, data))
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
ids = {'taco_all': ('taco_test', list(GT['taco_test'].imgs)),
       'taco_road': ('taco_test', [i for i, m in GT['taco_test'].imgs.items() if m['file_name'] in road]),
       'taco_shore': ('taco_test', [i for i, m in GT['taco_test'].imgs.items() if m['file_name'] in shore]),
       'floatwaste_indo': ('floatwaste_indo', list(GT['floatwaste_indo'].imgs))}
print({k: len(v[1]) for k, v in ids.items()}, flush=True)
def run_name(name, seed, data):
    return f'{name}_tacoonly_seed{seed}' if data == 'tacoonly' else f'{name}_seed{seed}'
def train(name, w, cls, seed, data):
    run = run_name(name, seed, data); rd = f'{PROJ}/{run}'; rc = rd + '/results.csv'
    if os.path.exists(rc) and os.path.exists(rd + '/weights/best.pt') and len(pd.read_csv(rc)) >= 40:
        print('already trained', run, flush=True); return rd
    m = cls(w); bs = 8 if (name == 'rtdetr-l' and data == 'plastopol') else 16
    while True:
        try:
            m.train(data=YAMLS[data], imgsz=640, epochs=40, seed=seed, deterministic=True, batch=bs, workers=2, patience=100, amp=True,
                    project=PROJ, name=run, exist_ok=True, plots=False, verbose=False); break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); bs //= 2; print('OOM -> batch', bs, flush=True)
            if bs < 4: raise
    print('SAVE_DIR', m.trainer.save_dir, 'expected', rd, 'batch', bs, flush=True)
    assert str(m.trainer.save_dir) == rd, 'save_dir mismatch'
    return rd
def evaluate(tag, wpath, cls):
    m = cls(wpath); rows = []
    for ds in GT:
        out = f'{EV}/preds_{tag}_{ds}.json'
        fid = {im['file_name']: im['id'] for im in json.load(open(f'{E}/{ds}/{ds}.json'))['images']}
        res = m.predict(source=f'{E}/{ds}', conf=0.001, iou=0.7, imgsz=640, max_det=300, half=True, batch=16, device=0, verbose=False, stream=True)
        preds = []
        for r in res:
            iid = fid.get(os.path.basename(r.path))
            if iid is None: continue
            for b in r.boxes:
                x, y, w, h = b.xywh[0].cpu().numpy().tolist()
                preds.append({'image_id': iid, 'category_id': 1, 'bbox': [round(x - w / 2, 2), round(y - h / 2, 2), round(w, 2), round(h, 2)], 'score': round(float(b.conf[0].cpu()), 5)})
        json.dump(preds, open(out, 'w'))
        print(tag, ds, len(preds), 'preds', flush=True)
    for sub, (ds, im_ids) in ids.items():
        pf = f'{EV}/preds_{tag}_{ds}.json'
        with contextlib.redirect_stdout(io.StringIO()):
            dt = GT[ds].loadRes(pf); ev = COCOeval(GT[ds], dt, 'bbox'); ev.params.imgIds = im_ids; ev.evaluate(); ev.accumulate(); ev.summarize()
        s = ev.stats
        rows.append(dict(model=tag, subset=sub, AP=s[0], AP50=s[1], APs=s[3], APm=s[4], APl=s[5]))
    return rows
allrows = pd.read_csv(OUT).to_dict('records') if os.path.exists(OUT) else []
for name, w, cls, seed, data in jobs:
    tag = f'{name}_{data}_seed{seed}'
    if any(r['model'] == tag for r in allrows):
        print('evaluated already', tag, flush=True); continue
    t0 = time.time()
    try:
        rd = train(name, w, cls, seed, data)
        print('TRAIN DONE', tag, round((time.time() - t0) / 60, 1), 'min', flush=True)
        allrows += evaluate(tag, rd + '/weights/best.pt', cls)
        pd.DataFrame(allrows).round(4).to_csv(OUT, index=False)
        print(pd.DataFrame(allrows).round(3).tail(4).to_string(), flush=True)
    except Exception:
        traceback.print_exc(); print('JOB FAILED', tag, flush=True)
    torch.cuda.empty_cache(); gc.collect()
print('ALL EXTRA JOBS FINISHED', flush=True)
