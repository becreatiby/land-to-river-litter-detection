import os, glob, time, platform
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
R = '/content/drive/MyDrive/litter_paper'; OUTD = R + '/data/eval/stats_v2'; os.makedirs(OUTD, exist_ok=True)
# 1) convergence of every run
rows = []
for rc in sorted(glob.glob(R + '/runs/stage1/*/results.csv') + glob.glob(R + '/runs/stage2/*/results.csv') + glob.glob(R + '/runs/seeds/*/results.csv')):
    d = pd.read_csv(rc); d.columns = [c.strip() for c in d.columns]
    col = [c for c in d.columns if 'mAP50-95' in c][0]; v = d[col].values
    rows.append(dict(run=rc.replace(R + '/runs/', '').replace('/results.csv', ''), epochs=len(v), last=v[-1], last5_mean=v[-5:].mean(), last5_range=v[-5:].max() - v[-5:].min(),
                     best=v.max(), best_epoch=int(v.argmax()) + 1, gain_last10=v[-1] - v[-11] if len(v) > 10 else np.nan))
pd.DataFrame(rows).round(4).to_csv(OUTD + '/convergence.csv', index=False)
print(pd.DataFrame(rows).round(3).to_string(), flush=True)
# 2) CPU latency (FP32, batch 1, 640 px)
from ultralytics import YOLO, RTDETR
cpu = [l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')][0]
img = sorted(glob.glob('/content/eval/taco_test/*.jpg') + glob.glob('/content/eval/taco_test/*.JPG'))[0]
rows = []
for name, cls in [('yolov8s', YOLO), ('yolo26s', YOLO), ('rtdetr-l', RTDETR)]:
    m = cls(f'{R}/runs/stage2/{name}_taco_plastopol/weights/best.pt'); ts = []
    for i in range(60):
        r = m.predict(img, imgsz=640, device='cpu', half=False, verbose=False)[0]
        if i >= 10: ts.append(r.speed['inference'])
    rows.append(dict(model=name, cpu=cpu, threads=os.cpu_count(), median_ms=float(np.median(ts)), p90_ms=float(np.percentile(ts, 90))))
    print(rows[-1], flush=True)
pd.DataFrame(rows).round(2).to_csv(OUTD + '/cpu_latency.csv', index=False)
# 3) contact sheets for manual check of CLIP subsets
tt = pd.read_csv(R + '/data/taco_scene_tags.csv'); tt = tt[tt['split'] == 'test']
for lab, q in [('road', (tt.scene == 'road') & (tt.p_road >= 0.7)), ('shore', (tt.scene == 'water') & (tt.p_water >= 0.7))]:
    fs = sorted(tt[q].file); n = len(fs); cols = 6; rws = (n + cols - 1) // cols; S = 300
    sheet = Image.new('RGB', (cols * S, rws * S), 'white'); dr = ImageDraw.Draw(sheet)
    for k, f in enumerate(fs):
        im = Image.open('/content/eval/taco_test/' + f).convert('RGB'); im.thumbnail((S - 6, S - 6))
        x, y = (k % cols) * S, (k // cols) * S; sheet.paste(im, (x + 3, y + 3))
        dr.rectangle([x + 3, y + 3, x + 40, y + 30], fill='yellow'); dr.text((x + 8, y + 8), str(k + 1), fill='black')
    sheet.save(f'{OUTD}/clip_check_{lab}.jpg', quality=88)
    pd.DataFrame({'idx': range(1, n + 1), 'file': fs}).to_csv(f'{OUTD}/clip_check_{lab}.csv', index=False)
    print('sheet', lab, n, flush=True)
print('MISC DONE', flush=True)
