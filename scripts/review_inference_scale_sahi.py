import os,json,glob,sys,time,io,contextlib,csv
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from huggingface_hub import snapshot_download
D='/content/drive/MyDrive/litter_paper'; E=D+'/data/eval'; OUT=E+'/review_r1'; os.makedirs(OUT,exist_ok=True)
gt=json.load(open(E+'/floatwaste_indo.json')); idof={im['file_name']:im['id'] for im in gt['images']}
root=snapshot_download(repo_id='OliviaWuYJ/sc-floatwaste',repo_type='dataset',allow_patterns=['images/Indonesia/*'])
files=sorted(glob.glob(root+'/images/Indonesia/*')); files=[f for f in files if os.path.basename(f) in idof]
print('@@IMAGES',len(files),flush=True)
def find_w(m):
    c=sorted(glob.glob(D+'/runs/stage2/*/weights/best.pt')); r=[p for p in c if m in p and 'plastopol' in p]
    return r[0] if r else None
W={m:find_w(m) for m in ['yolov8s','yolo26s','rtdetr-l']}; print('@@WEIGHTS',W,flush=True)
def ev(preds):
    with contextlib.redirect_stdout(io.StringIO()):
        g=COCO(); g.dataset=json.loads(json.dumps(gt)); g.createIndex(); d=g.loadRes(preds)
        e=COCOeval(g,d,'bbox'); e.evaluate(); e.accumulate(); e.summarize()
    return [round(float(x),4) for x in e.stats[:6]]
def recall(preds,thr=0.25):
    from collections import defaultdict
    by=defaultdict(list)
    for p in preds:
        if p['score']>=thr: by[p['image_id']].append(p)
    ga=defaultdict(list)
    for a in gt['annotations']: ga[a['image_id']].append(a)
    hit=0
    for im,A in ga.items():
        B=np.array([a['bbox'] for a in A],float); used=np.zeros(len(A),bool)
        for p in sorted(by.get(im,[]),key=lambda p:-p['score']):
            b=p['bbox']; x1=np.maximum(b[0],B[:,0]);y1=np.maximum(b[1],B[:,1]);x2=np.minimum(b[0]+b[2],B[:,0]+B[:,2]);y2=np.minimum(b[1]+b[3],B[:,1]+B[:,3])
            i=np.clip(x2-x1,0,None)*np.clip(y2-y1,0,None); i=i/(b[2]*b[3]+B[:,2]*B[:,3]-i+1e-9); i[used]=-1; k=int(i.argmax())
            if i[k]>=0.5: used[k]=True; hit+=1
    return round(hit/len(gt['annotations']),4)
def run_ul(m,sz):
    from ultralytics import YOLO,RTDETR
    mod=(RTDETR if m=='rtdetr-l' else YOLO)(W[m]); P=[]
    for i in range(0,len(files),8):
        for r in mod.predict(files[i:i+8],imgsz=sz,conf=0.001,iou=0.7,max_det=300,half=True,verbose=False):
            iid=idof[os.path.basename(r.path)]; b=r.boxes.xyxy.cpu().numpy(); s=r.boxes.conf.cpu().numpy()
            for k in range(len(s)): P.append(dict(image_id=iid,category_id=1,bbox=[float(b[k,0]),float(b[k,1]),float(b[k,2]-b[k,0]),float(b[k,3]-b[k,1])],score=float(s[k])))
    return P
def run_sahi(m):
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
    mod=AutoDetectionModel.from_pretrained(model_type='ultralytics',model_path=W[m],confidence_threshold=0.001,device='cuda:0'); P=[]
    for n,f in enumerate(files):
        res=get_sliced_prediction(f,mod,slice_height=640,slice_width=640,overlap_height_ratio=0.2,overlap_width_ratio=0.2,verbose=0)
        L=sorted(res.object_prediction_list,key=lambda o:-o.score.value)[:300]; iid=idof[os.path.basename(f)]
        for o in L:
            b=o.bbox.to_xyxy(); P.append(dict(image_id=iid,category_id=1,bbox=[b[0],b[1],b[2]-b[0],b[3]-b[1]],score=float(o.score.value)))
        if n%100==0: print('@@SAHIPROG',n,round(time.time()-t0),flush=True)
    return P
t0=time.time(); rows=[]
def fin(tag,P):
    st=ev(P); rc=recall(P); json.dump(P,open(f'{OUT}/preds_{tag}.json','w'))
    rows.append([tag]+st+[rc]); print('@@RES',tag,'AP',st[0],'AP50',st[1],'APs',st[3],'APm',st[4],'APl',st[5],'recall0.25',rc,round(time.time()-t0),flush=True)
    csv.writer(open(OUT+'/inference_scale_test.csv','w')).writerows([['tag','AP','AP50','AP75','APs','APm','APl','recall25']]+rows)
fin('yolo26s_P_s0_640',run_ul('yolo26s',640))
for m in ['yolo26s','rtdetr-l','yolov8s']:
    for sz in (1280,):
        fin(f'{m}_P_s0_{sz}',run_ul(m,sz))
fin('yolo26s_P_s0_sahi640',run_sahi('yolo26s'))
print('@@DONE',round(time.time()-t0),flush=True)
