import os,json,glob,re,sys,csv,io,contextlib,collections,time
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
MODELS=['yolov8s','yolo26s','rtdetr-l']; IGN=('T_wood/timber','Other')
def pf(E,m,var,seed,ds):
    d='floatwaste_indo' if ds=='fw' else 'taco_test'
    if seed==0: return f'{E}/preds_{m}_{"taco_plastopol_" if var=="P" else ""}{d}.json'
    return f'{E}/preds_{m}_{"plastopol" if var=="P" else "tacoonly"}_seed{seed}_{d}.json'
def ev(gt,preds):
    with contextlib.redirect_stdout(io.StringIO()):
        g=COCO(); g.dataset=json.loads(json.dumps(gt)); g.createIndex()
        d=g.loadRes([dict(p,category_id=1) for p in preds])
        e=COCOeval(g,d,'bbox'); e.evaluate(); e.accumulate(); e.summarize()
    return [float(x) for x in e.stats[:6]]
def scale_pair(gt,preds):
    s={im['id']:640.0/max(im['width'],im['height']) for im in gt['images']}
    g2=dict(images=gt['images'],categories=gt['categories'],annotations=[dict(a,bbox=[v*s[a['image_id']] for v in a['bbox']],area=a['bbox'][2]*a['bbox'][3]*s[a['image_id']]**2) for a in gt['annotations']])
    p2=[dict(p,bbox=[v*s[p['image_id']] for v in p['bbox']]) for p in preds]
    return g2,p2
def size_dist(g2):
    a=np.array([x['area'] for x in g2['annotations']]); return [int((a<1024).sum()),int(((a>=1024)&(a<9216)).sum()),int((a>=9216).sum()),len(a)]
def iou1(b,B):
    x1=np.maximum(b[0],B[:,0]);y1=np.maximum(b[1],B[:,1]);x2=np.minimum(b[0]+b[2],B[:,0]+B[:,2]);y2=np.minimum(b[1]+b[3],B[:,1]+B[:,3])
    i=np.clip(x2-x1,0,None)*np.clip(y2-y1,0,None); return i/(b[2]*b[3]+B[:,2]*B[:,3]-i+1e-9)
def map_classes(gt,orig):
    # orig: basename -> list of (bbox, catname); returns ann id -> catname
    bn={im['id']:os.path.basename(im['file_name']) for im in gt['images']}; out={}; bad=0
    for a in gt['annotations']:
        L=orig.get(bn[a['image_id']],[])
        if not L: bad+=1; out[a['id']]='?'; continue
        B=np.array([x[0] for x in L],float); i=iou1(np.array(a['bbox'],float),B); k=int(i.argmax())
        if i[k]<0.9: bad+=1; out[a['id']]='?'
        else: out[a['id']]=L[k][1]
    return out,bad
def match_recall(gt,preds,thr=0.25):
    by=collections.defaultdict(list)
    for p in preds:
        if p['score']>=thr: by[p['image_id']].append(p)
    ga=collections.defaultdict(list)
    for a in gt['annotations']: ga[a['image_id']].append(a)
    hit=set()
    for im,A in ga.items():
        P=sorted(by.get(im,[]),key=lambda p:-p['score'])
        if not P: continue
        B=np.array([a['bbox'] for a in A],float); used=np.zeros(len(A),bool)
        for p in P:
            i=iou1(np.array(p['bbox'],float),B); i[used]=-1; k=int(i.argmax())
            if i[k]>=0.5: used[k]=True; hit.add(A[k]['id'])
    return hit
def load_orig(basenames):
    from huggingface_hub import snapshot_download
    p=snapshot_download(repo_id='OliviaWuYJ/sc-floatwaste',repo_type='dataset',allow_patterns=['annotations/*'])
    orig=collections.defaultdict(list)
    for f in sorted(glob.glob(p+'/annotations/*.json')):
        d=json.load(open(f)); nm={c['id']:c['name'] for c in d['categories']}; im={i['id']:os.path.basename(i['file_name']) for i in d['images']}
        for a in d['annotations']:
            b=im[a['image_id']]
            if b in basenames: orig[b].append((a['bbox'],nm[a['category_id']]))
        print('@@ORIGFILE',os.path.basename(f),len(d['images']),len(d['annotations']),flush=True)
    return orig
def main(E):
    OUT=E+'/review_r1'; os.makedirs(OUT,exist_ok=True); t0=time.time()
    fw=json.load(open(E+'/floatwaste_indo.json')); tc=json.load(open(E+'/taco_test.json'))
    orig=load_orig({os.path.basename(i['file_name']) for i in fw['images']})
    cls,bad=map_classes(fw,orig); cnt=collections.Counter(cls.values())
    print('@@CLASSCOUNT unmatched',bad,json.dumps(cnt.most_common()),flush=True)
    json.dump(cls,open(OUT+'/fw_ann_class.json','w'))
    gI1=dict(fw,annotations=[dict(a,iscrowd=1 if cls[a['id']] in IGN else 0) for a in fw['annotations']])
    gI2=dict(fw,annotations=[dict(a,iscrowd=1 if cls[a['id']]==IGN[0] else 0) for a in fw['annotations']])
    fws,_=scale_pair(fw,[]); tcs,_=scale_pair(tc,[])
    print('@@SIZE640 taco small/med/large/total',size_dist(tcs),'fw',size_dist(fws),flush=True)
    rows=[]; rec={}
    for m in MODELS:
        for var in 'TP':
            for s in range(3):
                pw=json.load(open(pf(E,m,var,s,'fw'))); pt=json.load(open(pf(E,m,var,s,'taco')))
                g2,p2=scale_pair(fw,pw); st=ev(g2,p2)
                a1=ev(gI1,pw)[0]; a2=ev(gI2,pw)[0]
                g3,p3=scale_pair(tc,pt); tt=ev(g3,p3)
                hit=match_recall(fw,pw); rec[(m,var,s)]=hit
                rows.append(dict(model=m,var=var,seed=s,fw_AP=st[0],fw_AP50=st[1],fw_APs640=st[3],fw_APm640=st[4],fw_APl640=st[5],fw_AP_ign_wood_other=a1,fw_AP_ign_wood=a2,taco_AP=tt[0],taco_APs640=tt[3],taco_APm640=tt[4],taco_APl640=tt[5],recall_all=len(hit)/len(fw['annotations'])))
                print('@@RUN',m,var,s,json.dumps({k:round(v,4) for k,v in rows[-1].items() if isinstance(v,float)}),round(time.time()-t0),flush=True)
    keys=list(rows[0].keys()); w=csv.DictWriter(open(OUT+'/size640_ign_runs.csv','w',newline=''),fieldnames=keys); w.writeheader(); w.writerows(rows)
    classes=[c for c,_ in cnt.most_common()]; ids=collections.defaultdict(list)
    for a in fw['annotations']: ids[cls[a['id']]].append(a['id'])
    out=[]
    for c in classes:
        r=dict(cls=c,n=len(ids[c]))
        for m in MODELS:
            for var in 'TP':
                r[f'{m}_{var}']=float(np.mean([np.mean([i in rec[(m,var,s)] for i in ids[c]]) for s in range(3)]))
        out.append(r)
    w=csv.DictWriter(open(OUT+'/class_recall.csv','w',newline=''),fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    for r in out: print('@@CLS',r['cls'],r['n'],' '.join(f"{m}+P={r[m+'_P']:.2f}" for m in MODELS),flush=True)
    print('@@DONE',round(time.time()-t0),flush=True)
if __name__=='__main__': main('/content/drive/MyDrive/litter_paper/data/eval')
