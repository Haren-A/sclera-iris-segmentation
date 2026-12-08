"""Independent submission audit; never writes baseline results, caches or checkpoints."""
import argparse, hashlib, importlib.metadata as md, json, re, sys, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import CACHE, cache_paths, split_indices, to_input
from src.preprocess import resize_image, resize_mask, ubipr_mask_to_classes, preprocess
from scripts.evaluate import load_model
OUT = ROOT / 'results/audit_20261207'
OUT.mkdir(exist_ok=True)

def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, default=lambda v: v.item() if isinstance(v, np.generic) else str(v)), encoding='utf-8')

def dataset_audit():
    split = {k: (ROOT / 'data/splits' / (k+'.txt')).read_text().split() for k in ('train','val','test')}
    owner = {s:k for k, stems in split.items() for s in stems}
    subjects = {k:set(s.split('_')[0] for s in stems) for k,stems in split.items()}
    assert not any(subjects[a]&subjects[b] for a,b in [('train','val'),('train','test'),('val','test')])
    images = sorted((ROOT/'ubipr1/single_eye').glob('*.jpg'))
    masks = {p.stem for p in (ROOT/'ubipr1/single_eye').glob('*.png')}
    def scan(p):
        b=p.read_bytes(); im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
        m=cv2.imread(str(p.with_suffix('.png')),cv2.IMREAD_UNCHANGED)
        if im is None or m is None: return {'stem':p.stem,'bad':True}
        if m.ndim==3:
            assert np.array_equal(m[:,:,0],m[:,:,1]) and np.array_equal(m[:,:,1],m[:,:,2])
            m=m[:,:,0]
        v,c=np.unique(m,return_counts=True)
        tiny=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(17,16))
        dh=np.packbits(tiny[:,1:]>tiny[:,:-1]).tobytes().hex()
        iris=(m==85).astype(np.uint8)
        contours,hier=cv2.findContours(iris,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
        holes=0 if hier is None else sum(int(x[3]>=0) for x in hier[0])
        return dict(stem=p.stem,shape=list(im.shape[:2]),mask_shape=list(m.shape),values=dict(zip(map(str,v),map(int,c))),
                    sha256=hashlib.sha256(b).hexdigest(),decoded_sha256=hashlib.sha256(im.tobytes()).hexdigest(),dhash=dh,iris_holes=holes)
    with ThreadPoolExecutor(8) as ex: rows=list(ex.map(scan,images))
    pd.DataFrame([{k:v for k,v in r.items() if k!='values'} for r in rows]).to_csv(OUT/'ubipr_files.csv',index=False)
    duplicates={}
    for key in ('sha256','decoded_sha256','dhash'):
        groups=defaultdict(list)
        for r in rows:
            if key in r: groups[r[key]].append(r['stem'])
        duplicates[key]=[v for v in groups.values() if len(v)>1 and len({owner[s] for s in v})>1]
    counts=defaultdict(int)
    for r in rows:
        for k,v in r.get('values',{}).items(): counts[k]+=v
    result=dict(n_images=len(images),n_masks=len(masks),unpaired_images=sorted({p.stem for p in images}-masks),
                unpaired_masks=sorted(masks-{p.stem for p in images}),bad=[r for r in rows if r.get('bad')],
                mismatches=[r['stem'] for r in rows if r.get('shape')!=r.get('mask_shape')],
                invalid_names=[p.stem for p in images if not re.fullmatch(r'C[0-9]+_S[0-9]+_I[0-9]+_[LR]',p.stem)],
                splits={k:dict(images=len(s),subjects=len(subjects[k])) for k,s in split.items()},
                class_pixels=counts,cross_split_duplicates=duplicates,
                iris_hole_images=sum(r.get('iris_holes',0)>0 for r in rows),
                near_duplicate_scope='Identical 256-bit difference hashes only; not an exhaustive perceptual-distance search.')
    from scripts.prepare_data import masd_pairs, load_masd
    pairs=masd_pairs(); exclusions=[]; accepted=[]
    for item in pairs:
        s,ip,mp=item; im=cv2.imread(str(ip)); m=cv2.imread(str(mp),0)
        reason='unreadable' if im is None or m is None else 'size_mismatch' if im.shape[:2]!=m.shape else 'nonbinary' if not set(np.unique(m)) <= {0,255} else 'empty' if not np.any(m==255) else None
        if reason: exclusions.append(dict(stem=s,reason=reason))
        else: accepted.append(s)
    result['masd']=dict(paired=len(pairs),usable=len(accepted),exclusions=exclusions,
                        image_files=len(list((ROOT/'MASD/Images').rglob('*.jpg'))),mask_files=len(list((ROOT/'MASD/Masks').rglob('*.png'))))
    # Cache equality against independently decoded source samples, all cache shapes and ordering.
    cache={}
    rng=np.random.default_rng(3707)
    for name in ('ubipr','masd'):
        p=cache_paths(name); stems=p['stems'].read_text().split(); arr={k:np.load(p[k],mmap_mode='r') for k in ('img','mask','prep','glare')}
        failures=[]; lookup={s:(s,ip,mp) for s,ip,mp in pairs}
        for i in rng.choice(len(stems),min(60,len(stems)),replace=False):
            if name=='ubipr':
                ip=ROOT/'ubipr1/single_eye'/f'{stems[i]}.jpg'; mp=ip.with_suffix('.png')
                rgb=resize_image(cv2.cvtColor(cv2.imread(str(ip)),cv2.COLOR_BGR2RGB)); m=resize_mask(ubipr_mask_to_classes(cv2.imread(str(mp),0)))
            else: rgb,m=load_masd(lookup[stems[i]])
            prep,glare=preprocess(rgb)
            for k,v in [('img',rgb),('mask',m),('prep',prep),('glare',glare)]:
                if not np.array_equal(arr[k][i],v): failures.append([stems[i],k])
        areas=[]
        for i in range(0,len(stems),128): areas.extend((arr['mask'][i:i+128]==1).mean((1,2)).tolist())
        cache[name]=dict(shapes={k:list(v.shape) for k,v in arr.items()},n=len(stems),sample_count=60,mismatches=failures,
                         sclera_fraction_mean=float(np.mean(areas)),sclera_fraction_quantiles=np.quantile(areas,[.05,.5,.95]).tolist(),
                         order_matches_source=stems==(sorted(p.stem for p in images) if name=='ubipr' else accepted))
    result['cache']=cache; save('dataset.json',result)
    print('dataset audit saved',flush=True)

def tables():
    a=pd.read_csv(ROOT/'results/ablation.csv'); errors=[]; maxdiff=0.; logs=[]; checkpoints=[]
    for row in a.itertuples():
        dfs=[pd.read_csv(ROOT/'runs'/row.config/f'seed{s}'/('test_per_image.csv' if row.postprocessing=='without' else 'test_per_image_pp.csv')) for s in str(row.seeds).split()]
        for df in dfs:
            assert df.stem.tolist()==(ROOT/'data/splits/test.txt').read_text().split()
            assert df.drop(columns='stem').stack().between(0,1).all()
        for col in dfs[0].columns[1:]:
            vals=np.array([df[col].mean() for df in dfs]); dif=abs(vals.mean()-getattr(row,col+'_mean'))
            maxdiff=max(maxdiff,dif,abs(vals.std(ddof=1)-getattr(row,col+'_std')))
    for p in sorted((ROOT/'runs').glob('*/seed*/best.pt')):
        ck=torch.load(p,map_location='cpu',weights_only=False); l=pd.read_csv(p.parent/'log.csv')
        cfg=ck['cfg']; logs.append(dict(run=p.parent.relative_to(ROOT).as_posix(),epochs=len(l),best_epoch=int(l.val_miou_fg.idxmax()),
            gain_last5=float(l.val_miou_fg.max()-l.val_miou_fg.iloc[:-5].max()),final_loss=float(l.train_loss.iloc[-1])))
        checkpoints.append(dict(path=p.relative_to(ROOT).as_posix(),sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest(),
            epoch=ck['epoch'],cfg=cfg,val=ck['val'],parameters=sum(v.numel() for k,v in ck['model'].items() if not any(x in k for x in ('running_mean','running_var','num_batches_tracked')))))
        assert abs(ck['val']['miou_fg']-l.val_miou_fg.max())<1e-4
    r=pd.read_csv(ROOT/'results/redness_test.csv'); ok=r.dropna(); red=dict(total=len(r),valid=len(ok),excluded=len(r)-len(ok))
    for k in ('sri','a','b'):
        d=ok[k+'_pred']-ok[k+'_gt']; red[k]=dict(r=float(np.corrcoef(ok[k+'_pred'],ok[k+'_gt'])[0,1]),mae=float(d.abs().mean()),bias=float(d.mean()),loa=[float(d.mean()-1.96*d.std()),float(d.mean()+1.96*d.std())])
    save('tables.json',dict(max_table_abs_difference=maxdiff,training=logs,checkpoints=checkpoints,redness=red))
    print('table/checkpoint audit saved',flush=True)

@torch.inference_mode()
def reproduce():
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if dev.type=='cuda': torch.backends.cudnn.benchmark=True
    best=json.loads((ROOT/'results/best_model.json').read_text()); model,cfg,_=load_model(ROOT/Path(best['checkpoint']).parent,dev)
    dtype=torch.bfloat16 if dev.type=='cuda' and torch.cuda.is_bf16_supported() else torch.float16
    def probs(x):
        with torch.autocast(dev.type,dtype=dtype,enabled=dev.type=='cuda'):
            return model(to_input(torch.from_numpy(x),dev)).float().softmax(1).cpu().numpy()
    def score(p,g):
        rows=[]
        for pr,gt in zip(p,g):
            r={}
            for c,n in [(1,'sclera'),(2,'iris')]:
                tp=int(((pr==c)&(gt==c)).sum()); fp=int(((pr==c)&(gt!=c)).sum()); fn=int(((pr!=c)&(gt==c)).sum())
                for k,num,den in [('iou',tp,tp+fp+fn),('dice',2*tp,2*tp+fp+fn),('precision',tp,tp+fp),('recall',tp,tp+fn)]: r[k+'_'+n]=num/den if den else np.nan
            with np.errstate(invalid='ignore'): r['miou_fg']=np.nanmean([r['iou_sclera'],r['iou_iris']]); r['mdice_fg']=np.nanmean([r['dice_sclera'],r['dice_iris']])
            r['pixel_acc']=float((pr==gt).mean()); rows.append(r)
        return rows
    result={}
    for name in ('ubipr','masd'):
        paths=cache_paths(name); x=np.load(paths['img'],mmap_mode='r'); y=np.load(paths['mask'],mmap_mode='r')
        idx,stems=split_indices('test') if name=='ubipr' else (np.arange(len(x)),paths['stems'].read_text().split())
        rows=[]; t=time.perf_counter()
        for k in range(0,len(idx),16):
            ids=idx[k:k+16]; pr=probs(x[ids]).argmax(1).astype(np.uint8)
            if name=='masd': pr=(pr==1).astype(np.uint8)
            rows.extend(score(pr,y[ids]))
        df=pd.DataFrame(rows); df.insert(0,'stem',stems); df.to_csv(OUT/f'{name}_reproduced.csv',index=False)
        ref=pd.read_csv(ROOT/Path(best['checkpoint']).parent/'test_per_image.csv' if name=='ubipr' else ROOT/'results/masd_per_image.csv')
        cols=[c for c in ref.columns if c in df and c!='stem']; dif=(df[cols].mean()-ref[cols].mean()).abs()
        result[name]=dict(n=len(df),means=df.drop(columns='stem').mean().to_dict(),max_mean_difference=float(dif.max()),seconds=time.perf_counter()-t)
        print(name,result[name],flush=True)
    # Fixed, exploratory framing diagnostic; no deployment selection using MASD.
    exp=[]
    for name in ('ubipr','masd'):
        paths=cache_paths(name); x=np.load(paths['img'],mmap_mode='r'); y=np.load(paths['mask'],mmap_mode='r')
        idx,_=split_indices('val') if name=='ubipr' else (np.arange(len(x)),None)
        ids=np.random.default_rng(3707).choice(idx,128,replace=False); rows=[]
        for i in ids:
            raw=np.array(x[i]); base=probs(raw[None])[0]; h,w=raw.shape[:2]; nh,nw=h//2,w//2; top,left=(h-nh)//2,(w-nw)//2
            small=cv2.resize(raw,(nw,nh),interpolation=cv2.INTER_AREA)
            framed=cv2.copyMakeBorder(small,top,h-nh-top,left,w-nw-left,cv2.BORDER_REPLICATE)
            q=probs(framed[None])[0][:,top:top+nh,left:left+nw]
            restored=np.stack([cv2.resize(v,(w,h),interpolation=cv2.INTER_LINEAR) for v in q])
            for method,p in [('baseline',base),('half_size_padding',restored),('two_scale_mean',(base+restored)/2)]:
                pred=p.argmax(0); sc=score(pred[None],y[i:i+1])[0]
                exp.append(dict(dataset=name,split='validation' if name=='ubipr' else 'observed_test_exploratory',index=int(i),method=method,**sc))
        print('framing diagnostic',name,flush=True)
    pd.DataFrame(exp).to_csv(OUT/'framing_exploratory.csv',index=False)
    result['framing']=pd.DataFrame(exp).groupby(['dataset','split','method'])[['iou_sclera','miou_fg']].mean().reset_index().to_dict('records')
    save('reproduction.json',result)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--stage',choices=['data','tables','inference','all'],default='all'); a=ap.parse_args()
    save('environment.json',dict(python=sys.version,executable=sys.executable,torch=torch.__version__,cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        packages={d.metadata['Name']:d.version for d in md.distributions()}))
    if a.stage in ('data','all'): dataset_audit()
    if a.stage in ('tables','all'): tables()
    if a.stage in ('inference','all'): reproduce()
