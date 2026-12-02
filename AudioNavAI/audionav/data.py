"""Explicit manifest format prevents guessing calibration, labels or split membership."""
from pathlib import Path
import collections, math, random, re, json
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from .common import ACCESS, HAZARDS, OBSTACLES, read_jsonl, write_jsonl, write_json


def read_image(path):
    x=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if x is None: raise FileNotFoundError(path)
    return x

def load_depth(row):
    if not row.get('depth'): return None
    p=Path(row['depth']); a=np.load(p,allow_pickle=False)
    if isinstance(a,np.lib.npyio.NpzFile):
        key=row.get('depth_key') or (a.files[0] if len(a.files)==1 else None)
        if key is None: raise ValueError(f'Specify depth_key for {p}: {a.files}')
        with a: a=a[key]
    a=np.squeeze(a).astype(np.float32)
    if a.ndim!=2: raise ValueError(f'Depth must be HxW: {p}')
    encoding=row.get('depth_encoding')
    if encoding=='meters': d=a
    elif encoding=='millimeters': d=a/1000
    elif encoding=='disparity':
        if not row.get('baseline_m') or not row.get('fx'): raise ValueError('Disparity requires baseline_m and original fx')
        a=a*float(row.get('disparity_scale',1)); d=np.divide(row['baseline_m']*row['fx'],a,out=np.zeros_like(a),where=a>0)
    else: raise ValueError(f'Explicit depth_encoding required for {p}')
    return np.where(np.isfinite(d)&(d>0),d,0).astype(np.float32)

def resize_depth(d,size):
    valid=(d>0).astype(np.float32); num=cv2.resize(d,(size,size),interpolation=cv2.INTER_LINEAR); den=cv2.resize(valid,(size,size),interpolation=cv2.INTER_LINEAR)
    out=np.divide(num,den,out=np.zeros_like(num),where=den>.5)
    return out.astype(np.float32)

def depth_input(d,lo,hi):
    # Fill small holes for network only; never treat filled values as measured metric targets.
    x=d.copy(); valid=x>0; num=cv2.boxFilter(x,-1,(3,3),normalize=False); den=cv2.boxFilter(valid.astype(np.float32),-1,(3,3),normalize=False); fill=(~valid)&(den>=5); x[fill]=num[fill]/den[fill]
    return np.where(x>0,(np.clip(x,lo,hi)-lo)/(hi-lo),0).astype(np.float32)

class NavDataset(Dataset):
    def __init__(self,manifest,cfg,split=None,dataset=None,augment=False,perturb=None):
        manifest=Path(manifest).resolve(); self.base=manifest.parent; self.rows=read_jsonl(manifest); self.cfg=cfg; self.size=cfg['model']['size']; self.aug=augment; self.perturb=perturb or {}; self.rows=[r for r in self.rows if (split is None or r['split']==split) and (dataset is None or r['dataset'] in dataset)]
        if not self.rows: raise ValueError(f'No rows for split={split}, dataset={dataset}')
        self.rows.sort(key=lambda r:(r['dataset'],r['sequence'],r['timestamp']))
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=dict(self.rows[i]); s=self.size; cfg=self.cfg['data']
        for key in ['rgb','depth','mask','walk_mask','corridor_mask']:
            if r.get(key): r[key]=str(self.base/r[key])
        im=read_image(r['rgb']); im=cv2.cvtColor(im,cv2.COLOR_GRAY2RGB if im.ndim==2 else cv2.COLOR_BGRA2RGB if im.shape[2]==4 else cv2.COLOR_BGR2RGB); H,W=im.shape[:2]; im=cv2.resize(im,(s,s)).astype(np.float32)/255
        fx=float(r['fx'])*s/W if r.get('fx') else float('nan'); cx=float(r.get('cx',W/2))*s/W
        d=load_depth(r); d=np.zeros((s,s),np.float32) if d is None else resize_depth(d,s); valid=(d>=cfg['depth_min'])&(d<=cfg['depth_max']); d=np.where(valid,d,0).astype(np.float32)
        seg=np.full((s,s),255,np.uint8)
        if r.get('mask'):
            a=read_image(r['mask']);
            if a.ndim!=2 or not set(np.unique(a)).issubset(set(range(6))|{255}): raise ValueError(f'Expected canonical 0..5,255 mask: {r["mask"]}')
            seg=cv2.resize(a,(s,s),interpolation=cv2.INTER_NEAREST)
        walk=np.where(seg==255,-1,np.isin(seg,[0,1,3])).astype(np.float32)
        if r.get('walk_mask'):
            a=read_image(r['walk_mask']); walk=cv2.resize(a,(s,s),interpolation=cv2.INTER_NEAREST).astype(np.float32); walk=np.where(walk==255,-1,walk)
            if not np.isin(walk,[-1,0,1]).all(): raise ValueError('walk_mask encoding 0,1,255 only')
        corridor=np.zeros((s,s),bool)
        if r.get('corridor_mask'): corridor=cv2.resize(read_image(r['corridor_mask']),(s,s),interpolation=cv2.INTER_NEAREST)>0
        else: corridor=seg==3
        boxes={}
        for key,n in [('obs',6),('haz',5)]:
            a=np.asarray(r.get(key,[]),dtype=np.float32).reshape(-1,5); a[:,:4]*=np.array([s/W,s/H,s/W,s/H]); a[:,:4]=np.clip(a[:,:4],0,s)
            if len(a) and (not ((a[:,2:4]>a[:,:2]).all() and np.isin(a[:,4],np.arange(n)).all())): raise ValueError(f'Invalid {key} boxes in {r["rgb"]}')
            boxes[key]=a
        if self.aug and random.random()<cfg['flip_prob']:
            im=im[:,::-1].copy(); d=d[:,::-1].copy(); seg=seg[:,::-1].copy(); walk=walk[:,::-1].copy(); corridor=corridor[:,::-1].copy(); cx=s-cx
            for a in boxes.values(): a[:,[0,2]]=s-a[:,[2,0]]
        sensor=d.copy()
        if self.aug:
            im=im*random.uniform(1-cfg['brightness'],1+cfg['brightness'])+np.random.normal(0,cfg['noise'],im.shape); sensor=np.where(sensor>0,sensor+np.random.normal(0,cfg['noise'],sensor.shape),0); sensor[np.random.rand(s,s)<cfg['missing_depth']]=0
            if random.random()<cfg['blur_prob']: im=cv2.blur(im,(5,1))
        # Deterministic per-frame robustness perturbations; preserve metric targets.
        rng=np.random.default_rng(i+12345); p=self.perturb; im=im*p.get('brightness',1)+rng.normal(0,p.get('noise',0),im.shape)
        if p.get('blur'): im=cv2.blur(im,(int(p['blur']),1))
        if p.get('occlusion'): im[s//3:s//3+int(s*p['occlusion']),s//3:2*s//3]=0
        sensor=np.where(sensor>0,sensor+rng.normal(0,p.get('depth_noise',0),sensor.shape),0); sensor[rng.random(sensor.shape)<p.get('missing_depth',0)]=0; sensor=np.where((sensor>=cfg['depth_min'])&(sensor<=cfg['depth_max']),sensor,0).astype(np.float32)
        if p.get('rgb_only'): sensor[:]=0
        target={key:torch.from_numpy(a.copy()) for key,a in boxes.items()}; target.update({key+'_valid':bool(r.get(key+'_valid',key in r)) for key in boxes}); target.update({key+'_known_classes':r[key+'_known_classes'] for key in boxes if key+'_known_classes' in r})
        return {'rgb':torch.from_numpy(np.clip(im,0,1).astype(np.float32).transpose(2,0,1).copy()),'depth':torch.from_numpy(depth_input(sensor,cfg['depth_min'],cfg['depth_max'])[None]),'present':torch.tensor(float(np.any(sensor>0))),'metric':torch.from_numpy(d[None]),'sensor':torch.from_numpy(sensor[None]),'depth_valid':torch.from_numpy((d>0)[None]),'seg':torch.from_numpy(seg.astype(np.int64)),'walk':torch.from_numpy(walk[None]),'corridor':corridor,'corridor_valid':bool(r.get('corridor_mask') or r.get('corridor_valid',False)),'targets':target,'meta':{**r,'fx':fx,'cx':cx,'size':s}}

def collate(rows):
    keys=['rgb','depth','present','metric','sensor','depth_valid','seg','walk']; b={k:torch.stack([r[k] for r in rows]) for k in keys}; b.update({k:[r[k] for r in rows] for k in ['targets','meta','corridor','corridor_valid']}); return b

def audit(manifest,hash_check=False):
    rows=read_jsonl(manifest); base=Path(manifest).resolve().parent; groups=collections.defaultdict(set); counts=collections.Counter(); frames=set(); hashes=collections.defaultdict(set); errors=[]
    for r in rows:
        g=(r['dataset'],r['sequence']); groups[g].add(r['split']); counts[(r['dataset'],r['split'])]+=1; frame=(*g,r['timestamp'])
        if frame in frames: errors.append(f'duplicate frame timestamp {frame}')
        frames.add(frame)
        for k in ['rgb','depth','mask','walk_mask','corridor_mask']:
            if r.get(k) and not (base/r[k]).is_file(): errors.append(f'missing {r[k]}')
        if hash_check:
            im=cv2.resize(read_image(base/r['rgb']),(9,8)); im=im.mean(-1) if im.ndim==3 else im; bits=(im[:,1:]>im[:,:-1]).flatten(); h=sum(int(v)<<j for j,v in enumerate(bits)); hashes[r['split']].add(h)
    errors.extend(f'sequence leakage {g}: {v}' for g,v in groups.items() if len(v)>1)
    # Exact and near duplicate audit (Hamming <=6) via 7 disjoint bands, pigeonhole principle.
    near=[]
    if hash_check:
        index=collections.defaultdict(list)
        for split,hs in hashes.items():
            for h in hs:
                cand=set()
                for j in range(7): cand.update(index[(j,(h>>(j*9))&((1<< (10 if j==6 else 9))-1))])
                for other,oh in cand:
                    if other!=split and (h^oh).bit_count()<=6:
                        if len(near)<100: near.append([other,split,hex(oh),hex(h)])
                for j in range(7): index[(j,(h>>(j*9))&((1<<(10 if j==6 else 9))-1))].append((split,h))
    return {'frames':len(rows),'counts':{'/'.join(k):v for k,v in counts.items()},'sequences':{'/'.join(k):len({g for g,v in groups.items() if g[0]==k[0] and k[1] in v}) for k in counts},'errors':errors,'near_duplicate_examples':near,'hash_checked':hash_check}
