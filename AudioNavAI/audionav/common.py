from pathlib import Path
import json, random, os
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
ACCESS = ['walkable','free_space','obstacle','safe_corridor','curb_step','non_traversable']
HAZARDS = ['down_step','up_step','uncovered_drainage','drop_off','mixed_gradient']
OBSTACLES = ['person','vehicle','bicycle','pole','other_movable','other_obstacle']

def merge(base, override):
    for k,v in override.items():
        if isinstance(v,dict) and isinstance(base.get(k),dict): merge(base[k],v)
        else: base[k]=v
    return base

def config(path=None):
    c=yaml.safe_load((ROOT/'configs/default.yaml').read_text())
    if path: merge(c,yaml.safe_load(Path(path).read_text()) or {})
    return c

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)

def device(name='auto'):
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu') if name=='auto' else torch.device(name)

def clean(x):
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,np.generic): return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x): return None
    if isinstance(x,Path): return str(x)
    return x

def write_json(path,obj):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(clean(obj),indent=2,allow_nan=False)+'\n')

def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]

def write_jsonl(path,rows):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w') as f:
        for row in rows: f.write(json.dumps(clean(row),allow_nan=False)+'\n')

def iou(a,b):
    l=max(a[0],b[0]); t=max(a[1],b[1]); r=min(a[2],b[2]); d=min(a[3],b[3]); inter=max(0,r-l)*max(0,d-t)
    union=max(0,a[2]-a[0])*max(0,a[3]-a[1])+max(0,b[2]-b[0])*max(0,b[3]-b[1])-inter
    return inter/union if union else 0.

def clip(x): return float(np.clip(x,0,1))
