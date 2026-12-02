"""Optional actual Transformer baselines; common prediction interface for other published models.
Published checkpoints are NOT claimed to be reproduced by a look-alike model.
"""
from pathlib import Path
import json, copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .common import seed_all,device,write_json,write_jsonl,read_jsonl
from .engine import loader,batch_to
from .data import NavDataset

class SegBaseline(nn.Module):
    def __init__(self,name,pretrained=True):
        super().__init__()
        try:from transformers import SegformerForSemanticSegmentation,SegformerConfig,Mask2FormerForUniversalSegmentation,Mask2FormerConfig,AutoConfig
        except ImportError as e:raise RuntimeError('Install requirements-baselines.txt') from e
        self.name=name; self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None]); self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None]); self.mask2=name=='mask2former'
        if self.mask2:
            repo='facebook/mask2former-swin-tiny-ade-semantic'; self.net=Mask2FormerForUniversalSegmentation.from_pretrained(repo,num_labels=6,ignore_mismatched_sizes=True) if pretrained else Mask2FormerForUniversalSegmentation(AutoConfig.from_pretrained(repo,num_labels=6))
        else:
            repo='nvidia/mit-b1' if name=='segformer-b1' else 'nvidia/mit-b0'; self.net=SegformerForSemanticSegmentation.from_pretrained(repo,num_labels=6,ignore_mismatched_sizes=True) if pretrained else SegformerForSemanticSegmentation(AutoConfig.from_pretrained(repo,num_labels=6))
    def forward(self,x,target=None):
        x=(x-self.mean)/self.std
        if self.mask2:
            labels=None; masks=None
            if target is not None:
                labels=[]; masks=[]
                for a in target:
                    classes=torch.unique(a[a!=255]); labels.append(classes.long()); masks.append((a[None]==classes[:,None,None]).float())
            o=self.net(pixel_values=x,mask_labels=masks,class_labels=labels); cls=o.class_queries_logits.softmax(-1)[...,:-1]; mask=o.masks_queries_logits.sigmoid(); p=torch.einsum('bqc,bqhw->bchw',cls,mask); p=F.interpolate(p,size=x.shape[-2:],mode='bilinear',align_corners=False); return p.clamp_min(1e-7).log(),o.loss if target is not None else None
        o=self.net(pixel_values=x); pred=F.interpolate(o.logits,size=x.shape[-2:],mode='bilinear',align_corners=False); return pred,F.cross_entropy(pred,target,ignore_index=255) if target is not None else None

def train_seg(name,manifest,c,out,devname='auto',seed=0,dataset=None):
    seed_all(seed); dev=device(devname); out=Path(out); out.mkdir(parents=True,exist_ok=True); model=SegBaseline(name,c['model']['pretrained']).to(dev); tr=NavDataset(manifest,c,'train',dataset,c['data']['augment']); va=NavDataset(manifest,c,'val',dataset); tc=c['train']; opt=torch.optim.AdamW(model.parameters(),lr=tc['lr'],weight_decay=tc['weight_decay']); best=float('inf'); stale=0; history=[]
    for ep in range(tc['epochs']):
        model.train(); loss=[]
        for b in loader(tr,c,True,seed+ep):
            b=batch_to(b,dev); keep=(b['seg']!=255).flatten(1).any(1)
            if not keep.any():continue
            opt.zero_grad(); _,l=model(b['rgb'][keep],b['seg'][keep]); l.backward(); opt.step(); loss.append(float(l.detach()))
        model.eval(); v=[]
        with torch.no_grad():
            for b in loader(va,c):
                b=batch_to(b,dev); keep=(b['seg']!=255).flatten(1).any(1)
                if keep.any():_,l=model(b['rgb'][keep],b['seg'][keep]); v.append(float(l))
        if not v or not loss:raise ValueError('No supervised segmentation frames in split')
        score=float(np.mean(v)); history.append({'epoch':ep+1,'train_loss':float(np.mean(loss)),'val_loss':score}); write_json(out/'history.json',history)
        if score<best: best=score; stale=0; model.net.save_pretrained(out/'best'); write_json(out/'baseline_config.json',{'name':name,'config':c,'seed':seed})
        else:stale+=1
        if stale>=tc['patience']:break
    return out/'best'

@torch.no_grad()
def predict_seg(name,model_path,manifest,c,out,split='test',devname='auto',dataset=None):
    try:from transformers import SegformerForSemanticSegmentation,Mask2FormerForUniversalSegmentation
    except ImportError as e:raise RuntimeError('Install requirements-baselines.txt') from e
    dev=device(devname); model=SegBaseline.__new__(SegBaseline); nn.Module.__init__(model); model.name=name; model.mask2=name=='mask2former'; model.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None]); model.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None]); model.net=(Mask2FormerForUniversalSegmentation if model.mask2 else SegformerForSemanticSegmentation).from_pretrained(model_path); model.to(dev).eval(); ds=NavDataset(manifest,c,split,dataset); out=Path(out); out.mkdir(parents=True,exist_ok=True); rows=[]
    for i in range(len(ds)):
        d=ds[i]; p,_=model(d['rgb'][None].to(dev)); sp=p.argmax(1)[0].cpu().numpy().astype(np.uint8); q=out/f'{i:08d}.npz'; np.savez_compressed(q,seg=sp,walk=np.isin(sp,[0,1,3])); r=d['meta']; rows.append({'dataset':r['dataset'],'sequence':r['sequence'],'timestamp':r['timestamp'],'npz':q.name,'obs':[],'haz':[]})
    write_jsonl(out/'predictions.jsonl',rows)

def make_yolo_data(manifest,out,task='obs'):
    """Convert canonical exhaustive annotated boxes to Ultralytics data. No unlabelled negative images."""
    import cv2, yaml, shutil
    from .common import OBSTACLES,HAZARDS
    from .data import read_image
    root=Path(manifest).resolve().parent; out=Path(out).resolve(); names=OBSTACLES if task=='obs' else HAZARDS; counts={}
    for split in ('train','val','test'):
        (out/'images'/split).mkdir(parents=True,exist_ok=True); (out/'labels'/split).mkdir(parents=True,exist_ok=True); counts[split]=0
    for i,r in enumerate(read_jsonl(manifest)):
        if not r.get(task+'_valid',task in r):continue
        if task+'_known_classes' in r and len(r[task+'_known_classes'])!=len(names):continue
        s=r['split']; p=root/r['rgb']; im=read_image(p); h,w=im.shape[:2]; dst=out/'images'/s/f'{i:08d}.png'; cv2.imwrite(str(dst),im); labels=[]
        for x1,y1,x2,y2,k in r.get(task,[]): labels.append(f'{int(k)} {(x1+x2)/2/w:.7f} {(y1+y2)/2/h:.7f} {(x2-x1)/w:.7f} {(y2-y1)/h:.7f}')
        (out/'labels'/s/f'{i:08d}.txt').write_text('\n'.join(labels)); counts[s]+=1
    if not counts['train'] or not counts['val']:raise ValueError(f'Need exhaustive train and validation boxes: {counts}')
    p=out/'data.yaml'; p.write_text(yaml.safe_dump({'path':str(out),'train':'images/train','val':'images/val','test':'images/test','names':names})); return p

def train_yolo(manifest,out,c,task='obs',seed=0,dev='auto'):
    try:from ultralytics import YOLO
    except ImportError as e:raise RuntimeError('Install requirements-baselines.txt') from e
    out=Path(out).resolve(); data=make_yolo_data(manifest,out/'data',task); model=YOLO('yolov8s.pt' if c['model']['pretrained'] else 'yolov8s.yaml'); kwargs={} if dev=='auto' else {'device':dev}; return model.train(data=str(data),imgsz=c['model']['size'],epochs=c['train']['epochs'],batch=c['train']['batch'],patience=c['train']['patience'],seed=seed,project=str(out),name='train',exist_ok=True,**kwargs)

def augment_yolo_predictions(pred_manifest,manifest,weights,out,task='obs',dev='auto'):
    try:from ultralytics import YOLO
    except ImportError as e:raise RuntimeError('Install requirements-baselines.txt') from e
    src=Path(pred_manifest).resolve().parent; base=Path(manifest).resolve().parent; rows=read_jsonl(pred_manifest); source={(r['dataset'],r['sequence'],r['timestamp']):r for r in read_jsonl(manifest)}; m=YOLO(weights); kwargs={} if dev=='auto' else {'device':dev}; out=Path(out); out.parent.mkdir(parents=True,exist_ok=True)
    for r in rows:
        r['npz']=str(src/r['npz']); p=source[(r['dataset'],r['sequence'],r['timestamp'])]; a=np.load(r['npz']); h,w=a['seg'].shape; result=m.predict(str(base/p['rgb']),imgsz=max(h,w),conf=.03,verbose=False,**kwargs)[0]; H,W=result.orig_shape; boxes=result.boxes.xyxy.cpu().numpy()*np.array([w/W,h/H,w/W,h/H]); r[task]=[{'box':b.tolist(),'class':int(k),'score':float(s)} for b,k,s in zip(boxes,result.boxes.cls.cpu().numpy(),result.boxes.conf.cpu().numpy())]
    write_jsonl(out,rows)

def load_external(path):
    base=Path(path).resolve().parent; result={}
    for r in read_jsonl(path):
        with np.load(base/r['npz'],allow_pickle=False) as a:
            p={'seg':a['seg'],'walk':a['walk'].astype(bool)}
            if 'depth' in a:p['depth']=a['depth']
        p.update(obs=r.get('obs',[]),haz=r.get('haz',[]),confidence=r.get('confidence',.5)); key=(r['dataset'],r['sequence'],float(r['timestamp']));
        if key in result:raise ValueError(f'Duplicate external prediction {key}')
        result[key]=p
    return result
