"""Sections 4.3–4.4: EfficientNet-B2 / narrow ResNet18 / gated FPN / FCOS heads."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import efficientnet_b2, EfficientNet_B2_Weights
from torchvision.ops import generalized_box_iou_loss, batched_nms, sigmoid_focal_loss

def conv(a,b,k=3,s=1):
    return nn.Sequential(nn.Conv2d(a,b,k,s,k//2,bias=False),nn.GroupNorm(min(8,b),b),nn.SiLU())

class Block(nn.Module):
    def __init__(self,a,b,s):
        super().__init__(); self.net=nn.Sequential(conv(a,b,3,s),nn.Conv2d(b,b,3,1,1,bias=False),nn.GroupNorm(8,b)); self.skip=nn.Identity() if a==b and s==1 else conv(a,b,1,s)
    def forward(self,x): return F.silu(self.net(x)+self.skip(x))

class DepthEncoder(nn.Module):
    def __init__(self):
        super().__init__(); self.stem=nn.Sequential(conv(1,32,7,2),nn.MaxPool2d(3,2,1)); self.stages=nn.ModuleList(); a=32
        for i,b in enumerate([32,64,128,256]):
            self.stages.append(nn.Sequential(Block(a,b,1 if i==0 else 2),Block(b,b,1))); a=b
    def forward(self,x):
        x=self.stem(x); out=[]
        for i,m in enumerate(self.stages):
            x=m(x)
            if i: out.append(x)
        return out

class Fusion(nn.Module):
    def __init__(self,a,b,c):
        super().__init__(); self.rgb=conv(a,c,1); self.dep=conv(b,c,1); self.se=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(c,max(c//8,4),1),nn.SiLU(),nn.Conv2d(max(c//8,4),c,1),nn.Sigmoid()); self.spatial=nn.Sequential(nn.Conv2d(2*c,1,7,padding=3),nn.Sigmoid()); self.out=conv(c,c,1)
    def forward(self,r,d,m):
        r=self.rgb(r); d=self.dep(d); d=d*self.se(d)*self.spatial(torch.cat([r,d],1))*m
        return self.out(r+d)

class FCOSHead(nn.Module):
    def __init__(self,c,n,extra=False):
        super().__init__(); self.extra=extra; self.pre=conv(c+1,c,1) if extra else nn.Identity(); self.cls=nn.Sequential(conv(c,c),conv(c,c),nn.Conv2d(c,n,3,padding=1)); self.reg=nn.Sequential(conv(c,c),conv(c,c)); self.box=nn.Conv2d(c,4,3,padding=1); self.center=nn.Conv2d(c,1,3,padding=1); nn.init.constant_(self.cls[-1].bias,-math.log(99)); self.scales=nn.Parameter(torch.zeros(3))
    def forward(self,features,struct=None):
        out=[]
        for i,x in enumerate(features):
            if self.extra: x=self.pre(torch.cat([x,F.interpolate(struct,size=x.shape[-2:],mode='bilinear',align_corners=False)],1))
            r=self.reg(x); out.append((self.cls(x),F.softplus(self.box(r)*self.scales[i].exp())*[8,16,32][i],self.center(r)))
        return out

class AudioNavNet(nn.Module):
    def __init__(self,cfg):
        super().__init__(); c=cfg['channels']; self.cfg=cfg
        self.rgb=efficientnet_b2(weights=EfficientNet_B2_Weights.DEFAULT if cfg['pretrained'] else None).features[:8]
        # B2 stage 3/5/7 have strides 8/16/32, channels 48/120/352.
        self.depth=DepthEncoder(); self.fusion=nn.ModuleList([Fusion(a,b,c) for a,b in zip([48,120,352],[64,128,256])]); self.fpn=nn.ModuleList([conv(c,c) for _ in range(3)])
        self.seg=nn.Sequential(conv(c,c),nn.Conv2d(c,6,1)); self.walk=nn.Sequential(conv(c,c),nn.Conv2d(c,1,1)); self.aux=nn.Sequential(conv(48,c),nn.Conv2d(c,1,1)); self.obs=FCOSHead(c,cfg['obstacle_classes']); self.haz=FCOSHead(c,cfg['hazard_classes'],True)
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None]); self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])
    def forward(self,rgb,depth,present):
        sz=rgb.shape[-2:]; x=(rgb-self.mean)/self.std; feats=[]
        for i,stage in enumerate(self.rgb):
            x=stage(x)
            if i in (3,5,7): feats.append(x)
            if i==7: break
        # Auxiliary depth deliberately uses RGB-only features to avoid identity shortcut.
        aux=0.3+9.7*torch.sigmoid(F.interpolate(self.aux(feats[0]),size=sz,mode='bilinear',align_corners=False))
        present=present.reshape(-1,1,1,1).to(rgb.dtype)
        if self.training and self.cfg['modality_dropout']>0: present=present*(torch.rand_like(present)>=self.cfg['modality_dropout'])
        d=depth*present
        effective=d+(1-present)*(aux-0.3)/9.7
        ds=self.depth(d); fused=[m(r,z,present) for m,r,z in zip(self.fusion,feats,ds)]
        for i in (1,0): fused[i]=fused[i]+F.interpolate(fused[i+1],size=fused[i].shape[-2:],mode='nearest')
        f=[m(x) for m,x in zip(self.fpn,fused)]
        def grad(x):
            dx=F.pad(x[:,:,:,1:]-x[:,:,:,:-1],(0,1,0,0)); dy=F.pad(x[:,:,1:,:]-x[:,:,:-1,:],(0,0,0,1)); return torch.sqrt(dx.square()+dy.square()+1e-8).clamp(0,1)
        w=self.cfg['structural_weight']; st=w*grad(effective)+(1-w)*grad(rgb.mean(1,keepdim=True))
        if not self.cfg['structural']: st=st*0
        def up(x): return F.interpolate(x,size=sz,mode='bilinear',align_corners=False)
        return {'seg':up(self.seg(f[0])),'walk':up(self.walk(f[0])),'depth':aux,'obs':self.obs(f),'haz':self.haz(f,st),'structural':st}

def locations(h,w,s,dev):
    y,x=torch.meshgrid((torch.arange(h,device=dev)+.5)*s,(torch.arange(w,device=dev)+.5)*s,indexing='ij'); return torch.stack([x.flatten(),y.flatten()],-1)

def flatten_head(levels):
    cls=[]; box=[]; center=[]; loc=[]; stride=[]
    for s,(c,b,t) in zip([8,16,32],levels):
        B,C,H,W=c.shape; cls.append(c.permute(0,2,3,1).reshape(B,-1,C)); box.append(b.permute(0,2,3,1).reshape(B,-1,4)); center.append(t.reshape(B,-1)); loc.append(locations(H,W,s,c.device)); stride.append(torch.full((H*W,),s,device=c.device))
    return torch.cat(cls,1),torch.cat(box,1),torch.cat(center,1),torch.cat(loc),torch.cat(stride)

def boxes_from(loc,ltrb): return torch.cat([loc-ltrb[...,:2],loc+ltrb[...,2:]],-1)

def fcos_loss(levels, targets, key):
    cls,reg,center,loc,stride=flatten_head(levels); zero=cls.sum()*0+reg.sum()*0+center.sum()*0; total=zero; seen=0
    for i,t in enumerate(targets):
        if not t[key+'_valid']: continue
        seen+=1; b=t[key].to(cls.device).float(); labels=torch.zeros_like(cls[i]); pos=torch.zeros(len(loc),dtype=torch.bool,device=loc.device)
        if len(b):
            rect=b[:,:4]; delta=torch.cat([loc[:,None]-rect[None,:,:2],rect[None,:,2:]-loc[:,None]],-1); dist=delta.max(-1).values; small=torch.where(stride[:,None]==8,0,torch.where(stride[:,None]==16,48,96)); large=torch.where(stride[:,None]==8,48,torch.where(stride[:,None]==16,96,1e6)); midpoint=(rect[:,:2]+rect[:,2:])/2
            inside=(delta.min(-1).values>0)&(dist>=small)&(dist<=large)&((loc[:,None]-midpoint).abs().max(-1).values<=1.5*stride[:,None]); area=(rect[:,2:]-rect[:,:2]).prod(-1); cost=area[None,:].expand_as(inside).masked_fill(~inside,float('inf')); val,j=cost.min(1); pos=torch.isfinite(val)
            if pos.any():
                gt=delta[pos,j[pos]]; labels[pos,b[j[pos],4].long()]=1.; ct=torch.sqrt((gt[:,[0,2]].min(1).values/gt[:,[0,2]].max(1).values)*(gt[:,[1,3]].min(1).values/gt[:,[1,3]].max(1).values)); total=total+F.binary_cross_entropy_with_logits(center[i,pos],ct)+generalized_box_iou_loss(boxes_from(loc[pos],reg[i,pos]),rect[j[pos]],reduction='mean')
        known=t.get(key+'_known_classes'); known=list(range(cls.shape[-1])) if known is None else known
        if known: total=total+sigmoid_focal_loss(cls[i][:,known],labels[:,known],reduction='sum')/max(int(pos.sum()),1)
    return total/max(seen,1)

def multitask_loss(out,batch,weights):
    target=batch['seg']; good=target!=255; z=out['seg'].sum()*0
    if good.any():
        ce=F.cross_entropy(out['seg'],target,ignore_index=255); p=out['seg'].softmax(1)*good[:,None]; q=F.one_hot(target.clamp(0,5),6).permute(0,3,1,2)*good[:,None]; inter=(p*q).sum((0,2,3)); dice=1-(2*inter+1)/(p.sum((0,2,3))+q.sum((0,2,3))+1); seg=ce+dice.mean()
    else: seg=z
    w=batch['walk']; valid=w>=0; walk=F.binary_cross_entropy_with_logits(out['walk'][valid],w[valid]) if valid.any() else out['walk'].sum()*0
    dep=batch['metric']; valid=batch['depth_valid']; dl=F.l1_loss(out['depth'][valid],dep[valid]) if valid.any() else out['depth'].sum()*0
    losses=[seg,walk,fcos_loss(out['obs'],batch['targets'],'obs'),fcos_loss(out['haz'],batch['targets'],'haz'),dl]
    return sum(a*b for a,b in zip(weights,losses)),dict(zip(['seg','walk','obs','haz','depth'],[float(x.detach()) for x in losses]))

@torch.no_grad()
def decode(levels,size,threshold=.25,nms=.5,max_boxes=100):
    cls,reg,ct,loc,_=flatten_head(levels); results=[]
    for c,b,t in zip(cls,reg,ct):
        scores=(c.sigmoid()*t.sigmoid()[:,None]).sqrt(); pairs=(scores>=threshold).nonzero();
        if not len(pairs): results.append([]); continue
        vals=scores[pairs[:,0],pairs[:,1]]; keep=vals.argsort(descending=True)[:1000]; pairs=pairs[keep]; vals=vals[keep]; boxes=boxes_from(loc[pairs[:,0]],b[pairs[:,0]]).clamp(0,size); clsid=pairs[:,1]; valid=(boxes[:,2:]>boxes[:,:2]).all(1); boxes,vals,clsid=boxes[valid],vals[valid],clsid[valid]; keep=batched_nms(boxes,vals,clsid,nms)[:max_boxes]
        results.append([{'box':bb.tolist(),'class':int(cc),'score':float(ss)} for bb,cc,ss in zip(boxes[keep].cpu(),clsid[keep].cpu(),vals[keep].cpu())])
    return results
