"""Algorithms 1 and 2, Eqs. 20–41. Offline processing only."""
from dataclasses import dataclass, field
from collections import deque
import math
import cv2
import numpy as np
from scipy.special import expit
from .common import clip,iou,HAZARDS,write_json


def region(box,shape):
    h,w=shape; x1,y1,x2,y2=box; x1,x2=np.clip([int(np.floor(x1)),int(np.ceil(x2))],0,w); y1,y2=np.clip([int(np.floor(y1)),int(np.ceil(y2))],0,h); m=np.zeros(shape,bool); m[y1:y2,x1:x2]=True; return m

def median_distance(depth,box):
    a=depth[region(box,depth.shape)]; a=a[np.isfinite(a)&(a>0)]; return float(np.median(a)) if len(a) else math.inf

def mask_iou(a,b):
    u=(a|b).sum(); return float((a&b).sum()/u) if u else 0.

def ttc(distance,previous,dt,eps=.001):
    if not (math.isfinite(distance) and math.isfinite(previous) and dt>0): return math.inf
    v=(previous-distance)/dt
    return distance/max(v,eps) if v>eps else math.inf

@dataclass
class Track:
    id:int
    cls:int
    box:list
    confidence:float
    hist:deque
    distance:float=math.inf
    ttc:float=math.inf
    last_time:float=0.
    matched:bool=True
    misses:int=0

class Tracker:
    def __init__(self,c): self.c=c; self.tracks={}; self.next_id=0
    def update(self,detections,depth,timestamp,time_valid=True):
        c=self.c; L=c['track_window']; candidates=[]
        for k,tr in self.tracks.items():
            for j,d in enumerate(detections):
                if tr.cls==d['class']:
                    ov=iou(tr.box,d['box']);
                    if ov>=c['track_iou']: candidates.append((ov,k,j))
        used=set(); assigned=set(); current=[]
        for ov,k,j in sorted(candidates,reverse=True):
            if k in used or j in assigned: continue
            used.add(k); assigned.add(j); tr=self.tracks[k]; d=detections[j]; dist=median_distance(depth,d['box']); tr.ttc=ttc(dist,tr.distance,timestamp-tr.last_time,c['eps']) if time_valid else math.inf; tr.distance=dist; tr.last_time=timestamp; tr.box=d['box']; tr.confidence=c['smoothing']*d['score']+(1-c['smoothing'])*tr.confidence; tr.hist.append(1); tr.misses=0; tr.matched=True; current.append(tr)
        for k in list(self.tracks):
            if k not in used:
                tr=self.tracks[k]; tr.hist.append(0); tr.misses+=1; tr.matched=False
                if tr.misses>=L: del self.tracks[k]
        for j,d in enumerate(detections):
            if j in assigned: continue
            tr=Track(self.next_id,d['class'],d['box'],float(d['score']),deque([0]*(L-1)+[1],maxlen=L),median_distance(depth,d['box']),math.inf,timestamp); self.tracks[tr.id]=tr; self.next_id+=1; current.append(tr)
        results=[]
        for tr in current:
            cons=sum(tr.hist)/L; gated=tr.confidence>=c['track_conf'] and cons>=c['track_consistency']; results.append({'id':tr.id,'class':tr.cls,'box':tr.box,'confidence':tr.confidence,'consistency':cons,'gated':bool(gated),'distance':tr.distance,'ttc':tr.ttc})
        return results

@dataclass
class Corridor:
    mask:np.ndarray
    envelope:np.ndarray
    free:float
    width:float
    heading:float
    continuity:float
    obstacle:float
    hazard:float
    initial:float
    score:float


def corridors(walk,obstacle,hazard,depth,fx,cx,c):
    """Bottom-connected components plus three overlapping forward wedges.
    Metric width/heading require known camera intrinsics and valid depth.
    """
    H,W=walk.shape; free=walk&~obstacle; n,labels=cv2.connectedComponents(free.astype(np.uint8),connectivity=8); candidates=[]; yy,xx=np.indices((H,W)); bottom=H-1
    if not np.isfinite(fx) or fx<=0: return []
    for k in range(1,n):
        comp=labels==k
        if not comp[int(.82*H):].any(): continue
        for shift in (-.25,0,.25):
            center=cx+shift*W*(1-yy/H); half=.18*W+.2*W*yy/H; wedge=(np.abs(xx-center)<=half)&(yy>=H*.35); m=comp&wedge
            if m.sum()<max(8,H*W*.005): continue
            # Choose row whose median measured depth is nearest the reference depth.
            ref=[]
            for y in range(int(.35*H),H):
                xs=np.flatnonzero(m[y]); vals=depth[y,xs]; vals=vals[np.isfinite(vals)&(vals>0)]
                if len(xs)>2 and len(vals): ref.append((abs(float(np.median(vals))-c['reference_depth']),y,float(np.median(vals))))
            if not ref: continue
            _,y,z=min(ref); xs=np.flatnonzero(m[y]); runs=np.split(xs,np.where(np.diff(xs)>1)[0]+1); run=max(runs,key=len); width=len(run)*z/fx; heading=math.degrees(math.atan(((run[0]+run[-1])/2-cx)/fx)); cont=float(np.any(m,axis=1)[int(.35*H):].mean()); env=wedge; area=max(1,int(env.sum())); f=float(m.sum()/area); o=float((obstacle&env).sum()/area); h=float((hazard&env).sum()/area); w=clip(width/max(c['min_width']*2,1e-6)); align=clip(1-abs(heading)/c['heading_max']); a=c['initial_corridor_weights']; b=c['path_weights']; initial=a[0]*w+a[1]*cont+a[2]*align-a[3]*o; score=b[0]*f+b[1]*w+b[2]*cont-b[3]*o-b[4]*h
            candidates.append(Corridor(m,env,f,width,heading,cont,o,h,initial,score))
    return candidates

class Calibration:
    def __init__(self,stats=None): self.stats=stats or {}
    @classmethod
    def fit(cls,rows):
        stats={}
        for mode in ('rgb','rgbd'):
            x=np.asarray([r['raw_components'] for r in rows if r['mode']==mode],dtype=float)
            if len(x): stats[mode]={'mean':x.mean(0).tolist(),'std':x.std(0).tolist(),'count':len(x)}
        return cls(stats)
    def transform(self,mode,x):
        # Eq. 39 standardization + logistic from surrounding text. A zero-variance
        # component falls back to the raw bounded value, not an arbitrary 0.5.
        if mode not in self.stats: return np.clip(x,0,1)
        mu=np.asarray(self.stats[mode]['mean']); sd=np.asarray(self.stats[mode]['std']); x=np.asarray(x); return np.where(sd>1e-6,expit((x-mu)/np.maximum(sd,1e-6)),np.clip(x,0,1))

class Navigation:
    def __init__(self,cfg,calibration=None):
        self.c=cfg; self.cal=calibration or Calibration(); self.ob_tracker=Tracker(cfg); self.h_tracker=Tracker(cfg); self.reliability=None
    def step(self,walk,seg,obs,haz,depth,fx,cx,timestamp,mode,time_valid=True,confidence=None):
        c=self.c; walk=np.asarray(walk,bool); depth=np.asarray(depth,float); seg=np.asarray(seg); obstacle=seg==2
        for o in obs: obstacle|=region(o['box'],walk.shape)
        ot=self.ob_tracker.update(obs,depth,timestamp,time_valid); ht=self.h_tracker.update(haz,depth,timestamp,time_valid); trusted=[h for h in ht if h['gated'] or not c['temporal_gate']];
        for h in ht: h['accepted']=h['gated'] or not c['temporal_gate']
        hm=np.zeros(walk.shape,bool)
        for h in trusted: hm|=region(h['box'],walk.shape)
        cs=corridors(walk,obstacle,hm,depth,fx,cx,c); initial=max(cs,key=lambda x:x.initial,default=None); selected=max(cs,key=lambda x:x.score,default=None) if c['path_scoring'] else initial
        # Exclude unrelated boxes using the selected forward envelope; when no corridor, inspect central forward region.
        env=selected.envelope if selected else np.zeros(walk.shape,bool)
        if selected is None: env[walk.shape[0]//3:,walk.shape[1]//4:3*walk.shape[1]//4]=True
        relevant=[o for o in ot if (region(o['box'],walk.shape)&env).any()]; distance=min((o['distance'] for o in relevant),default=math.inf); collision_ttc=min((o['ttc'] for o in relevant),default=math.inf)
        # Reliability uses current evidence, not an absent detection interpreted as confidence 1.
        visual=float(confidence if confidence is not None else .5); reliable=[h['confidence']*h['consistency'] for h in trusted]; current=clip(np.mean(reliable)) if reliable else clip(visual); self.reliability=current if self.reliability is None else c['reliability_smoothing']*current+(1-c['reliability_smoothing'])*self.reliability
        # Hazard extent normalized relative to the forward navigation ROI (documented implementation choice).
        scores=[]
        for h in trusted:
            area=clip(region(h['box'],walk.shape).sum()/max(1,walk.size*.15)); prox=math.exp(-h['distance']/c['hazard_distance']) if math.isfinite(h['distance']) else 0.; sev=c['hazard_weights'][h['class']]*h['confidence']*area*(h['consistency'] if c['temporal_gate'] else 1)*prox; scores.append((float(sev),h))
        severity,major=max(scores,key=lambda x:x[0],default=(0.,None)); urgency=math.exp(-collision_ttc/c['urgency_seconds']); free=selected.free if selected else 0.; raw=[free,urgency,severity]; z=self.cal.transform(mode,raw) if c['calibration'] else raw; w=c['risk_weights']; risk=clip(w[0]*(1-z[0])+w[1]*z[1]+w[2]*z[2]+w[3]*(1-self.reliability)); uncertain=selected is None or (selected is not None and selected.width<c['min_width']) or not time_valid or not np.isfinite(fx) or not np.any(depth>0)
        # Optional explicitly labelled extension; disabled in manuscript mode.
        override=bool(c['critical_override'] and any(h['class'] in (0,2,3) and h['confidence']>=.85 and h['distance']<1.5 for h in ht));
        if override: major=max((h for h in ht if h['class'] in (0,2,3) and h['confidence']>=.85 and h['distance']<1.5),key=lambda h:h['confidence']);
        heading=selected.heading if selected else 0.; width=selected.width if selected else 0.; scores_sorted=sorted([x.score for x in cs],reverse=True); ambiguity=clip(1-abs(scores_sorted[0]-scores_sorted[1])*5) if len(scores_sorted)>1 else 0.; complexity=float(np.dot(c['complexity_weights'],[clip(len(obs)/8),clip(len(trusted)/4),ambiguity,1-self.reliability])); critical=bool(override or severity>=c['critical_threshold'] and self.reliability>=c['reliability_threshold']); collision=bool(collision_ttc<=c['ttc_threshold'] or risk>=c['collision_threshold']);
        return {'timestamp':timestamp,'mode':mode,'heading':heading,'width':width,'distance':distance,'ttc':collision_ttc,'hazard_severity':severity,'risk':risk,'reliability':self.reliability,'complexity':complexity,'critical':critical,'override':override,'collision':collision,'uncertain':uncertain,'stop':critical or uncertain,'hazard_class':major['class'] if major else None,'hazard_id':major['id'] if major else None,'obstacle_id':min(relevant,key=lambda o:o['ttc'])['id'] if relevant else None,'tracks':ht,'obstacle_tracks':ot,'raw_components':raw,'calibration_applied':bool(c['calibration'] and mode in self.cal.stats),'corridor':selected.mask if selected else np.zeros(walk.shape,bool),'free_mask':walk&~obstacle,'walk_mask':walk,'candidate_count':len(cs)}
