"""Annotation-aware metrics. No missing reference is replaced with a prediction."""
import collections, math
import numpy as np
from .common import iou, ACCESS, HAZARDS, OBSTACLES
from .navigation import mask_iou

def div(a,b): return float(a/b) if b else None

def binary_scores(tp,fp,fn):
    return {'precision':div(tp,tp+fp),'recall':div(tp,tp+fn),'f1':div(2*tp,2*tp+fp+fn),'iou':div(tp,tp+fp+fn),'support':int(tp+fn)}

def mean(values):
    v=[float(x) for x in values if x is not None and np.isfinite(x)]; return float(np.mean(v)) if v else None

class SegMetrics:
    def __init__(self): self.counts=np.zeros((6,3),np.int64); self.frames=[]; self.walk=np.zeros(3,np.int64); self.depth_sum=0.; self.depth_n=0
    def add(self,pred,gt,walk=None,walkgt=None,depth=None,depthgt=None):
        good=gt!=255
        if good.any():
            local=[]
            for k in range(6):
                a=(pred==k)&good; b=(gt==k)&good; co=[(a&b).sum(),(a&~b).sum(),(~a&b).sum()]; self.counts[k]+=co; local.append(binary_scores(*co)['f1'])
            self.frames.append(mean(local))
        if walk is not None:
            a=walk.astype(bool); b=walkgt==1; good=walkgt>=0; self.walk+=np.array([(a&b&good).sum(),(a&~b&good).sum(),(~a&b&good).sum()])
        if depth is not None:
            good=np.isfinite(depthgt)&(depthgt>0); self.depth_sum+=np.abs(depth[good]-depthgt[good]).sum(); self.depth_n+=good.sum()
    def result(self):
        cls={n:binary_scores(*v) for n,v in zip(ACCESS,self.counts)}; micro=binary_scores(*self.counts.sum(0)); return {'classes':cls,'macro_f1':mean([x['f1'] for x in cls.values()]),'miou':mean([x['iou'] for x in cls.values()]),'macro_precision':mean([x['precision'] for x in cls.values()]),'macro_recall':mean([x['recall'] for x in cls.values()]),'micro_iou':micro['iou'],'frame_macro_f1':mean(self.frames),'walkability':binary_scores(*self.walk),'depth_mae_m':div(self.depth_sum,self.depth_n),'annotated_frames':len(self.frames)}

class DetectionMetrics:
    def __init__(self,names): self.names=names; self.frames=[]
    def add(self,pred,gt,known_classes=None): self.frames.append((pred,np.asarray(gt).reshape(-1,5),set(range(len(self.names))) if known_classes is None else set(known_classes)))
    def class_result(self,k,thr,score=0.):
        gt={i:[g[:4] for g in a if int(g[4])==k] for i,(_,a,known) in enumerate(self.frames) if k in known}; n=sum(map(len,gt.values())); used={i:set() for i in gt}; preds=sorted([(p['score'],i,p['box']) for i,(ps,_,known) in enumerate(self.frames) if k in known for p in ps if p['class']==k and p['score']>=score],reverse=True); tp=[]; fp=[]
        for _,i,box in preds:
            choices=[(iou(box,b),j) for j,b in enumerate(gt[i]) if j not in used[i]]; best,j=max(choices,default=(0,-1)); hit=best>=thr and j>=0
            if hit:used[i].add(j)
            tp.append(int(hit)); fp.append(int(not hit))
        tc=np.cumsum(tp); fc=np.cumsum(fp); ap=None
        if n:
            rec=tc/n; pr=tc/np.maximum(tc+fc,1); ap=float(np.mean([np.max(pr[rec>=x],initial=0.) for x in np.linspace(0,1,101)]))
        return {**binary_scores(sum(tp),sum(fp),n-sum(tp)),'ap':ap,'tp':int(sum(tp)),'fp':int(sum(fp)),'fn':int(n-sum(tp))}
    def result(self,threshold=.25,score=.25):
        if not self.frames:return {'annotated_frames':0,'map50':None,'map50_95':None,'macro_f1':None,'recall':None,'classes':{}}
        cls={name:self.class_result(k,threshold,score) for k,name in enumerate(self.names)}; ap50=mean([self.class_result(k,.5)['ap'] for k in range(len(self.names))]); aps=[self.class_result(k,t)['ap'] for t in np.arange(.5,1,.05) for k in range(len(self.names))]; return {'annotated_frames':len(self.frames),'map50':ap50,'map50_95':mean(aps),'macro_f1':mean([v['f1'] for v in cls.values()]),'recall':div(sum(v['tp'] for v in cls.values()),sum(v['support'] for v in cls.values())),'classes':cls}

def event_metrics(records,refs):
    """Independent event references: each record has dataset, sequence, event_id,
    type hazard/collision, contact_time, start_time, class (hazard), optional
    cue_type, heading, and boxes [{timestamp,box} in resized coordinate space].
    Use one-to-one matching to avoid counting a warning for multiple events.
    """
    lookup=collections.defaultdict(list)
    for r in records: lookup[(r['dataset'],r['sequence'])].append(r)
    keys=set(lookup); refs=[e for e in refs if (e['dataset'],e['sequence']) in keys]; detected=0; hazard_n=0; collision_n=0; avoided=0; ttw=[]; matches=[]; used=set(); all_alerts=[]; cue_n=cue_good=0; critical_n=critical_hit=0
    for group,rr in lookup.items():
        for r in rr:
            a=r.get('audio')
            if a and a['emitted'] and a['type'] in ('hazard','collision'): all_alerts.append((group,r['timestamp'],a))
    for e in sorted(refs,key=lambda x:x['contact_time']):
        group=(e['dataset'],e['sequence']); rows=lookup[group]; kind=e['type']; contact=float(e['contact_time']); start=float(e['start_time']); is_haz=kind=='hazard'; hazard_n+=int(is_haz); collision_n+=int(not is_haz); crit=bool(e.get('critical',False)); critical_n+=int(crit); boxes=e.get('boxes',[]); hit=False
        if is_haz and boxes:
            for r in rows:
                if not start<=r['timestamp']<=contact:continue
                nearest=min(boxes,key=lambda b:abs(b['timestamp']-r['timestamp']))
                if abs(nearest['timestamp']-r['timestamp'])>e.get('box_time_tolerance',.05):continue
                if any(h.get('accepted',h['gated']) and h['class']==e['class'] and iou(h['box'],nearest['box'])>=.25 for h in r['tracks']): hit=True;break
            detected+=int(hit)
        matched=None
        for idx,(g,t,a) in enumerate(all_alerts):
            if idx in used or group!=g or not start-1<=t<=contact+1:continue
            correct=(a['type']=='hazard' and a['hazard_class']==e.get('class')) if is_haz else (a['type'] in ('collision','hazard') and (e.get('heading') is None or a['direction']==e['heading'] or a['type']=='hazard'))
            if correct: matched=(idx,t,a); break
        if matched:
            idx,t,a=matched; used.add(idx); lead=contact-t; ttw.append(lead); avoided+=int(not is_haz and lead>=1.5); critical_hit+=int(crit and lead>=0); matches.append({'event_id':e['event_id'],'dataset':e['dataset'],'sequence':e['sequence'],'lead_seconds':lead,'matched':True})
        else:matches.append({'event_id':e['event_id'],'dataset':e['dataset'],'sequence':e['sequence'],'lead_seconds':None,'matched':False})
        if 'cue_type' in e:
            cue_n+=1; cue_good+=int(matched is not None and matched[2]['type']==e['cue_type'] and ('cue_mode' not in e or matched[2]['mode']==e['cue_mode']))
    # FAR: all alerts not associated with any independent event in +/- 1s window.
    false=sum(not any(g==(e['dataset'],e['sequence']) and e['start_time']-1<=t<=e['contact_time']+1 and ((a['type']=='hazard' and e['type']=='hazard' and a['hazard_class']==e.get('class')) or (a['type']=='collision' and e['type']=='collision')) for e in refs) for g,t,a in all_alerts)
    duration=sum(max((r['timestamp'] for r in rr),default=0)-min((r['timestamp'] for r in rr),default=0) for rr in lookup.values()); boxed=sum(e['type']=='hazard' and bool(e.get('boxes')) for e in refs)
    return {'hazard_detection_rate':div(detected,boxed),'hazard_events_with_boxes':boxed,'hazard_event_count':hazard_n,'ttw_mean_seconds':mean(ttw),'ttw_matched_events':len(ttw),'open_loop_collision_warning_success':div(avoided,collision_n),'collision_event_count':collision_n,'critical_warning_recall':div(critical_hit,critical_n),'false_alert_rate':div(false,len(all_alerts)) if refs else None,'false_alerts_per_minute':div(false,duration/60) if refs else None,'cue_accuracy_independent':div(cue_good,cue_n),'reference_cue_count':cue_n,'event_matches':matches}
