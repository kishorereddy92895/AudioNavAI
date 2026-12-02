"""Training, validation, held-out inference and experiment provenance."""
import copy, json, math, time, hashlib, platform, warnings
from pathlib import Path
import numpy as np
import cv2
import torch
from torch.utils.data import DataLoader
from .common import config,seed_all,device,write_json,write_jsonl,read_jsonl,HAZARDS,OBSTACLES,ACCESS,clean
from .data import NavDataset,collate,audit
from .model import AudioNavNet,multitask_loss,decode
from .navigation import Navigation,Calibration,mask_iou
from .audio import CueScheduler,FixedVoicePolicy,render_audio,heading_class
from .metrics import SegMetrics,DetectionMetrics,event_metrics,mean,div

def model_from_checkpoint(path,dev):
    ck=torch.load(path,map_location=dev,weights_only=False); c=copy.deepcopy(ck['config']); c['model']['pretrained']=False; m=AudioNavNet(c['model']); m.load_state_dict(ck['model']); m.to(dev).eval(); return m,ck

def batch_to(b,dev):return {k:v.to(dev,non_blocking=True) if torch.is_tensor(v) else v for k,v in b.items()}

def loader(ds,c,train=False,seed=0):
    return DataLoader(ds,batch_size=c['train']['batch'],shuffle=train,num_workers=c['train']['workers'],pin_memory=torch.cuda.is_available(),collate_fn=collate,generator=torch.Generator().manual_seed(seed),drop_last=False)

def save_checkpoint(path,m,opt,sched,scaler,epoch,best,stale,c,seed,manifest,history):
    torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'scaler':scaler.state_dict(),'epoch':epoch,'best':best,'stale':stale,'config':c,'seed':seed,'manifest_sha256':hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),'history':history,'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state(),'python_rng':__import__('random').getstate(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},path)

@torch.no_grad()
def perception_validation(m,dl,c,dev):
    m.eval(); seg=SegMetrics(); obs=DetectionMetrics(OBSTACLES); haz=DetectionMetrics(HAZARDS); losses=[]; ic=c['inference']; size=c['model']['size']
    for b in dl:
        b=batch_to(b,dev); out=m(b['rgb'],b['depth'],b['present']); l,_=multitask_loss(out,b,c['train']['loss_weights']); losses.append(float(l)); po=decode(out['obs'],size,.03,ic['nms_threshold'],ic['max_boxes']); ph=decode(out['haz'],size,.03,ic['nms_threshold'],ic['max_boxes']); sp=out['seg'].argmax(1).cpu().numpy(); wp=out['walk'].sigmoid().cpu().numpy()[:,0]>=ic['walk_threshold']; dp=out['depth'].cpu().numpy()[:,0]
        for i,t in enumerate(b['targets']):
            seg.add(sp[i],b['seg'][i].cpu().numpy(),wp[i],b['walk'][i,0].cpu().numpy(),dp[i],b['metric'][i,0].cpu().numpy());
            if t['obs_valid']:obs.add(po[i],t['obs'].numpy(),t.get('obs_known_classes'))
            if t['haz_valid']:haz.add(ph[i],t['haz'].numpy(),t.get('haz_known_classes'))
    return {'loss':mean(losses),'seg':seg.result(),'obs':obs.result(.5,ic['score_threshold']),'haz':haz.result(.25,ic['score_threshold'])}

def train(manifest,c,out,seed=0,devname='auto',dataset=None,resume=None):
    seed_all(seed); dev=device(devname); out=Path(out); out.mkdir(parents=True,exist_ok=True); audit_report=audit(manifest); write_json(out/'data_audit.json',audit_report)
    if audit_report['errors']: raise ValueError(audit_report['errors'][:5])
    tr=NavDataset(manifest,c,'train',dataset,c['data']['augment']); va=NavDataset(manifest,c,'val',dataset); tc=c['train']; vdl=loader(va,c); model=AudioNavNet(c['model']).to(dev); opt=torch.optim.AdamW(model.parameters(),lr=tc['lr'],weight_decay=tc['weight_decay']); epochs=tc['epochs']; warm=tc['warmup']; sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda e:(e+1)/max(1,warm) if e<warm else .5*(1+math.cos(math.pi*min(1,(e-warm)/max(1,epochs-warm))))); amp=bool(tc['amp'] and dev.type=='cuda'); scaler=torch.cuda.amp.GradScaler(enabled=amp); best=-math.inf; stale=0; start=0; hist=[]
    if resume:
        ck=torch.load(resume,map_location=dev,weights_only=False)
        if ck['manifest_sha256']!=hashlib.sha256(Path(manifest).read_bytes()).hexdigest(): raise ValueError('Manifest changed since checkpoint')
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); sch.load_state_dict(ck['scheduler']); scaler.load_state_dict(ck['scaler']); start=ck['epoch']+1; best=ck['best']; stale=ck['stale']; hist=ck['history']; torch.set_rng_state(ck['torch_rng'].cpu()); np.random.set_state(ck['numpy_rng']); __import__('random').setstate(ck['python_rng']);
        if dev.type=='cuda' and ck.get('cuda_rng'): torch.cuda.set_rng_state_all(ck['cuda_rng'])
    write_json(out/'run_config.json',{'config':c,'dataset_filter':dataset,'seed':seed,'device':str(dev),'torch':torch.__version__,'python':platform.python_version(),'parameters':sum(p.numel() for p in model.parameters()),'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'fixture':any(r.get('fixture') for r in tr.rows),'manifest_sha256':hashlib.sha256(Path(manifest).read_bytes()).hexdigest()});
    for ep in range(start,epochs):
        model.train(); dl=loader(tr,c,True,seed+ep); opt.zero_grad(set_to_none=True); ls=[]; t0=time.perf_counter(); accum=tc['accumulation']
        for j,b in enumerate(dl):
            b=batch_to(b,dev)
            # EfficientNet BatchNorm may fail on B=1 with stride-32 1x1 images; full profile is 256.
            with torch.autocast(device_type=dev.type,enabled=amp): outm=model(b['rgb'],b['depth'],b['present']); loss,_=multitask_loss(outm,b,tc['loss_weights'])
            if not torch.isfinite(loss):raise RuntimeError('Non-finite loss')
            group=min(accum,len(dl)-(j//accum)*accum); scaler.scale(loss/group).backward(); ls.append(float(loss.detach()))
            if (j+1)%accum==0 or j+1==len(dl):
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),10.); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        v=perception_validation(model,vdl,c,dev); weights=tc['checkpoint_weights']; vals=[v['seg']['macro_f1'],v['seg']['miou'],v['haz']['recall'],v['obs']['macro_f1']]; pairs=[(w,x) for w,x in zip(weights,vals) if x is not None]; score=sum(w*x for w,x in pairs)/sum(w for w,x in pairs) if pairs else -v['loss']; sch.step(); improved=score>best+1e-7
        if improved: best=score; stale=0
        else: stale+=1
        row={'epoch':ep+1,'train_loss':mean(ls),'val_loss':v['loss'],'val_score':score,'val_macro_f1':v['seg']['macro_f1'],'val_miou':v['seg']['miou'],'val_hazard_recall':v['haz']['recall'],'val_obstacle_f1':v['obs']['macro_f1'],'lr_next':opt.param_groups[0]['lr'],'elapsed_seconds':time.perf_counter()-t0}; hist.append(row); print(json.dumps(clean(row)),flush=True)
        save_checkpoint(out/'latest.pt',model,opt,sch,scaler,ep,best,stale,c,seed,manifest,hist)
        if improved:save_checkpoint(out/'best.pt',model,opt,sch,scaler,ep,best,stale,c,seed,manifest,hist)
        write_json(out/'history.json',hist); write_json(out/'validation.json',v)
        if stale>=tc['patience']: break
    return out/'best.pt'

@torch.no_grad()
def run_eval(manifest,checkpoint,out,split='test',dataset=None,devname='auto',overrides=None,calibration_path=None,fit_cal=False,perturb=None,refs_path=None,render=False,limit=None,frame_stride=1,external_predictions=None):
    dev=device(devname); m,ck=model_from_checkpoint(checkpoint,dev); c=copy.deepcopy(ck['config']); c['model']['pretrained']=False
    if overrides:c['inference'].update(overrides)
    if fit_cal and split not in ('train','val'):raise ValueError('Calibration on test data is forbidden')
    if fit_cal:c['inference']['calibration']=False
    if c['inference'].get('fixed_voice_baseline'):c['inference'].update(adaptive_audio=False,scheduling=False,hysteresis=False,temporal_gate=False)
    ic=c['inference']; perturb=dict(perturb or {});
    if ic['rgb_only']: perturb['rgb_only']=True
    ds=NavDataset(manifest,c,split,dataset,perturb=perturb); out=Path(out); out.mkdir(parents=True,exist_ok=True); cal=Calibration(json.loads(Path(calibration_path).read_text())) if calibration_path else Calibration(); nav=None; scheduler=None; group=None; seg=SegMetrics(); obs=DetectionMetrics(OBSTACLES); haz=DetectionMetrics(HAZARDS); records=[]; durations=[]; corridor_correct=[]; heading_correct=[]; cue_matches=[]; actions=[]; overlay_paths=[]; reference_heading=[]; per_group={}; frame_n=0; prev_time=None; first_time=0.; ext=external_predictions or {}; ext_mode=external_predictions is not None
    def finish_group():
        if group is None:return
        if render and scheduler:
            folder=out/'sequences'/f'{len(per_group):04d}_{group[0]}'; folder.mkdir(parents=True,exist_ok=True); summary=render_audio(scheduler.actions,folder/'guidance.wav',ic,seconds=(prev_time or 0)+.1); write_json(folder/'audio_info.json',summary); write_json(folder/'cues.json',scheduler.actions)
        if scheduler: actions.extend([{**a,'dataset':group[0],'sequence':group[1]} for a in scheduler.actions])
    for i in range(0,len(ds)):
        if i%frame_stride:continue
        if limit is not None and frame_n>=limit:break
        item=ds[i]; b=collate([item]); b=batch_to(b,dev); meta=item['meta']; g=(meta['dataset'],meta['sequence']); valid_time=meta.get('time_unit')=='seconds'; t=float(meta['timestamp']);
        if group!=g:
            finish_group(); group=g; nav=Navigation(ic,cal); scheduler=(FixedVoicePolicy(ic) if ic.get('fixed_voice_baseline') else CueScheduler(ic)) if valid_time else None; first_time=t; prev_time=0.; per_group[g]={'frames':0,'seg':SegMetrics(),'haz':DetectionMetrics(HAZARDS),'corridor':[],'heading':[]}
        timestamp=t-first_time; prev_time=timestamp; s=c['model']['size']; time0=time.perf_counter()
        if ext_mode:
            key=(g[0],g[1],t)
            if key not in ext:raise ValueError(f'External prediction missing for {key}')
            p=ext[key]; sp=p['seg']; wp=p['walk']; dp=p.get('depth',np.zeros_like(sp,dtype=float)); op=p.get('obs',[]); hp=p.get('haz',[]); structural=np.zeros_like(sp,dtype=float); confidence=p.get('confidence',.5)
        else:
            if dev.type=='cuda':torch.cuda.synchronize()
            o=m(b['rgb'],b['depth'],b['present']);
            if dev.type=='cuda':torch.cuda.synchronize()
            sp=o['seg'][0].argmax(0).cpu().numpy(); prob=o['walk'][0,0].sigmoid().cpu().numpy(); wp=prob>=ic['walk_threshold']; confidence=float(np.maximum(prob,1-prob).mean()); dp=o['depth'][0,0].cpu().numpy(); op=decode(o['obs'],s,.03,ic['nms_threshold'],ic['max_boxes'])[0]; hp=decode(o['haz'],s,.03,ic['nms_threshold'],ic['max_boxes'])[0]; structural=o['structural'][0,0].cpu().numpy()
        po=[p for p in op if p['score']>=ic['score_threshold']]; ph=[p for p in hp if p['score']>=ic['score_threshold']]; d=item['sensor'][0].numpy(); present=bool(item['present']); mode='rgbd' if present else 'rgb'; dep=d if present else dp; n=nav.step(wp,sp,po,ph,dep,meta['fx'],meta['cx'],timestamp,mode,valid_time,confidence); a=scheduler.step(n) if scheduler else None; dt=time.perf_counter()-time0; durations.append(dt); frame_n+=1; groupstat=per_group[g]; groupstat['frames']+=1
        gt=item['seg'].numpy(); walkgt=item['walk'][0].numpy(); md=item['metric'][0].numpy(); depth_pred=dp if not ext_mode or 'depth' in p else None; seg.add(sp,gt,wp,walkgt,depth_pred,md); groupstat['seg'].add(sp,gt,wp,walkgt,depth_pred,md); targets=item['targets'];
        if targets['obs_valid']:obs.add(op,targets['obs'].numpy(),targets.get('obs_known_classes'))
        if targets['haz_valid']:haz.add(hp,targets['haz'].numpy(),targets.get('haz_known_classes')); groupstat['haz'].add(hp,targets['haz'].numpy(),targets.get('haz_known_classes'))
        ref=meta.get('heading_ref');
        if item['corridor_valid'] and ref is not None:
            hit=mask_iou(n['corridor'],item['corridor'])>.5 and abs(n['heading']-float(ref))<10 and not n['uncertain']; corridor_correct.append(hit); groupstat['corridor'].append(hit); reference_heading.append(abs(n['heading']-float(ref)))
        if ref is not None and a and a['emitted'] and a['type']=='direction':
            h=heading_class(float(ref))==a['direction']; heading_correct.append(h); groupstat['heading'].append(h)
        if meta.get('cue_ref') and a and a['emitted']:
            q=meta['cue_ref']; cue_matches.append(a['type']==q['type'] and ('class' not in q or q['class']==a['hazard_class']) and ('mode' not in q or q['mode']==a['mode']))
        log={k:v for k,v in n.items() if k not in ('corridor','free_mask','walk_mask')}; log.update({'dataset':g[0],'sequence':g[1],'timestamp':timestamp,'source_timestamp':t,'time_valid':valid_time,'frame':i,'audio':a,'processing_seconds':dt}); records.append(log)
        if render and (frame_n<=120 or frame_n%20==0):
            folder=out/'overlays'; folder.mkdir(exist_ok=True); img=(item['rgb'].numpy().transpose(1,2,0)*255).astype(np.uint8); img=cv2.cvtColor(img,cv2.COLOR_RGB2BGR); overlay=img.copy(); overlay[n['free_mask']]=[30,150,30]; overlay[n['corridor']]=[220,150,30]; vis=cv2.addWeighted(img,.65,overlay,.35,0); 
            for pred,color in [(po,(0,180,255)),(ph,(20,20,230))]:
                for p in pred:
                    x1,y1,x2,y2=map(int,p['box']); cv2.rectangle(vis,(x1,y1),(x2,y2),color,1)
            cv2.putText(vis,f'R={n["risk"]:.2f} {a["type"] if a else "no timing"}',(4,14),cv2.FONT_HERSHEY_SIMPLEX,.36,(255,255,255),1,cv2.LINE_AA); path=folder/f'{frame_n:06d}.png'; cv2.imwrite(str(path),vis); overlay_paths.append(str(path))
            if frame_n==1:cv2.imwrite(str(out/'structural.png'),np.uint8(np.clip(structural,0,1)*255)); np.save(out/'predicted_depth.npy',dp)
    finish_group();
    # Each group resets to relative timestamps; event references must use relative seconds.
    refs=read_jsonl(refs_path) if refs_path else []; ev=event_metrics([r for r in records if r['time_valid']],refs) if refs_path else {'status':'unavailable: independent event references not supplied','hazard_detection_rate':None,'ttw_mean_seconds':None,'open_loop_collision_warning_success':None,'false_alert_rate':None,'cue_accuracy_independent':None,'critical_warning_recall':None};
    if fit_cal: write_json(out/'calibration.json',Calibration.fit(records).stats)
    group_rows=[]
    for (d,g),v in per_group.items(): group_rows.append({'dataset':d,'sequence':g,'frames':v['frames'],'macro_f1':v['seg'].result()['macro_f1'],'miou':v['seg'].result()['miou'],'hazard_recall':v['haz'].result(.25,ic['score_threshold'])['recall'],'safe_path_accuracy':mean(v['corridor']),'direction_accuracy':mean(v['heading'])})
    emitted=[r['audio'] for r in records if r['audio'] and r['audio']['emitted']]; redundant=0; last_by={}
    for r in records:
        a=r['audio'];
        if not a or not a['emitted']:continue
        g=(r['dataset'],r['sequence']); last=last_by.get(g)
        if last and last['signature']==a['signature'] and a['timestamp']-last['timestamp']<ic['repeat']: redundant+=1
        last_by[g]=a
    result={'split':split,'dataset_filter':dataset,'frames':frame_n,'fixture':any(r.get('fixture') for r in ds.rows),'checkpoint':str(checkpoint),'seed':ck['seed'],'model_params':sum(p.numel() for p in m.parameters()),'perception':seg.result(),'obstacle_detection':obs.result(.5,ic['score_threshold']),'hazard_detection':haz.result(.25,ic['score_threshold']),'navigation':{'safe_path_accuracy':mean(corridor_correct),'reference_corridor_frames':len(corridor_correct),'heading_mae_deg':mean(reference_heading),'direction_cue_accuracy':mean(heading_correct),'direction_cue_count':len(heading_correct),'event_metrics':ev},'audio':{'cue_accuracy_frame_reference':mean(cue_matches),'cue_reference_count':len(cue_matches),'emitted_cues':len(emitted),'suppressed_candidates':sum(r['audio'] is not None and not r['audio']['emitted'] for r in records),'redundant_cue_rate_proxy':div(redundant,len(emitted)),'actual_audio_latency_ms':None,'note':'Offline scheduled onset; actual speaker latency requires hardware loopback.'},'runtime':{'device':str(dev),'processing_ms_mean':float(np.mean(durations))*1000,'processing_fps':frame_n/sum(durations),'excludes_file_io_and_audio_render':True},'calibration_modes':list(cal.stats),'overrides':overrides or {},'perturbation':perturb,'external_perception':ext_mode,'limitations':['Open-loop research only. No real-world collision avoidance or user cognitive-load claims.','Cue timing uses recorded seconds; frame-index-only sessions skip scheduling.','Only explicitly supplied independent annotations contribute reference metrics.']}
    write_json(out/'metrics.json',result); write_jsonl(out/'frames.jsonl',records); write_jsonl(out/'cues.jsonl',actions); write_jsonl(out/'sessions.jsonl',group_rows); write_json(out/'evaluation_config.json',c); print(json.dumps(clean({'frames':frame_n,'perception_f1':result['perception']['macro_f1'],'hazard_map50':result['hazard_detection']['map50'],'safe_path_accuracy':result['navigation']['safe_path_accuracy'],'output':str(out),'fixture':result['fixture']})),flush=True); return result
