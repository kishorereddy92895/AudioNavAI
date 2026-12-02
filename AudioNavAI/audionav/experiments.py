"""Research experiment orchestration, statistical aggregation and measured plots."""
from pathlib import Path
import copy, json, itertools, math
import numpy as np
from scipy import stats
from .common import read_jsonl,write_json,write_jsonl,clean
from .engine import train,run_eval,model_from_checkpoint
from .navigation import Calibration

ABLATIONS={
    'full':{},'no_temporal_gate':{'temporal_gate':False},'no_path_scoring':{'path_scoring':False},'no_calibration':{'calibration':False},'fixed_tts':{'adaptive_audio':False},'no_scheduler':{'scheduling':False},'rgb_only':{'rgb_only':True},'no_hysteresis':{'hysteresis':False},'critical_override_extension':{'critical_override':True},
}
ROBUSTNESS={
    'clean':{},'dark_0.5':{'brightness':.5},'bright_1.5':{'brightness':1.5},'noise_0.05':{'noise':.05},'blur_9':{'blur':9},'depth_noise_0.2':{'depth_noise':.2},'missing_depth_30':{'missing_depth':.3},'missing_depth_60':{'missing_depth':.6},'rgb_only':{'rgb_only':True},'occlusion_20':{'occlusion':.2},
}

def flatten(d,prefix=''):
    for k,v in d.items():
        q=f'{prefix}.{k}' if prefix else k
        if isinstance(v,dict):yield from flatten(v,q)
        elif isinstance(v,(int,float)) and not isinstance(v,bool):yield q,v

def run_matrix(kind,manifest,ckpt,out,dev='auto',dataset=None,cal=None,refs=None,limit=None):
    out=Path(out); results=[]
    specs=ABLATIONS if kind=='ablation' else ROBUSTNESS
    for name,opts in specs.items():
        r=run_eval(manifest,ckpt,out/name,'test',dataset,dev,overrides=opts if kind=='ablation' else None,calibration_path=cal,perturb=opts if kind=='robustness' else None,refs_path=refs,limit=limit); results.append({'experiment':name,**dict(flatten(r))})
    if kind=='robustness':
        r=run_eval(manifest,ckpt,out/'frame_drop_2','test',dataset,dev,calibration_path=cal,refs_path=refs,limit=limit,frame_stride=2); results.append({'experiment':'frame_drop_2',**dict(flatten(r))})
    import pandas as pd
    pd.DataFrame(results).to_csv(out/'summary.csv',index=False); return results

def five_seed(manifest,cfg,out,device='auto',dataset=None,refs=None,structural=False):
    out=Path(out); rows=[]
    if structural:cfg=copy.deepcopy(cfg); cfg['model']['structural']=False
    for seed in cfg['train']['seeds']:
        d=out/f'seed_{seed}'; cp=train(manifest,cfg,d/'train',seed,device,dataset); run_eval(manifest,cp,d/'calibration','val',dataset,device,fit_cal=True); r=run_eval(manifest,cp,d/'test','test',dataset,device,calibration_path=d/'calibration/calibration.json',refs_path=refs); rows.append({'seed':seed,**dict(flatten(r))})
    import pandas as pd
    pd.DataFrame(rows).to_csv(out/'seed_results.csv',index=False); aggregate(out/'seed_results.csv',out/'statistics.csv'); return rows

def cross_dataset(manifest,cfg,out,source,target,dev='auto',seed=0,refs=None):
    """All transfer settings separate; no target labels used for calibration."""
    out=Path(out); cp=train(manifest,cfg,out/'source_train',seed,dev,source); run_eval(manifest,cp,out/'source_cal','val',source,dev,fit_cal=True); source_cal=out/'source_cal/calibration.json'; run_eval(manifest,cp,out/'source_test','test',source,dev,calibration_path=source_cal,refs_path=refs)
    # Evaluate only tasks for which source supervision exists. Caller must check class compatibility.
    run_eval(manifest,cp,out/'zero_shot','test',target,dev,calibration_path=source_cal,refs_path=refs)
    run_eval(manifest,cp,out/'target_cal','val',target,dev,fit_cal=True); run_eval(manifest,cp,out/'target_calibrated','test',target,dev,calibration_path=out/'target_cal/calibration.json',refs_path=refs)
    cp2=train(manifest,cfg,out/'joint_train',seed,dev,list(set(source+target))); run_eval(manifest,cp2,out/'joint_cal','val',list(set(source+target)),dev,fit_cal=True); run_eval(manifest,cp2,out/'joint_target','test',target,dev,calibration_path=out/'joint_cal/calibration.json',refs_path=refs)
    write_json(out/'transfer_scope.json',{'source':source,'target':target,'warning':'Restrict interpretation to shared supervised classes/tasks. SurDis-only checkpoints have no accessibility/ordinary obstacle supervision; do not compare those outputs. Target calibration uses predictions, not labels.'})

def tune_policy(manifest,ckpt,out,dev='auto',dataset=None,cal=None,refs=None):
    """Small transparent validation-only grid. Require independent event refs for 98% constraint."""
    if not refs:raise ValueError('Policy tuning needs independent validation event references to enforce critical warning recall >=0.98')
    out=Path(out); trials=[]
    for i,(ct,ht,gate) in enumerate(itertools.product([.35,.45,.55],[.4,.5,.6],[.45,.55,.65])):
        ov={'collision_threshold':ct,'critical_threshold':ht,'track_conf':gate}; r=run_eval(manifest,ckpt,out/f'trial_{i:02d}','val',dataset,dev,overrides=ov,calibration_path=cal,refs_path=refs); e=r['navigation']['event_metrics']; recall=e.get('critical_warning_recall'); far=e.get('false_alert_rate'); path=r['navigation']['safe_path_accuracy']; score=(1-far if far is not None else 0)+ (path if path is not None else 0); trials.append({'overrides':ov,'critical_recall':recall,'far':far,'score':score,'eligible':recall is not None and recall>=.98})
    ok=[r for r in trials if r['eligible']]; best=max(ok,key=lambda r:r['score']) if ok else None; write_json(out/'tuning.json',{'trials':trials,'best':best,'status':'selected' if best else 'no candidate satisfies 98% constraint'}); return best

def aggregate(csv,out):
    import pandas as pd
    df=pd.read_csv(csv); rows=[]
    for k in df.select_dtypes(include='number').columns:
        if k=='seed':continue
        x=df[k].dropna().to_numpy(float); n=len(x)
        if not n:continue
        mu=x.mean(); sd=x.std(ddof=1) if n>1 else None; half=stats.t.ppf(.975,n-1)*sd/math.sqrt(n) if n>1 else None; rows.append({'metric':k,'n':n,'mean':mu,'sd':sd,'ci95_low':mu-half if half is not None else None,'ci95_high':mu+half if half is not None else None})
    pd.DataFrame(rows).to_csv(out,index=False)

def paired(a,b,metrics,out):
    """Paired session-level Wilcoxon; Holm correction; matched-pairs rank biserial."""
    import pandas as pd
    da=pd.DataFrame(read_jsonl(a)); db=pd.DataFrame(read_jsonl(b)); keys=['dataset','sequence']; df=da.merge(db,on=keys,suffixes=('_a','_b'),validate='one_to_one'); rows=[]
    for k in metrics:
        pair=df[[k+'_a',k+'_b']].dropna().to_numpy(float); d=pair[:,0]-pair[:,1]; nz=d[d!=0]; n=len(d)
        if not n:continue
        if not len(nz): p=1.; effect=0.
        else:
            p=float(stats.wilcoxon(d,alternative='two-sided',zero_method='wilcox').pvalue); ranks=stats.rankdata(abs(nz)); effect=float(ranks[nz>0].sum()-ranks[nz<0].sum())/ranks.sum()
        rows.append({'metric':k,'paired_n':n,'mean_difference':d.mean(),'p':p,'rank_biserial':effect})
    running=0.
    for i,j in enumerate(sorted(range(len(rows)),key=lambda j:rows[j]['p'])): running=max(running,min(1.,(len(rows)-i)*rows[j]['p'])); rows[j]['p_holm']=running
    pd.DataFrame(rows).to_csv(out,index=False)

def figures(run,out):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    import pandas as pd
    run=Path(run); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    def save(fig,name):fig.tight_layout(); fig.savefig(out/(name+'.png'),dpi=600,bbox_inches='tight'); fig.savefig(out/(name+'.pdf'),bbox_inches='tight'); plt.close(fig)
    if (run/'history.json').exists():
        a=pd.DataFrame(json.loads((run/'history.json').read_text())); fig,ax=plt.subplots(figsize=(6,3.5)); ax.plot(a.epoch,a.train_loss,'o-',label='Training'); ax.plot(a.epoch,a.val_loss,'s-',label='Validation'); ax.set(xlabel='Epoch',ylabel='Multi-task loss'); ax.legend(); save(fig,'training_loss')
    if (run/'metrics.json').exists():
        r=json.loads((run/'metrics.json').read_text()); cls=r['perception']['classes']; names=list(cls); vals=[cls[x]['f1'] for x in names]; iou=[cls[x]['iou'] for x in names]; fig,ax=plt.subplots(figsize=(7,3.8)); x=np.arange(len(names)); ax.bar(x-.18,[np.nan if v is None else v for v in vals],.36,label='F1'); ax.bar(x+.18,[np.nan if v is None else v for v in iou],.36,label='IoU'); ax.set_xticks(x,names,rotation=25,ha='right'); ax.set(ylabel='Score',ylim=(0,1)); ax.legend(); save(fig,'accessibility_metrics')
        hz=r['hazard_detection']['classes'];
        if hz:
            fig,ax=plt.subplots(figsize=(6,3.5)); names=list(hz); ax.bar(names,[np.nan if hz[x]['f1'] is None else hz[x]['f1'] for x in names]); ax.tick_params(axis='x',rotation=25); ax.set(ylabel='F1',ylim=(0,1)); save(fig,'hazard_f1')
    if (run/'frames.jsonl').exists():
        a=pd.DataFrame(read_jsonl(run/'frames.jsonl')); a=a[(a.dataset==a.dataset.iloc[0])&(a.sequence==a.sequence.iloc[0])]; fig,ax=plt.subplots(figsize=(7,3.5));
        for k in ['risk','hazard_severity','reliability']:ax.plot(a.timestamp,a[k],label=k.replace('_',' '));
        ax.set(xlabel='Sequence time (s)' if bool(a.time_valid.iloc[0]) else 'Frame index',ylabel='Normalised score',ylim=(0,1)); ax.legend(); save(fig,'risk_timeline')
        cues=[x for x in a.audio if x and x['emitted']]; fig,ax=plt.subplots(figsize=(7,3));
        for q in cues:ax.barh(q['priority'],q['duration'],left=q['timestamp'],height=.5)
        ax.set(yticks=[1,2,3],yticklabels=['Routine','Collision / unknown','Hazard'],xlabel='Sequence time (s)'); save(fig,'cue_timeline')
    if (run/'summary.csv').exists():
        a=pd.read_csv(run/'summary.csv'); k='perception.macro_f1';
        if k in a:
            fig,ax=plt.subplots(figsize=(7,4)); ax.barh(a.experiment,a[k]); ax.set(xlabel='Macro-F1',xlim=(0,1)); save(fig,'experiment_comparison')
