import math, json, copy
from pathlib import Path
import numpy as np
import pytest
import torch
from scipy.io import wavfile
from audionav.common import config,ROOT,write_jsonl
from audionav.data import NavDataset,collate,audit,load_depth
from audionav.prepare import fixture,surdis,sanpo_index
from audionav.model import AudioNavNet,multitask_loss,decode
from audionav.navigation import Tracker,Navigation,Calibration,ttc,corridors
from audionav.audio import CueScheduler,cue_parameters,render_audio
from audionav.metrics import SegMetrics,DetectionMetrics,event_metrics

@pytest.fixture
def c():return config(ROOT/'configs/smoke.yaml')

@pytest.fixture
def manifest(tmp_path):
    m=tmp_path/'manifest.jsonl'; fixture(m,4); return m

def test_split_and_loading(manifest,c):
    r=audit(manifest); assert not r['errors'] and r['frames']==16
    ds=NavDataset(manifest,c,'train'); b=collate([ds[0],ds[1]]); assert b['rgb'].shape==(2,3,64,64); assert b['depth_valid'].any(); assert b['targets'][0]['haz_valid']

def test_split_leakage(manifest):
    from audionav.common import read_jsonl
    rows=read_jsonl(manifest); rows[0]['split']='test'; write_jsonl(manifest,rows); assert any('leakage' in e for e in audit(manifest)['errors'])

def test_depth_units(tmp_path):
    p=tmp_path/'d.npy'; np.save(p,np.array([[20.,0.],[10.,5.]])); a=load_depth({'depth':str(p),'depth_encoding':'disparity','baseline_m':.2,'fx':100}); assert np.allclose(a,[[1,0],[2,4]])
    with pytest.raises(ValueError):load_depth({'depth':str(p),'depth_encoding':'disparity'})

def test_model_and_loss(manifest,c):
    torch.set_num_threads(2); ds=NavDataset(manifest,c,'train'); b=collate([ds[0],ds[1]]); m=AudioNavNet(c['model']); out=m(b['rgb'],b['depth'],b['present']); assert out['seg'].shape==(2,6,64,64); assert out['depth'].min()>=.3; l,parts=multitask_loss(out,b,c['train']['loss_weights']); assert torch.isfinite(l) and parts['haz']>0; l.backward(); assert any(p.grad is not None for p in m.parameters()); m.eval();
    with torch.no_grad():
        z=m(b['rgb'],b['depth'],torch.zeros(2)); assert torch.isfinite(z['seg']).all(); assert len(decode(z['haz'],64,.03))==2

def test_missing_labels(manifest,c):
    ds=NavDataset(manifest,c,'train'); b=collate([ds[0],ds[1]]); b['seg'].fill_(255);b['walk'].fill_(-1);b['depth_valid'].fill_(False)
    for t in b['targets']:t['obs_valid']=False;t['haz_valid']=False
    m=AudioNavNet(c['model']).eval(); o=m(b['rgb'],b['depth'],b['present']); l,_=multitask_loss(o,b,c['train']['loss_weights']); assert float(l.detach())==0

def test_ttc():
    assert ttc(2,3,.5)==1.; assert math.isinf(ttc(3,2,.5)); assert math.isinf(ttc(2,2,1.)); assert math.isinf(ttc(2,3,0))

def test_tracker(c):
    tr=Tracker(c['inference']); d=np.full((64,64),2.); det=[{'class':0,'score':.9,'box':[20,30,40,50]}]; assert not tr.update(det,d,0)[0]['gated'];tr.update(det,d,.1); a=tr.update(det,d,.2)[0];assert a['gated'] and a['consistency']==.6
    a=tr.update(det,np.ones_like(d),.3)[0];assert a['ttc']<.2
    new=tr.update([{'class':1,'score':.95,'box':[20,30,40,50]}],d,.4)[0];assert new['id']!=a['id'] and math.isinf(new['ttc'])

def test_calibration():
    a=Calibration.fit([{'mode':'rgb','raw_components':[.1,.2,.3]},{'mode':'rgb','raw_components':[.5,.4,.3]}]); q=a.transform('rgb',[.3,.3,.3]); assert np.allclose(q,[.5,.5,.3]); assert np.allclose(a.transform('rgbd',[.1,.2,.3]),[.1,.2,.3])

def test_corridor(c):
    walk=np.zeros((64,64),bool);walk[20:,12:52]=1; z=np.zeros_like(walk);d=np.full((64,64),2.); cs=corridors(walk,z,z,d,50,32,c['inference']);assert cs and all(x.width>0 for x in cs);assert not corridors(walk,z,z,d,float('nan'),32,c['inference'])

def state(t,**kw):
    r={'timestamp':t,'critical':False,'collision':False,'uncertain':False,'heading':-20.,'width':1.,'distance':2.,'ttc':math.inf,'risk':.1,'hazard_severity':0.,'reliability':.9,'complexity':.1,'hazard_class':None,'hazard_id':None,'obstacle_id':None};r.update(kw);return r

def test_priority_and_suppression(c):
    s=CueScheduler(c['inference']); a=s.step(state(0));assert a['emitted'] and a['priority']==1; b=s.step(state(.1,critical=True,hazard_class=0,hazard_id=1,hazard_severity=.8));assert b['emitted'] and b['interrupted'] and b['mode']=='tone_tts' and a['duration']==pytest.approx(.1); assert not s.step(state(.2,critical=True,hazard_class=0,hazard_id=1,hazard_severity=.8))['emitted']

def test_hysteresis(c):
    s=CueScheduler(c['inference']);assert s.step(state(0,collision=True,ttc=2.,risk=.45))['priority']==2; assert s.step(state(.1))['priority']==2;assert s.step(state(.7))['priority']==1

def test_tone_and_speech(tmp_path,c):
    s=CueScheduler(c['inference']);a=s.step(state(0)); path=tmp_path/'tone.wav';r=render_audio(s.actions,path,c['inference']);sr,x=wavfile.read(path);assert x.ndim==2 and x.shape[1]==2 and np.abs(x).max()>0;assert np.abs(x[:,0].astype(float)).sum()>np.abs(x[:,1].astype(float)).sum()
    import shutil
    if shutil.which('espeak') or shutil.which('espeak-ng'):
        s=CueScheduler(c['inference']); s.step(state(0,critical=True,hazard_class=0,hazard_id=1,hazard_severity=.8)); r=render_audio(s.actions,tmp_path/'speech.wav',c['inference']);assert r['peak']>0

def test_metrics():
    m=SegMetrics();p=np.array([[0,2],[5,255]]);m.add(p,p);assert m.result()['macro_f1']==1.;d=DetectionMetrics(['h']);d.add([{'box':[1,1,9,9],'class':0,'score':.9}],[[1,1,9,9,0]]);assert d.result()['map50']==1.

def test_event_reference():
    refs=[{'dataset':'d','sequence':'s','event_id':'e','type':'hazard','start_time':0.,'contact_time':3.,'class':0,'critical':True,'boxes':[{'timestamp':1.,'box':[1,1,9,9]}]}]; rec=[{'dataset':'d','sequence':'s','timestamp':1.,'tracks':[{'gated':True,'class':0,'box':[1,1,9,9]}],'audio':{'emitted':True,'type':'hazard','hazard_class':0,'direction':'straight','mode':'tone_tts'}}]; r=event_metrics(rec,refs);assert r['hazard_detection_rate']==1. and r['ttw_mean_seconds']==2. and r['critical_warning_recall']==1.

def test_surdis_layout(tmp_path):
    import cv2
    root=tmp_path/'surdis'; ann=root/'annotation_files/COCO_JSON';ann.mkdir(parents=True); images=[]
    for part,seq in [('trainset',1),('trainset',2),('testset',3)]:
        a=root/'bitmap_stereo_images'/part/'left-image-folder'/f'left_{seq}';a.mkdir(parents=True);cv2.imwrite(str(a/'l_img_1.bmp'),np.zeros((12,16),np.uint8)); b=root/'depth_maps'/part/f'depth_{seq}';b.mkdir(parents=True);np.save(b/'map_1.npy',np.ones((12,16),np.float32));images.append({'id':seq,'file_name':f'{part}/left_{seq}/l_img_1.bmp'})
    (ann/'all.json').write_text(json.dumps({'images':images,'categories':[{'id':1,'name':'down_steps'}],'annotations':[{'image_id':i,'category_id':1,'bbox':[1,2,3,4]} for i in [1,2,3]]}));p=tmp_path/'manifest.jsonl';assert surdis(root,p,'meters',10,fps=10)==3;from audionav.common import read_jsonl; rows=read_jsonl(p);assert len([r for r in rows if r['split']=='test'])==1 and rows[0]['haz']==[[1,2,4,6,0]]

def test_sanpo_layout(tmp_path):
    import cv2
    root=tmp_path/'sanpo'; sess=root/'session0';
    for k in ['left','depth_maps','segmentation_masks']:(sess/k).mkdir(parents=True)
    im=np.zeros((12,16,3),np.uint8);cv2.imwrite(str(sess/'left/0001.png'),im);np.savez(sess/'depth_maps/0001.npz',depth=np.ones((12,16)));mask=np.full((12,16),3,np.uint8);mask[3:8,4:9]=12;cv2.imwrite(str(sess/'segmentation_masks/0001.png'),mask);tax=tmp_path/'tax.json';tax.write_text(json.dumps({'accessibility':{'3':0,'12':2},'obstacles':{'12':0}}));m=tmp_path/'manifest.jsonl';assert sanpo_index(root,m,'sanpo-real',tax,10,10,depth_key='depth')==1;from audionav.common import read_jsonl;r=read_jsonl(m)[0];assert r['obs']==[[4,3,9,8,0]]

def test_partial_detection_supervision():
    m=DetectionMetrics(['down','up','unknown']);m.add([{'box':[1,1,9,9],'class':0,'score':.9},{'box':[2,2,5,5],'class':2,'score':.9}],[[1,1,9,9,0]],known_classes=[0,1]);r=m.result();assert r['classes']['unknown']['fp']==0 and r['classes']['unknown']['f1'] is None

def test_project_reference():
    from audionav.references import project_reference
    a,h=project_reference([[0,1,2],[0,1,4]],np.eye(4),50,50,32,32,.6,(64,64));assert a.any() and h==0.
