"""Optional deployment export; no claims of measured Jetson performance."""
import json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .engine import model_from_checkpoint
from .common import device,write_json

class ExportWrapper(nn.Module):
    def __init__(self,m):super().__init__(); self.m=m
    def forward(self,rgb,depth,present):
        o=self.m(rgb,depth,present); return (o['seg'],o['walk'],o['depth'],o['structural'],*[z for levels in (o['obs'],o['haz']) for l in levels for z in l])

def export_onnx(checkpoint,out):
    try:import onnx; import onnxruntime as ort
    except ImportError as e:raise RuntimeError('Install requirements-deploy.txt first') from e
    m,ck=model_from_checkpoint(checkpoint,torch.device('cpu')); w=ExportWrapper(m).eval(); s=ck['config']['model']['size']; x=(torch.rand(1,3,s,s),torch.rand(1,1,s,s),torch.ones(1)); names=['seg','walk','depth_m','structural']+[f'{head}_{level}_{part}' for head in ('obs','haz') for level in (8,16,32) for part in ('cls','box','center')]; p=Path(out); p.parent.mkdir(parents=True,exist_ok=True); torch.onnx.export(w,x,str(p),input_names=['rgb','depth','present'],output_names=names,opset_version=17,dynamo=False); onnx.checker.check_model(onnx.load(p)); sess=ort.InferenceSession(str(p),providers=['CPUExecutionProvider']); y=sess.run(None,{k:v.numpy() for k,v in zip(['rgb','depth','present'],x)}); truth=w(*x); err=max(float(np.max(np.abs(a-b.detach().numpy()))) for a,b in zip(y,truth)); ok=all(np.allclose(a,b.detach().numpy(),rtol=1e-3,atol=1e-3) for a,b in zip(y,truth)); write_json(p.with_suffix('.validation.json'),{'max_abs_error':err,'allclose':ok,'opset':17});
    if not ok:raise RuntimeError('ONNX parity check failed')

def benchmark(checkpoint,out,devname='auto',warmup=20,repeats=100):
    dev=device(devname); m,ck=model_from_checkpoint(checkpoint,dev); s=ck['config']['model']['size']; x=(torch.rand(1,3,s,s,device=dev),torch.rand(1,1,s,s,device=dev),torch.ones(1,device=dev)); times=[]
    if dev.type=='cuda':torch.cuda.reset_peak_memory_stats()
    def sync():
        if dev.type=='cuda':torch.cuda.synchronize()
    with torch.no_grad():
        for _ in range(warmup):m(*x)
        sync()
        for _ in range(repeats):
            t=time.perf_counter(); m(*x); sync(); times.append(time.perf_counter()-t)
    r={'device':torch.cuda.get_device_name(dev) if dev.type=='cuda' else str(dev),'input_size':s,'model_params':sum(p.numel() for p in m.parameters()),'batch':1,'warmup':warmup,'repeats':repeats,'network_only_fps':1/np.mean(times),'network_latency_ms_mean':np.mean(times)*1000,'network_latency_ms_p95':np.percentile(times,95)*1000,'peak_cuda_memory_bytes':torch.cuda.max_memory_allocated() if dev.type=='cuda' else None,'scope':'model forward only; excludes preprocessing, tracking, audio and disk I/O'}; write_json(out,r); print(json.dumps(r,default=float)); return r
