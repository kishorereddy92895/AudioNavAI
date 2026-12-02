"""Single command-line entry point."""
import argparse,json,sys
from pathlib import Path
import torch
from .common import config,write_json,write_jsonl
from . import prepare
from .data import audit
from .engine import train,run_eval
from . import experiments as exp

def main(argv=None):
    p=argparse.ArgumentParser(prog='AudioNavAI',description='Offline research implementation; not for real-world navigation.'); p.add_argument('--threads',type=int,default=4); sub=p.add_subparsers(dest='command',required=True)
    def add(name):return sub.add_parser(name)
    def cfg(q):q.add_argument('--config'); q.add_argument('--device',default='auto')
    def data(q):q.add_argument('--manifest',required=True); q.add_argument('--dataset',nargs='+')
    def out(q):q.add_argument('--out',required=True)
    def eval_args(q):data(q); q.add_argument('--checkpoint',required=True); out(q); q.add_argument('--device',default='auto'); q.add_argument('--calibration'); q.add_argument('--refs'); q.add_argument('--limit',type=int)
    q=add('fixture'); out(q); q.add_argument('--frames',type=int,default=8)
    q=add('prepare-surdis'); q.add_argument('--root',required=True);out(q);q.add_argument('--encoding',choices=['meters','millimeters','disparity'],required=True);q.add_argument('--fx',type=float,required=True);q.add_argument('--cx',type=float);q.add_argument('--baseline',type=float);q.add_argument('--disparity-scale',type=float,default=1.);q.add_argument('--fps',type=float);q.add_argument('--seed',type=int,default=0)
    q=add('prepare-sanpo');q.add_argument('--root',required=True);out(q);q.add_argument('--name',choices=['sanpo-real','sanpo-synthetic'],required=True);q.add_argument('--taxonomy',required=True);q.add_argument('--fx',type=float);q.add_argument('--cx',type=float);q.add_argument('--fps',type=float);q.add_argument('--depth-key');q.add_argument('--split-file');q.add_argument('--seed',type=int,default=0)
    q=add('prepare-references');q.add_argument('--manifest',required=True);q.add_argument('--geometry',required=True);out(q)
    q=add('combine');q.add_argument('--manifests',nargs='+',required=True);out(q)
    q=add('audit');data(q);q.add_argument('--hash-check',action='store_true');out(q)
    q=add('train');cfg(q);data(q);out(q);q.add_argument('--seed',type=int,default=0);q.add_argument('--resume');q.add_argument('--no-pretrained',action='store_true');q.add_argument('--no-structural',action='store_true')
    q=add('evaluate');eval_args(q);q.add_argument('--split',choices=['train','val','test'],default='test');q.add_argument('--render',action='store_true');q.add_argument('--overrides',help='JSON file containing inference override dictionary');q.add_argument('--rgb-only',action='store_true');q.add_argument('--external-predictions')
    q=add('calibrate');eval_args(q);q.add_argument('--rgb-only',action='store_true');q.add_argument('--both-modes',action='store_true')
    for name in ('ablation','robustness','tune'):q=add(name);eval_args(q)
    q=add('five-seed');cfg(q);data(q);out(q);q.add_argument('--refs');q.add_argument('--no-structural',action='store_true');q.add_argument('--no-pretrained',action='store_true')
    q=add('cross-dataset');cfg(q);q.add_argument('--manifest',required=True);q.add_argument('--source',nargs='+',required=True);q.add_argument('--target',nargs='+',required=True);out(q);q.add_argument('--seed',type=int,default=0);q.add_argument('--refs');q.add_argument('--no-pretrained',action='store_true')
    q=add('aggregate');q.add_argument('--csv',required=True);out(q)
    q=add('paired');q.add_argument('--a',required=True);q.add_argument('--b',required=True);q.add_argument('--metrics',nargs='+',required=True);out(q)
    q=add('figures');q.add_argument('--run',required=True);out(q)
    q=add('benchmark');q.add_argument('--checkpoint',required=True);out(q);q.add_argument('--device',default='auto');q.add_argument('--warmup',type=int,default=20);q.add_argument('--repeats',type=int,default=100)
    q=add('export-onnx');q.add_argument('--checkpoint',required=True);out(q)
    q=add('baseline-train-seg');cfg(q);data(q);out(q);q.add_argument('--name',choices=['segformer-b1','segformer-b0','mask2former'],required=True);q.add_argument('--seed',type=int,default=0)
    q=add('baseline-predict-seg');cfg(q);data(q);out(q);q.add_argument('--name',choices=['segformer-b1','segformer-b0','mask2former'],required=True);q.add_argument('--model-path',required=True);q.add_argument('--split',default='test')
    q=add('baseline-train-yolo');cfg(q);data(q);out(q);q.add_argument('--task',choices=['obs','haz'],default='obs');q.add_argument('--seed',type=int,default=0)
    q=add('baseline-predict-yolo');q.add_argument('--manifest',required=True);q.add_argument('--predictions',required=True);q.add_argument('--weights',required=True);q.add_argument('--task',choices=['obs','haz'],default='obs');q.add_argument('--device',default='auto');out(q)
    q=add('smoke');out(q);q.add_argument('--device',default='cpu')
    a=p.parse_args(argv); torch.set_num_threads(max(1,a.threads)); cmd=a.command
    if cmd=='fixture':print(prepare.fixture(a.out,a.frames))
    elif cmd=='prepare-surdis':print(prepare.surdis(a.root,a.out,a.encoding,a.fx,a.baseline,a.fps,a.seed,a.cx,a.disparity_scale))
    elif cmd=='prepare-sanpo':print(prepare.sanpo_index(a.root,a.out,a.name,a.taxonomy,a.fx,a.fps,a.seed,a.depth_key,a.cx,a.split_file))
    elif cmd=='prepare-references':
        from .references import enrich_references
        enrich_references(a.manifest,a.geometry,a.out)
    elif cmd=='combine':print(prepare.combine(a.manifests,a.out))
    elif cmd=='audit':r=audit(a.manifest,a.hash_check);write_json(a.out,r);print(json.dumps(r));return int(bool(r['errors']))
    elif cmd=='train':
        c=config(a.config)
        if a.no_pretrained:c['model']['pretrained']=False
        if a.no_structural:c['model']['structural']=False
        print(train(a.manifest,c,a.out,a.seed,a.device,a.dataset,a.resume))
    elif cmd=='evaluate':
        ov=json.loads(Path(a.overrides).read_text()) if a.overrides else {}; ov=ov.get('overrides',ov)
        if a.rgb_only:ov['rgb_only']=True
        external=None
        if a.external_predictions:
            from .baselines import load_external
            external=load_external(a.external_predictions)
        run_eval(a.manifest,a.checkpoint,a.out,a.split,a.dataset,a.device,ov,a.calibration,refs_path=a.refs,render=a.render,limit=a.limit,external_predictions=external)
    elif cmd=='calibrate':
        if a.both_modes:
            folder=Path(a.out); run_eval(a.manifest,a.checkpoint,folder/'rgbd','val',a.dataset,a.device,fit_cal=True,limit=a.limit);run_eval(a.manifest,a.checkpoint,folder/'rgb','val',a.dataset,a.device,overrides={'rgb_only':True},fit_cal=True,limit=a.limit); stats=json.loads((folder/'rgbd/calibration.json').read_text());stats.update(json.loads((folder/'rgb/calibration.json').read_text()));write_json(folder/'calibration.json',stats)
        else:run_eval(a.manifest,a.checkpoint,a.out,'val',a.dataset,a.device,overrides={'rgb_only':True} if a.rgb_only else {},fit_cal=True,limit=a.limit)
    elif cmd in ('ablation','robustness'):exp.run_matrix(cmd,a.manifest,a.checkpoint,a.out,a.device,a.dataset,a.calibration,a.refs,a.limit)
    elif cmd=='tune':exp.tune_policy(a.manifest,a.checkpoint,a.out,a.device,a.dataset,a.calibration,a.refs)
    elif cmd in ('five-seed','cross-dataset'):
        c=config(a.config)
        if a.no_pretrained:c['model']['pretrained']=False
        if cmd=='five-seed':exp.five_seed(a.manifest,c,a.out,a.device,a.dataset,a.refs,a.no_structural)
        else:exp.cross_dataset(a.manifest,c,a.out,a.source,a.target,a.device,a.seed,a.refs)
    elif cmd=='aggregate':exp.aggregate(a.csv,a.out)
    elif cmd=='paired':exp.paired(a.a,a.b,a.metrics,a.out)
    elif cmd=='figures':exp.figures(a.run,a.out)
    elif cmd=='benchmark':
        from .export import benchmark
        benchmark(a.checkpoint,a.out,a.device,a.warmup,a.repeats)
    elif cmd=='export-onnx':
        from .export import export_onnx
        export_onnx(a.checkpoint,a.out)
    elif cmd.startswith('baseline-'):
        from . import baselines as b
        if cmd=='baseline-train-seg':b.train_seg(a.name,a.manifest,config(a.config),a.out,a.device,a.seed,a.dataset)
        elif cmd=='baseline-predict-seg':b.predict_seg(a.name,a.model_path,a.manifest,config(a.config),a.out,a.split,a.device,a.dataset)
        elif cmd=='baseline-train-yolo':b.train_yolo(a.manifest,a.out,config(a.config),a.task,a.seed,a.device)
        else:b.augment_yolo_predictions(a.predictions,a.manifest,a.weights,a.out,a.task,a.device)
    elif cmd=='smoke':
        o=Path(a.out); o.mkdir(parents=True,exist_ok=True); m=o/'manifest.jsonl'; prepare.fixture(m,6); c=config(Path(__file__).resolve().parents[1]/'configs/smoke.yaml'); cp=train(m,c,o/'train',devname=a.device); run_eval(m,cp,o/'cal','val',devname=a.device,fit_cal=True); run_eval(m,cp,o/'test','test',devname=a.device,calibration_path=o/'cal/calibration.json',render=True); exp.figures(o/'train',o/'figures'); exp.figures(o/'test',o/'figures'); print('Software smoke test complete (generated fixture only).')
    return 0
if __name__=='__main__':raise SystemExit(main())
