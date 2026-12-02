"""Official dataset adapters; no dataset redistribution."""
import json, re, random, collections, subprocess
from pathlib import Path
import cv2
import numpy as np
from .common import write_jsonl,read_jsonl,HAZARDS,ACCESS
from .data import read_image,load_depth

def split_groups(groups,seed=0,frac=(.7,.15,.15)):
    g=sorted(set(groups)); random.Random(seed).shuffle(g); n=len(g); a=max(1,round(n*frac[0])); b=round(n*frac[1]);
    if n>=3 and frac[2]>0: a=min(a,n-2); b=max(1,min(b,n-a-1))
    elif n>=2 and frac[1]>0: a=min(a,n-1); b=max(1,min(b,n-a))
    return {x:('train' if i<a else 'val' if i<a+b else 'test') for i,x in enumerate(g)}

def _abs(p): return str(Path(p).resolve())
def _numeric(stem):
    m=re.search(r'(\d+)$',stem); return int(m.group(1)) if m else None

def surdis(root,out,encoding,fx,baseline=None,fps=None,seed=0,cx=None,disparity_scale=1.0):
    root=Path(root).resolve(); rows=[]; lookup={}; annotations=collections.defaultdict(list); found=set(); names={'down_steps':0,'down_step':0,'up_steps':1,'up_step':1,'uncovered_drainage':2,'drop_off':3,'drop_off_without_handrail':3,'mixed_gradient':4,'mixed_gradients':4}
    for partition in ['trainset','testset']:
        paths=list((root/'bitmap_stereo_images'/partition/'left-image-folder').glob('left_*/*'))
        for p in sorted(paths):
            if p.suffix.lower() not in ('.bmp','.png','.jpg'): continue
            seq=p.parent.name.removeprefix('left_'); frame=_numeric(p.stem)
            if frame is None: continue
            d=root/'depth_maps'/partition/('depth_'+seq)/f'map_{frame}.npy'; r={'dataset':'surdis','sequence':partition+'_'+seq,'rgb':str(p),'depth':str(d) if d.exists() else None,'depth_encoding':encoding,'fx':fx,'baseline_m':baseline,'disparity_scale':disparity_scale,'timestamp':frame/fps if fps else frame,'time_unit':'seconds' if fps else 'frame_index','split':'test' if partition=='testset' else 'train','haz_valid':False}
            if cx is not None:r['cx']=cx
            lookup[(partition,seq,frame)]=r; rows.append(r)
    if not rows: raise ValueError('No SurDis files under official bitmap_stereo_images structure')
    files=list((root/'annotation_files/COCO_JSON').rglob('*.json'))
    for p in files:
        a=json.loads(p.read_text()); cats={c['id']:names.get(re.sub(r'[^a-z0-9]+','_',c['name'].lower()).strip('_')) for c in a.get('categories',[])}; by=collections.defaultdict(list)
        for ann in a.get('annotations',[]): by[ann['image_id']].append(ann)
        for im in a.get('images',[]):
            path=im['file_name'].replace('\\','/'); m=re.search(r'left_(\d+).*?l_img_(\d+)',path)
            if not m: continue
            part='testset' if 'testset' in path.lower() or 'test' in p.relative_to(root/'annotation_files/COCO_JSON').as_posix().lower() else 'trainset'; key=(part,m.group(1),int(m.group(2))); r=lookup.get(key)
            if r is None: continue
            found.add(key); r['haz_valid']=True; arr=[]
            for ann in by[im['id']]:
                cls=cats.get(ann['category_id']);
                if cls is None:
                    cname=next((c['name'] for c in a['categories'] if c['id']==ann['category_id']),'unknown')
                    if 'background' in cname.lower(): continue
                    raise ValueError(f'Unmapped SurDis category: {cname}')
                x,y,w,h=ann['bbox'];
                if w>0 and h>0: arr.append([x,y,x+w,y+h,cls])
            r['haz']=arr
    if not found: raise ValueError('No matching COCO_JSON annotations. Check official filenames; use canonical manifest if release differs.')
    rows=[r for r in rows if r['haz_valid']]; g=split_groups([r['sequence'] for r in rows if r['split']!='test'],seed,(.85,.15,0))
    for r in rows:
        if r['split']!='test': r['split']='val' if g[r['sequence']]!='train' else 'train'
    write_jsonl(out,rows); return len(rows)

def sanpo_index(root,out,dataset,taxonomy,fx=None,fps=None,seed=0,depth_key=None,cx=None,split_file=None):
    """Scan session directories containing segmentation_masks, match image/depth by filename stem.
    Taxonomy JSON explicitly defines semantic channel and source IDs. Camera intrinsics may be
    supplied per session via taxonomy['intrinsics']; no invented default intrinsics.
    """
    root=Path(root).resolve(); out=Path(out).resolve(); out.parent.mkdir(parents=True,exist_ok=True); t=json.loads(Path(taxonomy).read_text()); mapping={int(k):int(v) for k,v in t['accessibility'].items()}; obmap={int(k):int(v) for k,v in t.get('obstacles',{}).items()}; hmap={int(k):int(v) for k,v in t.get('hazards',{}).items()}; channel=t.get('semantic_channel'); inschannel=t.get('instance_channel'); rows=[]; target=out.parent/(out.stem+'_masks'); target.mkdir(exist_ok=True)
    for maskdir in sorted(root.rglob('segmentation_masks')):
        session=maskdir.parent; seq=str(session.relative_to(root)); camera=t.get('intrinsics',{}).get(seq,{})
        # Official real has left images; synthetic video may be directly in RGB/image folders.
        rgb_index=collections.defaultdict(list); dep_index=collections.defaultdict(list)
        for p in session.rglob('*'):
            if not p.is_file() or maskdir in p.parents: continue
            st=str(p.relative_to(session)).lower(); key=_numeric(p.stem)
            if key is None: key=p.stem
            if p.suffix.lower() in ('.png','.jpg','.jpeg') and 'right' not in st and 'depth' not in st and 'mask' not in st: rgb_index[key].append(p)
            if p.suffix.lower() in ('.npz','.npy') and 'depth_maps' in st and 'zed_depth' not in st: dep_index[key].append(p)
        for p in sorted(maskdir.rglob('*.png')):
            key=_numeric(p.stem); key=p.stem if key is None else key; ims=rgb_index.get(key,[]); ds=dep_index.get(key,[])
            if len(ims)!=1: continue
            if len(ds)>1: raise ValueError(f'Ambiguous depth for {p}: {ds}')
            a=read_image(p); a=cv2.cvtColor(a,cv2.COLOR_BGR2RGB) if a.ndim==3 and a.shape[2]==3 else a
            if a.ndim==3:
                if channel is None: raise ValueError('Specify semantic_channel (RGB order) for multi-channel SANPO masks')
                sem=a[:,:,channel]; instances=a[:,:,inschannel] if inschannel is not None else None
            else: sem=a; instances=None
            m=np.full(sem.shape,255,np.uint8)
            for k,v in mapping.items(): m[sem==k]=v
            if not np.any(m!=255): raise ValueError(f'No mapped classes in {p}')
            if not set(np.unique(m)).issubset(set(range(6))|{255}): raise ValueError('Bad canonical class IDs')
            ob=[]; hz=[]
            def components(binary,inst):
                if inst is not None:
                    for j in np.unique(inst[binary]):
                        if j!=0: yield binary&(inst==j)
                        else:
                            n,l=cv2.connectedComponents((binary&(inst==j)).astype(np.uint8)); yield from (l==k for k in range(1,n))
                else:
                    n,l=cv2.connectedComponents(binary.astype(np.uint8)); yield from (l==k for k in range(1,n))
            for k,v in obmap.items():
                for z in components(sem==k,instances):
                    y,x=np.where(z)
                    if len(x)>=4: ob.append([int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1),v])
            for k,v in hmap.items():
                for z in components(sem==k,instances):
                    y,x=np.where(z)
                    if len(x)>=4: hz.append([int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1),v])
            # Curb/step type cannot be guessed from a semantic label. Explicit signed-depth adapter optional below.
            r={'dataset':dataset,'sequence':seq,'rgb':str(ims[0]),'depth':str(ds[0]) if ds else None,'depth_encoding':'meters','depth_key':depth_key,'fx':camera.get('fx',fx),'timestamp':float(key)/fps if isinstance(key,int) and fps else float(key) if isinstance(key,int) else len(rows),'time_unit':'seconds' if fps else 'frame_index','obs':ob,'obs_valid':bool(obmap),'obs_known_classes':sorted(set(obmap.values())),'haz':hz,'haz_valid':bool(hmap) and bool(t.get('hazard_annotations_exhaustive',False))}
            if camera.get('cx',cx) is not None:r['cx']=camera.get('cx',cx)
            q=target/f'{len(rows):08d}.png'; cv2.imwrite(str(q),m); r['mask']=str(q); rows.append(r)
    if not rows: raise ValueError('No unambiguous SANPO mask/RGB pairs found. See manifest documentation for alternate releases.')
    if split_file: g=json.loads(Path(split_file).read_text()); missing={r['sequence'] for r in rows}-set(g)
    else: g=split_groups([r['sequence'] for r in rows],seed); missing=set()
    if missing: raise ValueError(f'Missing session split assignments: {sorted(missing)[:10]}')
    for r in rows:r['split']=g[r['sequence']]
    write_jsonl(out,rows); return len(rows)

def combine(paths,out):
    rows=[]
    for p in paths:
        for r in read_jsonl(p):
            for k in ['rgb','depth','mask','walk_mask','corridor_mask']:
                if r.get(k):r[k]=str((Path(p).resolve().parent/r[k]).resolve())
            rows.append(r)
    write_jsonl(out,rows); return len(rows)

def fixture(out,frames=8,size=96):
    """Generated data for software tests only; no empirical results."""
    out=Path(out).resolve(); out.parent.mkdir(parents=True,exist_ok=True); base=out.parent/'fixture'; base.mkdir(exist_ok=True); rows=[]
    for part in ['train','val','test']:
        for seq in range(2 if part=='train' else 1):
            for i in range(frames):
                rng=np.random.default_rng(1000*['train','val','test'].index(part)+seq*100+i); H=W=size; im=np.full((H,W,3),90,np.uint8); mask=np.full((H,W),5,np.uint8); mask[H//3:,W//6:5*W//6]=1; mask[H//2:,W//3:2*W//3]=3; im[mask==1]=[120,120,150]; im[mask==3]=[125,130,150]; d=np.broadcast_to(np.linspace(7,.8,H)[:,None],(H,W)).astype(np.float32).copy(); x=int(W*.60); y=int(H*.45+i*H*.025); b=[x,y,min(W,x+W//6),min(H,y+H//5)]; x1,y1,x2,y2=b; mask[y1:y2,x1:x2]=2; im[y1:y2,x1:x2]=[40,40,220]; d[y1:y2,x1:x2]=max(.4,3.8-i*.28); h=[W//4,int(H*.7),W*3//4,int(H*.7)+max(12,H//8)]; a,b0,c,e=h; mask[b0:e,a:c]=4; im[b0:e,a:c]=[220,40,40]; d[b0:e,a:c]=max(.4,3.5-i*.25); im=np.clip(im.astype(float)+rng.normal(0,2,im.shape),0,255).astype(np.uint8); prefix=base/f'{part}_{seq}_{i:04d}'; cv2.imwrite(str(prefix)+'_rgb.png',im); cv2.imwrite(str(prefix)+'_mask.png',mask); cv2.imwrite(str(prefix)+'_corridor.png',(mask==3).astype(np.uint8)*255); np.save(str(prefix)+'_depth.npy',d)
                rows.append({'dataset':'fixture','sequence':f'{part}_{seq}','split':part,'timestamp':i*.25,'time_unit':'seconds','rgb':str(prefix)+'_rgb.png','mask':str(prefix)+'_mask.png','corridor_mask':str(prefix)+'_corridor.png','depth':str(prefix)+'_depth.npy','depth_encoding':'meters','fx':size*.9,'cx':size/2,'obs':[[*b,0]],'haz':[[*h,0]],'heading_ref':0.,'fixture':True})
    write_jsonl(out,rows); return len(rows)
