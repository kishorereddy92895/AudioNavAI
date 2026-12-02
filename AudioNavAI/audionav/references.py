"""Independent reference preparation helpers. Never use model predictions to create ground truth."""
from pathlib import Path
import json, math
import cv2
import numpy as np
from .common import read_jsonl,write_jsonl
from .data import read_image,load_depth

def project_reference(world_centres,world_to_camera,fx,fy,cx,cy,width_m,shape,free_mask=None):
    """Project a future trajectory (world coordinates) expanded by width_m in camera X.
    Input camera axes must be +X right, +Y down, +Z forward; callers transform corrected SANPO poses.
    The result is a walked-corridor reference, not a uniquely safe path.
    """
    pts=np.asarray(world_centres,dtype=float).reshape(-1,3); T=np.asarray(world_to_camera,dtype=float).reshape(4,4); h,w=shape; cam=(T@np.c_[pts,np.ones(len(pts))].T).T[:,:3]; cam=cam[cam[:,2]>.2]; mask=np.zeros((h,w),np.uint8)
    if len(cam)<2:return mask,None
    left=cam.copy();right=cam.copy();left[:,0]-=width_m/2;right[:,0]+=width_m/2
    def pix(x):return np.stack([fx*x[:,0]/x[:,2]+cx,fy*x[:,1]/x[:,2]+cy],1)
    polygon=np.concatenate([pix(left),pix(right)[::-1]]);polygon=np.clip(polygon,-4*max(h,w),4*max(h,w));cv2.fillPoly(mask,[np.round(polygon).astype(np.int32)],1)
    if free_mask is not None:mask&=np.asarray(free_mask,bool).astype(np.uint8)
    target=cam[-1];heading=math.degrees(math.atan2(target[0],target[2]));return mask,heading

def signed_step(depth,box,fx,fy,cx,cy,up,min_height=.06):
    """Conservative signed height of far vs near ground patches adjacent to labelled curb/stair.
    This requires calibrated camera intrinsics AND a camera-frame gravity/up vector.
    Returns None on insufficient geometry. Review derived labels before research use.
    """
    d=np.asarray(depth,float); H,W=d.shape;x1,y1,x2,y2=map(int,box);x1=max(0,x1);x2=min(W,x2);span=max(3,round((y2-y1)*.4));up=np.asarray(up,dtype=float); norm=np.linalg.norm(up)
    if x2<=x1 or norm<1e-6 or fx<=0 or fy<=0:return None
    up=up/norm
    def patch(a,b):
        a=max(0,a);b=min(H,b)
        if b<=a:return None
        y,x=np.mgrid[a:b,x1:x2];z=d[a:b,x1:x2]; good=np.isfinite(z)&(z>.3)&(z<10)
        if good.sum()<12:return None
        points=np.stack([(x-cx)*z/fx,(y-cy)*z/fy,z],-1)[good]; values=points@up; med=np.median(values); mad=np.median(abs(values-med)); return med,mad
    far=patch(y1-span,y1);near=patch(y2,y2+span)
    if far is None or near is None:return None
    diff=far[0]-near[0]
    if abs(diff)<max(min_height,2*(far[1]+near[1])):return None
    return 1 if diff>0 else 0

def enrich_references(manifest,trajectory_jsonl,out):
    """Join explicitly aligned, corrected camera geometry and future world points.
    Geometry JSONL per frame: dataset, sequence, timestamp, world_to_camera (4x4),
    future_ground_centres (N x 3), fx/fy/cx/cy at original image resolution.
    Optional camera_up, step_boxes (xyxy) allow conservative signed step labeling.
    """
    manifest=Path(manifest).resolve();out=Path(out).resolve();base=manifest.parent; rows=read_jsonl(manifest); geom={(r['dataset'],r['sequence'],float(r['timestamp'])):r for r in read_jsonl(trajectory_jsonl)}; directory=out.parent/(out.stem+'_reference');directory.mkdir(parents=True,exist_ok=True)
    for i,r in enumerate(rows):
        for k in ['rgb','depth','mask','walk_mask','corridor_mask']:
            if r.get(k):r[k]=str(base/r[k])
        g=geom.get((r['dataset'],r['sequence'],float(r['timestamp'])))
        if not g:continue
        shape=read_image(r['rgb']).shape[:2]; r.update({k:g[k] for k in ('fx','fy','cx','cy') if k in g})
        if g.get('future_ground_centres') and r.get('mask'):
            m=read_image(r['mask']);free=np.isin(m,[0,1,3]);ref,head=project_reference(g['future_ground_centres'],g['world_to_camera'],g['fx'],g['fy'],g['cx'],g['cy'],.6,shape,free)
            if ref.any() and head is not None:
                q=directory/f'{i:08d}.png';cv2.imwrite(str(q),ref*255);r.update(corridor_mask=str(q),heading_ref=head,corridor_valid=True)
        if 'step_boxes' in g and g.get('camera_up') and r.get('depth'):
            d=load_depth(r);result=[];ambiguous=False
            if d.shape!=shape: d=cv2.resize(d,(shape[1],shape[0]),interpolation=cv2.INTER_NEAREST)
            for box in g['step_boxes']:
                cls=signed_step(d,box,g['fx'],g['fy'],g['cx'],g['cy'],g['camera_up']);
                if cls is None:ambiguous=True
                else:result.append([*box,cls])
            # Partial annotation: only up/down classes, and skip entire ambiguous frames.
            r['haz']=result;r['haz_valid']=not ambiguous and bool(g.get('step_boxes_exhaustive',False));r['haz_known_classes']=[0,1];r['haz_reference_origin']='signed_geometry_requires_review'
    write_jsonl(out,rows)
