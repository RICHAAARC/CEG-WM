"""CPU-only subject-priority packing on the full public grid."""
from pathlib import Path
import json,time,hashlib
import numpy as np
from scipy import ndimage,optimize,sparse
from PIL import Image
import supports as s
HERE=Path(__file__).resolve().parent

def solve(mask):
    distance=ndimage.distance_transform_edt(~mask).reshape(64,8,64,8).max((1,3))
    blocked=np.logical_or.reduce(list(s.frozen_supports().values()))
    offsets=np.argwhere(s.radial(12,4.5,3.5)>0)-6
    rows=[]
    for y in range(48,465,8):
        for x in range(48,465,8):
            yy=y//8+offsets[:,0];xx=x//8+offsets[:,1]
            if blocked[yy,xx].any():continue
            rows.append(dict(point=[x,y],distance_px=float(distance[yy,xx].max()),cells=(yy*64+xx).tolist()))
    ii=[];jj=[]
    for n,row in enumerate(rows):ii.extend(row['cells']+[4096]);jj.extend([n]*61)
    matrix=sparse.coo_matrix((np.ones(len(ii)),(ii,jj)),shape=(4097,len(rows))).tocsc()
    # Lexicographic priority: maximize entirely-in-subject positions first,
    # then minimize total squared full-support distance (not exact minimax).
    weight=21*725**2+1
    cost=np.array([(weight if r['distance_px']>0 else 0)+r['distance_px']**2+n*1e-6 for n,r in enumerate(rows)])
    tick=time.perf_counter()
    result=optimize.milp(cost,integrality=np.ones(len(rows)),bounds=optimize.Bounds(0,1),
        constraints=optimize.LinearConstraint(matrix,np.r_[np.zeros(4096),21],np.r_[np.ones(4096),21]),
        options=dict(time_limit=180,node_limit=20000,mip_rel_gap=0))
    chosen=[r for r,v in zip(rows,result.x) if v>.5] if result.x is not None else []
    cells=[v for row in chosen for v in row['cells']]
    valid=len(chosen)==21 and len(cells)==len(set(cells))
    return dict(status='feasible' if valid else 'fixed_layout_unresolved',solver_status=int(result.status),
        solver_message=str(result.message),optimal=bool(result.success),seconds=time.perf_counter()-tick,
        objective=float(result.fun) if result.fun is not None else None,
        objective_bound=float(result.mip_dual_bound) if getattr(result,'mip_dual_bound',None) is not None else None,
        positions=sorted(chosen,key=lambda r:(r['point'][1],r['point'][0])) if valid else [],
        max_distance_px=max((r['distance_px'] for r in chosen),default=None),
        inside_count=sum(r['distance_px']==0 for r in chosen),candidate_count=len(rows))

def main():
    layouts={}
    for sid in ('test03','test04'):
        path=HERE/'assets'/f'{sid}_subject_mask.png'
        result=solve(np.array(Image.open(path).convert('L'))>=128)
        result['mask_sha256']=hashlib.sha256(path.read_bytes()).hexdigest();layouts[sid]=result
        print(sid,{k:v for k,v in result.items() if k!='positions'},flush=True)
    if not all(v['status']=='feasible' for v in layouts.values()):
        (HERE/'assets'/'fixed_geometry_failure.json').write_text(json.dumps(layouts,indent=2))
        raise RuntimeError('Fixed content positions unresolved: authorized joint content-placement fallback required before delivery')
    points=sorted({tuple(row['point']) for v in layouts.values() for row in v['positions']},key=lambda p:(p[1],p[0]))
    identities=[];assignments={}
    for sid,layout in layouts.items():
        active=[]
        for i,ch in enumerate(range(-20,21,2)):
            pt=layout['positions'][(8*i)%21]['point'];entry=dict(site=points.index(tuple(pt)),channel=ch)
            if entry not in identities:identities.append(entry)
            active.append(identities.index(entry))
        assignments[sid]=active
    out=dict(stage='subject_priority_full_grid_v1',sources=layouts,points=points,identities=identities,assignments=assignments,
        content_points=s.COPY_POINTS,content_positions_changed=False,reference=[256,256],
        rule='full legal frame, no128px cap; maximize subject-inside count then minimize sum squared full-support distance; fixed180s/20000nodes',
        detector_scope='single union dictionary for every source and arm; fixed common reference/content positions; no source/mask/layout input',
        supports='radius4.5/inner3.5 large;12x12 read windows; nonzero supports disjoint; old content masks unchanged',
        all_feasible=True,model_calls=0,crop_simulations=0)
    (HERE/'assets'/'public_layout.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__':main()
