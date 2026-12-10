"""Finite geometry-only packing, frozen before any new watermark outcome."""
from pathlib import Path
import hashlib,json,time
import numpy as np
from scipy import ndimage,optimize,sparse
from PIL import Image
import supports as s
HERE=Path(__file__).resolve().parent
RULE=dict(distances_px=[0,32,64,96,128],maximum_distance_px=128,required=21,
 distance='maximum Euclidean distance of ALL nonzero latent support mapped pixels to foreground pixel centers',
 grid='8px; centers48..464;12x12 latent read window inside512',outer=4.5,inner=3.5,
 solver='scipy.optimize.milp/HiGHS binary set packing;120sec and10000node limit per level; failed final level gets one120sec maximum-capacity diagnostic',
 objective='exact21; prioritize count entirely in subject, then sum squared maximum distances, deterministic index tie term',
 failure='infeasible or no verified incumbent before fixed limits: retain geometry_not_demonstrated; never expand beyond128',
 source_mask_run='c3880fa294a0e45ac791',crop_simulations=0,model_calls=0)

def candidates(mask):
 distance=ndimage.distance_transform_edt(~mask).reshape(64,8,64,8).max((1,3))
 blocked=np.logical_or.reduce(list(s.frozen_supports().values()))
 offsets=np.argwhere(s.radial(12,4.5,3.5)>0)-6;out=[]
 for y in range(48,465,8):
  for x in range(48,465,8):
   yy=y//8+offsets[:,0];xx=x//8+offsets[:,1]
   if blocked[yy,xx].any():continue
   d=float(distance[yy,xx].max())
   if d<=128:out.append(dict(point=[x,y],distance_px=d,cells=(yy*64+xx).tolist()))
 return out

def solve(mask):
 rows=candidates(mask);history=[];selected=[]
 for limit in RULE['distances_px']:
  pool=[r for r in rows if r['distance_px']<=limit]
  union=set(v for r in pool for v in r['cells']);upper=len(union)//60
  log=dict(distance_limit=limit,candidates=len(pool),area_upper_bound=upper)
  if upper<21 or len(pool)<21:log['status']='area_upper_bound_below21';history.append(log);continue
  yy=[];xx=[]
  for i,r in enumerate(pool):yy.extend(r['cells']+[4096]);xx.extend([i]*61)
  matrix=sparse.coo_matrix((np.ones(len(yy)),(yy,xx)),shape=(4097,len(pool))).tocsc()
  lower=np.r_[np.zeros(4096),21];upper=np.r_[np.ones(4096),21]
  objective=np.array([(1e6 if r['distance_px']>0 else 0)+r['distance_px']**2+i/1e6 for i,r in enumerate(pool)])
  tick=time.perf_counter()
  result=optimize.milp(objective,integrality=np.ones(len(pool)),bounds=optimize.Bounds(0,1),
   constraints=optimize.LinearConstraint(matrix,lower,upper),options=dict(time_limit=120,node_limit=10000,mip_rel_gap=0))
  log.update(status_code=int(result.status),message=str(result.message),seconds=time.perf_counter()-tick,
   optimal=bool(result.success),nodes=int(getattr(result,'mip_node_count',0) or 0))
  if result.x is not None:
   chosen=[r for r,v in zip(pool,result.x) if v>.5];used=[v for r in chosen for v in r['cells']]
   if len(chosen)==21 and len(used)==len(set(used)):
    selected=sorted(chosen,key=lambda r:(r['point'][1],r['point'][0]));log['verified_feasible']=True
  history.append(log)
  if selected:break
 diagnostic=None
 if not selected and rows:
  yy=[];xx=[]
  for i,r in enumerate(rows):yy.extend(r['cells']);xx.extend([i]*len(r['cells']))
  matrix=sparse.coo_matrix((np.ones(len(yy)),(yy,xx)),shape=(4096,len(rows))).tocsc()
  tick=time.perf_counter()
  result=optimize.milp(-np.ones(len(rows)),integrality=np.ones(len(rows)),bounds=optimize.Bounds(0,1),
   constraints=optimize.LinearConstraint(matrix,0,1),options=dict(time_limit=120,node_limit=10000,mip_rel_gap=0))
  witness=[r for r,v in zip(rows,result.x) if v>.5] if result.x is not None else []
  used=[v for r in witness for v in r['cells']]
  assert len(used)==len(set(used))
  diagnostic=dict(status_code=int(result.status),optimal=bool(result.success),seconds=time.perf_counter()-tick,
   verified_lower_bound=len(witness),solver_upper_bound=float(-result.mip_dual_bound) if getattr(result,'mip_dual_bound',None) is not None else None,
   positions=witness,scope='same128px domain, no enlarged radius or changed support; not a21-marker layout')
 return dict(status='feasible' if selected else 'geometry_not_demonstrated',search=history,positions=selected,capacity_diagnostic=diagnostic,
  actual_max_distance_px=max((r['distance_px'] for r in selected),default=None),inside_count=sum(r['distance_px']==0 for r in selected))

def main():
 layouts={}
 for sid in ('test03','test04'):
  path=HERE/'assets'/f'{sid}_subject_mask.png';mask=np.array(Image.open(path).convert('L'))>=128
  result=solve(mask);result['mask_sha256']=hashlib.sha256(path.read_bytes()).hexdigest();layouts[sid]=result
  print(sid,result['status'],result['actual_max_distance_px'],flush=True)
  (HERE/'assets'/'geometry_progress.json').write_text(json.dumps(dict(rule=RULE,sources=layouts),indent=2))
 points=sorted({tuple(r['point']) for v in layouts.values() for r in v['positions']},key=lambda p:(p[1],p[0]))
 identities=[];assignments={}
 for sid,result in layouts.items():
  active=[]
  if result['status']=='feasible':
   for i,ch in enumerate(range(-20,21,2)):
    pt=tuple(result['positions'][(8*i)%21]['point']);entry=dict(site=points.index(pt),channel=ch)
    if entry not in identities:identities.append(entry)
    active.append(identities.index(entry))
  assignments[sid]=active
 out=dict(rule=RULE,sources=layouts,points=points,identities=identities,assignments=assignments,
  scope='two public frozen candidate layouts; detector receives union dictionary, never actual source/layout/mask',
  all_feasible=all(v['status']=='feasible' for v in layouts.values()),origin=[256,256],content_points=s.COPY_POINTS)
 (HERE/'assets'/'public_layout.json').write_text(json.dumps(out,indent=2))
 print(json.dumps({k:out[k] for k in ('all_feasible','points','identities','assignments')},indent=2))

if __name__=='__main__':main()
