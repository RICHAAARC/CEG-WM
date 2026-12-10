"""Mask-only public-grid feasibility. No model, detector, watermark writer or crop."""
import numpy as np
from scipy import ndimage as ndi

COPY_POINTS=((64,64),(256,64),(448,64),(64,256),(320,320),(448,256),(64,448),(256,448),(448,448))
OLD_MARKERS=((128,128),(384,128))
ORIGIN=(256,256)
SIDE=512
CONFIG=dict(stage='saved_RGB_subject_mask_layout_preview_v1',threshold=.5,
 mask_rule='normalized InSPyReNet saliency>=0.5; all components retained; no quantile, morphology or largest-component filtering',
 grid_step_px=8,grid_min_px=48,grid_max_px=464,marker_read_side_latent=12,
 marker_outer_radius_latent=3.5,marker_inner_radius_latent=2.5,required_markers=21,
 legality='every pixel in every nonzero nominal support cell inside subject; support disjoint from frozen reference/content;96px read window inside source frame',
 gap_rule='zero support overlap required; extra gap not imposed; pixel-center distances to protected supports reported',
 packing='deterministic greedy lower bound, no overlap; seed maximum subject boundary clearance then farthest centers; ties y then x',
 upper_bound='floor(number of latent cells in union of all legal candidate supports /32)',
 codebook='public8px grid positions,stable grid IDs; C unassigned; not final adaptive embedding layout',
 scope='saved final RGB preparation only; subject retained is assumed, not estimated; no crop simulation or watermark reading',
 preview_future='sampling-time layout must be frozen from an injection-time VAE preview; no future final marked RGB for earlier placement',
 automatic_expansion=False)

def radial(n,outer,inner):
 y,x=np.mgrid[:n,:n]-(n-1)/2
 return np.clip((outer-np.hypot(x,y))/(outer-inner),0,1).astype(np.float32)

def insert(field,value,point):
 x,y=(int(v//8) for v in point);n=value.shape[0];half=n//2
 out=field.copy();out[y-half:y+half,x-half:x+half]+=value
 return out

def frozen_supports():
 # Exact nonzero support formulas from frozen nine_method/content_mask.
 mask24=radial(24,10.5,9.);blocked=np.zeros((64,64),np.float32)
 for point in (*OLD_MARKERS,ORIGIN):blocked=insert(blocked,(mask24>0).astype(np.float32),point)
 result={'reference':insert(np.zeros_like(blocked),(mask24>0).astype(np.float32),ORIGIN)>0}
 for i,point in enumerate(COPY_POINTS,1):
  x,y=(v//8 for v in point);local=radial(16,6.5,4.5)*(blocked[y-8:y+8,x-8:x+8]==0)
  result['content'+str(i)]=insert(np.zeros_like(blocked),(local>0).astype(np.float32),point)>0
 return result

def pixels(cells):return np.repeat(np.repeat(cells,8,axis=0),8,axis=1)

def support_cells(point):return insert(np.zeros((64,64),np.float32),(radial(12,3.5,2.5)>0).astype(np.float32),point)>0

def bitset(cells):
 value=0
 for i in np.flatnonzero(cells):value|=1<<int(i)
 return value

def connected(mask):
 labels,n=ndi.label(mask,structure=np.ones((3,3),int));objects=ndi.find_objects(labels);rows=[]
 counts=np.bincount(labels.ravel())
 for i,slices in enumerate(objects,1):
  yy,xx=slices;rows.append(dict(component=i,pixels=int(counts[i]),bbox=[xx.start,yy.start,xx.stop,yy.stop]))
 return rows

def analyze(saliency,raw_probability=None):
 saliency=np.asarray(saliency,dtype=np.float32)
 if saliency.shape!=(512,512) or not np.isfinite(saliency).all() or saliency.min()<0 or saliency.max()>1:raise ValueError('Expected finite512x512 saliency in[0,1]')
 mask=saliency>=CONFIG['threshold'];cells=mask.reshape(64,8,64,8).all(axis=(1,3))
 protected=frozen_supports();blocked=np.logical_or.reduce(list(protected.values()));blocked_bits=bitset(blocked)
 foreground_distance=ndi.distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]
 protected_distance=ndi.distance_transform_edt(~pixels(blocked))
 marker=radial(12,3.5,2.5)>0;offsets=np.argwhere(marker)-6
 rows=[];legal=[];union=0
 for y in range(48,465,8):
  for x in range(48,465,8):
   cy,cx=y//8,x//8;yy=cy+offsets[:,0];xx=cx+offsets[:,1]
   grid_id=(cy-6)*53+(cx-6);inside=bool(cells[yy,xx].all());overlap=bool(blocked[yy,xx].any())
   # Full8x8 support-cell blocks, not just center pixels.
   values=np.concatenate([saliency[i*8:i*8+8,j*8:j*8+8].ravel() for i,j in zip(yy,xx)])
   clearance=min(float(foreground_distance[i*8:i*8+8,j*8:j*8+8].min()) for i,j in zip(yy,xx))
   gap=min(float(protected_distance[i*8:i*8+8,j*8:j*8+8].min()) for i,j in zip(yy,xx))
   bits=sum(1<<int(i*64+j) for i,j in zip(yy,xx));ok=inside and not overlap
   row=dict(grid_id=grid_id,x=x,y=y,support_inside_subject=inside,support_overlaps_protected=overlap,legal=ok,
    support_foreground_fraction=float((values>=.5).mean()),support_min_saliency=float(values.min()),
    min_foreground_distance_px=clearance,min_distance_to_protected_pixel_centers_px=gap)
   rows.append(row)
   if ok:legal.append((row,bits));union|=bits
 selected=[];used=0;remaining=list(legal)
 while remaining:
  available=[(row,bits) for row,bits in remaining if not(bits&used)]
  if not available:break
  def order(pair):
   row=pair[0]
   distance=min(((row['x']-q['x'])**2+(row['y']-q['y'])**2 for q in selected),default=row['min_foreground_distance_px']**2)
   return distance,row['min_foreground_distance_px'],-row['y'],-row['x']
  row,bits=max(available,key=order);selected.append(dict(row));used|=bits
  remaining=[p for p in available if p[0]['grid_id']!=row['grid_id']]
 lower=len(selected);upper=union.bit_count()//int(marker.sum())
 capacity='geometric_21_fit_demonstrated' if lower>=21 else 'geometric_capacity_below21' if upper<21 else '21_fit_not_demonstrated_by_greedy'
 flags=[];area=float(mask.mean())
 if area<.01:flags.append('near_empty_foreground')
 if area>.90:flags.append('near_full_frame_foreground')
 uncertain=float(((saliency>=.4)&(saliency<=.6)).mean())
 if uncertain>.25:flags.append('many_pixels_near_fixed_threshold')
 if float(saliency.max()-saliency.min())<.05:flags.append('flat_relative_saliency')
 if raw_probability is not None:
  raw=np.asarray(raw_probability)
  if raw.shape!=(512,512) or not np.isfinite(raw).all():raise ValueError('Invalid raw probability map')
  if float(raw.max()-raw.min())<.05:flags.append('low_sigmoid_dynamic_range_before_normalization')
 comps=connected(mask)
 stats=dict(legal_grid_centers=len(legal),greedy_packing_lower_bound=lower,area_upper_bound=upper,capacity_status=capacity,
  exact_maximum_computed=False,subject_pixels=int(mask.sum()),subject_fraction=area,components=len(comps),all_components_retained=True,
  near_threshold_fraction=uncertain,review_flags=flags,semantic_review='pending: saliency is not a verified complete subject',
  marker_nonzero_cells=int(marker.sum()),marker_nominal_area_px=int(marker.sum())*64,
  direction_assignment='none; positions are a feasibility illustration, not a21-channel write',crop_simulations=0,optimization_updates=0,
  selected_grid_ids=[x['grid_id'] for x in selected],protected_component_names=list(protected))
 return dict(mask=mask,candidates=rows,selected=selected,components=comps,stats=stats,protected=blocked)
