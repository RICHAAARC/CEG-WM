"""Blind received-RGB geometry, visibility frozen before positional content reads."""
import copy, math, time
import torch
from torch.nn import functional as F
import closure_reader as old
import joint_reader as joint
import geometry as geo
import copy_method as c
from common import core
from assets import information
from readers import suppress

@torch.no_grad()
def scan_shared(rt,rgb,assets):
 h,w=rgb.shape[-2:];padded=F.pad(rgb,(0,(-w)%8,0,(-h)%8),value=128/255)
 scans,cost=old.scan_shared(rt,padded,assets)
 for scan in scans.values():
  scan['all_candidates']=[p for p in scan['all_candidates'] if 0<=p['observed_point'][0]<w and 0<=p['observed_point'][1]<h]
  scan['proposals']=suppress(scan['all_candidates'],2);scan['raw_candidate_count']=len(scan['all_candidates']);scan['observed_size']=[w,h]
  scan['encoder_padding_right_bottom']=[(-w)%8,(-h)%8]
 return scans,cost

@torch.no_grad()
def joint_reference(rt,assets,rgb,proposals,fit):
 points=[geo.SITES[p['site']] for p in proposals];obs=[p['observed_point'] for p in proposals]
 best=None;best_field=None;curve=[]
 for da in joint.CONFIG['angle_offsets']:
  angle=fit['fit_pose']['angle']+da;base=joint.translation(points,obs,angle)
  for dy in joint.CONFIG['translation_offsets_px']:
   for dx in joint.CONFIG['translation_offsets_px']:
    t=geo.shift_translation(base,angle,dx,dy);errors=joint.residuals(points,obs,angle,t)
    ce=[angle-p['channel'] for p in proposals];row={'pose':old.pose_record(angle,t),'anchor_residuals_px':errors,'channel_errors_deg':ce,'angle_offset':da,'translation_offset':[dx,dy]}
    legal=max(errors)<=joint.CONFIG['anchor_radius_px']+1e-9 and max(map(abs,ce))<=joint.CONFIG['channel_radius_deg']+1e-9
    if not legal or not old.visible(rgb,t):curve.append({**row,'status':'outside_constraints' if not legal else 'reference_outside'});continue
    field=old.encode(rt,geo.rectify(rgb,angle,t));ref=information(assets.scores(field,geo.ORIGIN,assets.reference_bank));row.update(status='evaluated',reference=ref);curve.append(row)
    if best is None or ref['margin']>best['reference']['margin']:best,best_field=row,field
 return {'status':'pose_available' if best else 'no_visible_joint_pose','proposal':proposals[0],'joint_proposals':proposals,
   'pose':None,'reference':None,**(best or {}),'reference_curve':curve},best_field

@torch.no_grad()
def geometry_candidates(rt,assets,rgb,scan):
 pp=scan['proposals'];fit=joint.pair_fit(pp)
 if fit['eligible']:
  rec,field=joint_reference(rt,assets,rgb,pp,fit);records=[rec];fields=[field]
  classes=[{'members':[0],'representative':0}] if field is not None else []
 else:
  pairs=[old.refine(rt,assets,rgb,p) for p in pp];records=[x[0] for x in pairs];fields=[x[1] for x in pairs]
  classes=old.pose_classes(records)
 return records,fields,classes,fit

@torch.no_grad()
def direct_geometry(rt,assets,rgb,seed):
 if seed is None:return {'status':'no_reference_seed','pose':None,'reference':None},None
 base=[seed['observed_origin'][i]-geo.ORIGIN[i] for i in range(2)];best=None;best_field=None;curve=[]
 for dy in old.OFFSETS:
  for dx in old.OFFSETS:
   t=[base[0]+dx,base[1]+dy]
   if not old.visible(rgb,t):continue
   field=old.encode(rt,geo.rectify(rgb,0,t));ref=information(assets.scores(field,geo.ORIGIN,assets.reference_bank))
   row={'pose':old.pose_record(0,t),'reference':ref,'offset':[dx,dy]};curve.append(row)
   if best is None or ref['margin']>best['reference']['margin']:best,best_field=row,field
 return {'status':'pose_available' if best else 'no_visible_reference_pose','pose':None,'reference':None,**(best or {}),'reference_curve':curve},best_field

def visibility_before_content(records,width,height):
 for record in records:
  record['predicted_visible_copies']=c.visible_copies(record['pose'],width,height) if record.get('pose') else []
  record['visibility_rule']='full192px read-window corners within unpadded received RGB; computed before content'

@torch.no_grad()
def score_copies(rt,assets,records,fields):
 for rec,field in zip(records,fields):
  rec['copies']={}
  if field is None:continue
  for index in rec['predicted_visible_copies']:
   info=information(assets.scores(field,c.COPY_POINTS[index-1],assets.copy_banks[index-1]))
   rec['copies'][str(index)]={**info,'accepted':old.accept({'content':info},c.THRESHOLD)}

def decide(records,classes,mode):
 if mode not in ('single','dual'):raise ValueError(mode)
 allowed=[1] if mode=='single' else [1,2];passes=[];paths=[]
 for i,rec in enumerate(records):
  active=[x for x in rec['predicted_visible_copies'] if x in allowed]
  ok=bool(active) and all(rec['copies'][str(x)]['accepted'] for x in active)
  paths.append({'candidate_index':i,'visible_in_mode':active,'accepted':ok,
    'acceptance_type':'two_copy' if ok and len(active)==2 else 'single_copy' if ok else 'rejected'})
 for group in classes:
  idx=group['representative']
  if paths[idx]['accepted']:passes.append(idx)
 selected=passes[0] if len(passes)==1 else None
 return {'mode':mode,'status':'accepted' if selected is not None else 'ambiguous' if passes else 'rejected',
  'accepted':selected is not None,'selected_index':selected,'passing_representatives':passes,'candidate_decisions':paths,
  'acceptance_type':paths[selected]['acceptance_type'] if selected is not None else 'none'}

@torch.no_grad()
def detect(rt,assets,rgb,scan):
 records,fields,classes,fit=geometry_candidates(rt,assets,rgb,scan)
 direct,df=direct_geometry(rt,assets,rgb,scan['reference_seed'])
 # Neither visibility nor class representatives can depend on content.
 height,width=rgb.shape[-2:];visibility_before_content(records+[direct],width,height)
 score_copies(rt,assets,records+[direct],fields+[df])
 direct_classes=[{'members':[0],'representative':0}] if df is not None else []
 return {'blind':{'candidates':records,'classes':classes,'pair':fit,'proposals':scan['proposals'],
    'decisions':{mode:decide(records,classes,mode) for mode in ('single','dual')}},
  'direct':{'candidates':[direct],'classes':direct_classes,'decisions':{mode:decide([direct],direct_classes,mode) for mode in ('single','dual')}}}

@torch.no_grad()
def truth_read(rt,assets_by_key,rgb,case):
 angle,t=c.pose_truth(case);field=old.encode(rt,geo.rectify(rgb,angle,t));out={};height,width=rgb.shape[-2:]
 for key,assets in assets_by_key.items():
  rec={'pose':old.pose_record(angle,t),'reference':information(assets.scores(field,geo.ORIGIN,assets.reference_bank))}
  visibility_before_content([rec],width,height);score_copies(rt,assets,[rec],[field]);classes=[{'members':[0],'representative':0}]
  out[key]={'candidates':[rec],'classes':classes,'decisions':{mode:decide([rec],classes,mode) for mode in ('single','dual')}}
 return out

def audit(result,scan,assignment,case,width,height,has_markers):
 angle,t=c.pose_truth(case);truth_visible=c.visible_copies({'angle':angle,'translation':t},width,height);rows=[]
 for rec in result['blind']['candidates']:
  if rec.get('pose') is None:rows.append({'strict_geometry':False,'visible_set_correct':False});continue
  pose=rec['pose'];proposals=rec.get('joint_proposals',[rec['proposal']])
  identities=[any(p['site']==m['site'] and p['channel']==m['channel'] for m in assignment['markers']) for p in proposals]
  errs=[math.dist(geo.move(geo.SITES[p['site']],pose['angle'],pose['translation']),geo.move(geo.SITES[p['site']],angle,t)) for p in proposals]
  origin=math.dist(pose['predicted_observed_origin'],geo.move(geo.ORIGIN,angle,t));ae=pose['angle']-angle
  rows.append({'identity_correct':all(identities),'angle_error':ae,'origin_error_px':origin,'marker_error_px':max(errs),
   'strict_geometry':has_markers and all(identities) and abs(ae)<=.5 and origin<=4 and max(errs)<=4,
   'predicted_visible':rec['predicted_visible_copies'],'true_visible':truth_visible,'visible_set_correct':rec['predicted_visible_copies']==truth_visible})
 capture=[]
 for marker in assignment['markers']:
  target=geo.move(geo.SITES[marker['site']],angle,t)
  matches=lambda p:p['site']==marker['site'] and p['channel']==marker['channel'] and math.dist(p['observed_point'],target)<=16
  capture.append({'site':marker['site'],'channel':marker['channel'],'top2':has_markers and any(matches(p) for p in scan['proposals']),
    'first_correct_raw_rank':next((i+1 for i,p in enumerate(scan['all_candidates']) if matches(p)),None)})
 per_mode={}
 for mode,decision in result['blind']['decisions'].items():
  idx=decision['selected_index'];sel=rows[idx] if idx is not None else None
  per_mode[mode]={'selected':sel,'strict_full_chain':bool(sel and decision['accepted'] and sel['strict_geometry'] and sel['visible_set_correct'])}
 return {'true_visible':truth_visible,'candidates':rows,'modes':per_mode,'capture':capture,'top2':any(x['top2'] for x in capture)}
