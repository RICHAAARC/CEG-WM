"""Build the isolated runtime from the frozen 21-channel implementation."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'angle_sync_21channel_v1'

def swap(text,old,new):
    if old not in text:raise ValueError('Missing frozen source fragment: '+old[:80])
    return text.replace(old,new)

def main():
    t=(OLD/'method21.py').read_text()
    a=t.index('POINTS=');z=t.index('FRACTIONAL=',a)
    t=t[:a]+'''from pathlib import Path
LAYOUT=json.loads((Path(__file__).resolve().parent/'public_layout.json').read_text())
POINTS=tuple(tuple(p) for p in LAYOUT['points'])
CHANNELS=list(range(-20,21,2))
IDENTITIES=LAYOUT['identities']
ARMSPECS={'A':(3.5,1.,True),'B':(4.5,1.,True),'C':(3.5,4.,True),'D':(4.5,4.,True),'D_no_content':(4.5,4.,False)}
''' +t[z:]
    t=swap(t,"ARMS=['nine','no_content','unmarked']","ARMS=['A','B','C','D','D_no_content','unmarked']")
    start=t.index('CONFIG=dict(');end=t.index('\ndef marker_mask',start)
    t=t[:start]+'''CONFIG=dict(stage='subject_priority_carrier_budget_factorial_v1',sources=SOURCES,arms=ARMS,
 channels=CHANNELS,points=POINTS,identities=IDENTITIES,public_layout=LAYOUT,
 pre_rotation='minus channel, whole identity',marker_side=12,radii=[3.5,4.5],sync_energy_multipliers=[1,4],
 content_positions_changed=False,content_supports='exact frozen nine-region masks, including old fixed holes',
 angles=ANGLES,backend_angles=BACKEND_ANGLES,source_generation=False,updates=16,relative_l2=.048,
 stronger_total_relative_l2=.048*math.sqrt(2.5),learning_rate=.08,
 denominator='exact old three24-window union1600cells; frozen absolute cap per source',
 allocation='sync .5*multiplier; reference .25; nine content .25; missing content not redistributed',
 training='unchanged identity rank plus margin spatial competition;21 marker views +3 reference/content views; .4/.6 total weights',
 reader='union public dictionary for both sources, winner_score,16phases,NMS,top2,original view only',
 content_threshold=old.THRESHOLD,threshold_status='development scalar only; expanded dictionary uncalibrated',
 initialization='fixed keyed templates times96; new16 committed updates per source/arm',
 quality_review='all10 images pending; noPSNR gate',automatic_expansion=False)
''' +t[end:]
    t=swap(t,"def marker_mask(device='cpu'):","def marker_mask(device='cpu',radius=3.5):")
    t=swap(t,'((3.5-torch.hypot(x,y))/1.)','((radius-torch.hypot(x,y))/1.)')
    t=swap(t,"def __init__(self,device,training=False,master=old.MASTER):","def __init__(self,device,training=False,master=old.MASTER,radius=3.5,multiplier=1.,source=None):\n  self.radius,self.multiplier=radius,multiplier\n  self.active_indices=LAYOUT['assignments'][source] if source is not None else None")
    t=swap(t,"marker_mask(self.device))","marker_mask(self.device,self.radius))")
    t=swap(t,"def assignment(source):return dict(source=source,markers=copy.deepcopy(IDENTITIES))","def assignment(source):return dict(source=source,markers=[copy.deepcopy(IDENTITIES[i]) for i in LAYOUT['assignments'][source]])")
    t=swap(t,"out=[dict(name='marker'+str(x['channel']),key=assets.keys[i],point=POINTS[x['site']],angle=-x['channel'],side=12,share=.5/21) for i,x in enumerate(IDENTITIES)]", "if assets.active_indices is None:raise ValueError('Writer requires explicit embed-side assignment')\n out=[dict(name='marker'+str(IDENTITIES[i]['channel']),key=assets.keys[i],point=POINTS[IDENTITIES[i]['site']],angle=-IDENTITIES[i]['channel'],side=12,share=.5*assets.multiplier/21,radius=assets.radius) for i in assets.active_indices]")
    t=swap(t,"return marker_mask(device) if spec['side']==12", "return marker_mask(device,spec['radius']) if spec['side']==12")
    t=swap(t,"specs=components(Assets('cpu',True),'nine');used=", "specs=components(Assets('cpu',True,radius=radius,source=source),'nine');used=")
    t=swap(t,'def geometry_check():','def geometry_check(source,radius=4.5):')
    t=swap(t,'for idx,marker in enumerate(IDENTITIES):',"for idx in assets.active_indices:\n    marker=IDENTITIES[idx]")
    t=swap(t,"[point(x['site'],angle) for x in IDENTITIES]","[point(IDENTITIES[i]['site'],angle) for i in assets.active_indices]")
    # Stored-dtype norm checks remain the original code; only sync share changes.
    t=swap(t,"actual_delta_norm=float(norm.detach()),relative_l2_old_union", "actual_delta_norm=float(norm.detach()),total_absolute_limit=float(limit.detach()),relative_l2_old_union")
    (HERE/'method21.py').write_text(t)

    t=(OLD/'reader21.py').read_text()
    t=swap(t,'def audit(scan,lattices,angle,has_markers):','def audit(scan,lattices,angle,has_markers,source):')
    t=swap(t,"targets=[c.point(x['site'],angle) for x in c.IDENTITIES]", "active=c.LAYOUT['assignments'][source]\n targets={i:c.point(c.IDENTITIES[i]['site'],angle) for i in active}")
    t=swap(t,'for q in targets)]','for q in targets.values())]')
    t=swap(t,"false=[p for p in candidates if all(","false=[p for p in candidates if not has_markers or all(")
    t=swap(t,"not has_markers or math.dist(p['observed_point'],targets[p['marker_index']])>16", "not has_markers or p['marker_index'] not in targets or math.dist(p['observed_point'],targets[p['marker_index']])>16")
    t=swap(t,'for idx,identity in enumerate(c.IDENTITIES):',"for idx in active:\n  identity=c.IDENTITIES[idx]")
    t=swap(t,"return dict(channels=rows,any_top2", "real_off_direction=[p for p in pp if has_markers and p['marker_index'] in targets and math.dist(p['observed_point'],targets[p['marker_index']])<=16 and abs(angle-p['channel'])>2]\n return dict(off_direction_real_top2=real_off_direction,channels=rows,any_top2")
    t=swap(t,"return dict(off_direction_real_top2=real_off_direction,channels=rows", "all_off_direction=[p for p in candidates if has_markers and p['marker_index'] in targets and math.dist(p['observed_point'],targets[p['marker_index']])<=16 and abs(angle-p['channel'])>2]\n return dict(highest_real_off_direction_score=max((p['winner_score'] for p in all_off_direction),default=None),highest_real_off_direction_margin=max((p['marker_margin'] for p in all_off_direction),default=None),off_direction_real_top2=real_off_direction,channels=rows")
    (HERE/'reader21.py').write_text(t)

    t=(OLD/'run21.py').read_text()
    t=swap(t,'def recpath(root,case):', '''def keys(case):return ('small_main','small_wrong','large_main','large_wrong') if case['arm']=='unmarked' else ('main','wrong')
def main_key(key):return key.endswith('main')
def has_markers(case,key):return case['arm']!='unmarked' and main_key(key)
def bank_for_case(rt,case):
 if case['arm']=='unmarked':
  return {key:c.Assets(rt.device,master=c.old.MASTER if main_key(key) else c.old.WRONG_MASTER,radius=3.5 if key.startswith('small') else 4.5) for key in keys(case)}
 radius,_,_=c.ARMSPECS[case['arm']]
 return {key:c.Assets(rt.device,master=c.old.MASTER if key=='main' else c.old.WRONG_MASTER,radius=radius) for key in keys(case)}
def recpath(root,case):''')
    t=swap(t,"geometry=c.geometry_check();a.atomic_json(root/'public_layout.json',geometry)","geometry={sid:c.geometry_check(sid) for sid in c.SOURCES};a.atomic_json(root/'public_layout.json',dict(frozen=c.LAYOUT,geometry=geometry))")
    t=swap(t,'new_images=4,updates=64,training_encode_backward_views=1536','new_images=10,updates=160,training_encode_backward_views=3840')
    t=swap(t,'planned_key_conditions=len(cases())*2','planned_key_conditions=sum(len(keys(x)) for x in cases())')
    t=swap(t,'planned_backend_key_conditions=60','planned_backend_key_conditions=140')
    t=swap(t,'backend_max_reference_encodes=60*2*256','backend_max_reference_encodes=140*2*256')
    # Public diagram includes both source layouts; detector always uses their union.
    start=t.index('def draw_layout(root):');end=t.index('\ndef terminal',start)
    t=t[:start]+'''def draw_layout(root):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(14,7))
 for ax,sid in zip(axes,c.SOURCES):
  z=w.torch.zeros(1,1,64,64)
  assets=c.Assets('cpu',True,radius=4.5,source=sid)
  for i,spec in enumerate(c.components(assets,'nine'),1):z=c.geo.insert(z,(c.mask_for(spec,'cpu')>0).float()*i,spec['point'])
  from matplotlib.colors import ListedColormap
  palette=ListedColormap(['#f8f8f8']+[plt.cm.tab20.colors[i%20] for i in range(31)])
  ax.imshow(z[0,0].numpy(),extent=(0,512,512,0),cmap=palette,vmin=0,vmax=31,interpolation='nearest')
  for idx in assets.active_indices:
   identity=c.IDENTITIES[idx];px,py=c.POINTS[identity['site']]
   ax.text(px,py,str(identity['channel']),ha='center',va='center',fontsize=8,bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
  for i,(x,y) in enumerate(c.old.COPY_POINTS,1):ax.text(x,y,'C'+str(i),ha='center',color='red')
  ax.text(256,256,'REF',ha='center',color='white');ax.set_title(sid+' subject-priority large supports')
 fig.tight_layout();fig.savefig(root/'public_layout.png',dpi=130);plt.close(fig)
''' +t[end:]
    t=swap(t,"for arm in ('nine','no_content')", "for arm in c.ARMSPECS")
    t=swap(t,"assets=c.Assets(rt.device,True)\n  for n,(sid,arm)","assets=None\n  for n,(sid,arm)")
    t=swap(t,"params=c.optimize(rt,cache,assets,c.assignment(sid),arm,dest)","radius,multiplier,content=c.ARMSPECS[arm]\n    assets=c.Assets(rt.device,True,radius=radius,multiplier=multiplier,source=sid)\n    write_arm='nine' if content else 'no_content'\n    params=c.optimize(rt,cache,assets,c.assignment(sid),write_arm,dest)")
    t=swap(t,"c.make_field(params,z,None,arm,assets)","c.make_field(params,z,None,write_arm,assets)")
    t=swap(t,"del assets;m.clear();assets_by_key={key:c.Assets(rt.device,master=c.old.MASTER if key=='main' else c.old.WRONG_MASTER) for key in ('main','wrong')}","del assets;m.clear();banks={arm:bank_for_case(rt,dict(arm=arm)) for arm in c.ARMS}")
    t=swap(t,"tick=time.perf_counter();path=recpath(root,case);", "assets_by_key=banks[case['arm']]\n   tick=time.perf_counter();path=recpath(root,case);")
    t=swap(t,"r.audit(scans[k],lattices[k],case['angle'],case['arm']!='unmarked' and k=='main')", "r.audit(scans[k],lattices[k],case['angle'],has_markers(case,k),case['source'])")
    t=swap(t,"tick=time.perf_counter();path=root/'closure'/case['case_id']/'result.json';", "assets_by_key=banks[case['arm']]\n   tick=time.perf_counter();path=root/'closure'/case['case_id']/'result.json';")
    t=swap(t,"case['arm']!='unmarked' and key=='main'", "has_markers(case,key)")
    t=swap(t,"for key in ('main','wrong'):", "for key in keys(case):")
    t=swap(t,"for identity in c.IDENTITIES:channels.append", "for identity in c.assignment(case['source'])['markers']:channels.append")
    t=swap(t,"x['arm']=='nine' and x['key']=='main'", "x['arm'] in ('A','B','C','D') and x['key']=='main'")
    t=swap(t,"len(images)==4", "len(images)==10")
    t=swap(t,"planned_new_images=4", "planned_new_images=10")
    t=swap(t,"planned_updates=64", "planned_updates=160")
    t=swap(t,"completed_physical_conditions=sum(x['status']=='completed' for x in captures)//2", "completed_physical_conditions=sum(terminal(recpath(root,x)) and a.read(recpath(root,x))['status']=='completed' for x in cases())")
    t=swap(t,"quality_review='pending all4 new images'", "quality_review='pending all10 new images'")
    t=swap(t,"if k not in ('channels','scope')", "if k not in ('channels','scope')")
    # Independent arm tables: 90 marker-positive front conditions /10 core backend per arm.
    anchor="a.atomic_json(root/'summary.json',summary);print"
    replacement="""summary['route_comparison']={arm:dict(core_planned=sum(x['arm']==arm for x in pp),
   core_content_accepted=sum(x['arm']==arm and bool(x.get('blind_accepted')) for x in pp),
   core_strict_full_chain=sum(x['arm']==arm and bool(x.get('strict_full_chain')) for x in pp),
   marker_front_planned=sum(x['arm']==arm for x in positive),
   marker_front_captured=sum(x['arm']==arm and bool(x.get('pose_compatible_top2')) for x in positive),
   wrong_planned=sum(x['arm']==arm and not main_key(x['key']) for x in closures),
   wrong_accepted=sum(x['arm']==arm and not main_key(x['key']) and bool(x.get('blind_accepted')) for x in closures)) for arm in c.ARMSPECS}
 a.atomic_json(root/'summary.json',summary);print"""
    t=swap(t,anchor,replacement)
    t=swap(t,"summary=dict(stage=c.CONFIG['stage'],status=", "summary=dict(stage=c.CONFIG['stage'],mode=a.read(root/'run.json')['mode'],status=")
    t=swap(t,"a.atomic_json(root/'summary.json',summary);print", "from factorial_report import paired\n paired(channels,closures,captures,write_csv,root)\n a.atomic_json(root/'summary.json',summary);print")
    (HERE/'run21.py').write_text(t)
    for name in ('method21.py','reader21.py','run21.py'):compile((HERE/name).read_text(),name,'exec')

if __name__=='__main__':main()
