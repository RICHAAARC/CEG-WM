"""Report-only repair. No torch, diffusers, optimization, generation or model calls."""
import argparse,csv,hashlib,json,time
from pathlib import Path
from types import SimpleNamespace

EXPECTED_RUN='78c0152c79123390fae2'
REPAIR_NAME='report_repair_v1'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def atomic_json(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(p)
def write_csv(p,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row));tmp=p.with_suffix('.csv.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
    tmp.replace(p)
def cases():
    return [{'source':sid,'arm':arm,'attack':attack,'case_id':sid+'/'+arm+'/'+attack['name']} for sid in c.CONFIG['sources'] for arm in c.CONFIG['arms'] for attack in c.CASES]
def records(source):
    out=[]
    for case in cases():
        p=source/'readout'/case['case_id']/'result.json'
        row=read(p) if p.exists() else {**case,'status':'missing'}
        if row['case_id']!=case['case_id']:raise ValueError('Case identity mismatch')
        out.append(row)
    return out
def snapshot(source,output):
    return {str(p.relative_to(source)):sha(p) for p in sorted(source.rglob('*')) if p.is_file() and not p.is_relative_to(output)}
def unchanged(source):return snapshot(source,OUTPUT)==PROTECTED
a=SimpleNamespace(read=read,atomic_json=atomic_json)
base=SimpleNamespace(write_csv=write_csv)

def report(root,args):
 input_root=args.source;rr=records(input_root);rows=[];paths=[];copies=[]
 for rec in rr:
  for key in ('main','wrong'):
   for mode in ('single','dual'):
    meta={k:rec[k] for k in ('source','arm','case_id','status')};meta.update(key=key,mode=mode,attack=rec['attack']['name']);row=dict(meta)
    if rec['status']=='completed':
     det=rec['detections'][key];audit=det['audit'];bd=det['blind']['decisions'][mode];ga=audit['modes'][mode]
     row.update(direct_accept=det['direct']['decisions'][mode]['accepted'],blind_accept=bd['accepted'],oracle_accept=det['oracle']['decisions'][mode]['accepted'],
      blind_status=bd['status'],acceptance_type=bd['acceptance_type'],top2=audit['top2'],strict_full_chain=ga['strict_full_chain'],
      **(ga['selected'] or {}))
     # Selected geometry already contains true_visible. Normalize once after
     # merging, including when there is no selected pose; never pass it twice.
     row['true_visible']=json.dumps(audit['true_visible'])
     if 'predicted_visible' in row:row['predicted_visible']=json.dumps(row['predicted_visible'])
     for route in ('direct','blind','oracle'):
      route_data=det[route];decision=route_data['decisions'][mode];idx=decision['selected_index'];selected=route_data['candidates'][idx] if idx is not None else None
      paths.append({**meta,'route':route,'accepted':decision['accepted'],'decision':decision['status'],'acceptance_type':decision['acceptance_type'],
       'estimated_angle':selected['pose']['angle'] if selected else None,'predicted_visible':json.dumps(selected['predicted_visible_copies']) if selected else None})
      for ci,candidate in enumerate(route_data['candidates']):
       for slot in (1,2):
        value=candidate['copies'].get(str(slot));copies.append({**meta,'route':route,'candidate':ci,'copy':slot,
         'predicted_fully_visible':slot in candidate['predicted_visible_copies'],'required_in_mode':slot in decision['candidate_decisions'][ci]['visible_in_mode'],
         'read':value is not None,'rank':value['rank'] if value else None,'margin':value['margin'] if value else None,
         'copy_accept':value['accepted'] if value else None,'selected':ci==idx})
    else:
     row['message']=rec.get('message','missing')
     for route in ('direct','blind','oracle'):paths.append({**meta,'route':route,'message':row['message']})
    rows.append(row)
 for name,data in [('paired_readout',rows),('content_paths',paths),('copy_readout',copies)]:base.write_csv(root/(name+'.csv'),data)
 def tally(q):return {'planned':len(q),'completed':sum(x['status']=='completed' for x in q),
  **{k:sum(bool(x.get(k)) for x in q) for k in ('direct_accept','blind_accept','oracle_accept','strict_full_chain','top2')},
  'ambiguous':sum(x.get('blind_status')=='ambiguous' for x in q),'single_copy_accepts':sum(x.get('acceptance_type')=='single_copy' for x in q),
  'two_copy_accepts':sum(x.get('acceptance_type')=='two_copy' for x in q)}
 groups=[{'arm':arm,'mode':mode,'key':key,'attack':attack['name'],**tally([x for x in rows if x['arm']==arm and x['mode']==mode and x['key']==key and x['attack']==attack['name']])}
  for arm in c.CONFIG['arms'] for mode in ('single','dual') for key in ('main','wrong') for attack in c.CASES]
 base.write_csv(root/'comparison.csv',groups)
 costs=[];images=[]
 for sid in c.CONFIG['sources']:
  for arm in ('single','dual','no_content'):
   p=input_root/'optimization'/sid/arm/'cost.json'
   if p.exists():costs.append({'source':sid,'arm':arm,**a.read(p)})
   p=input_root/'images'/sid/arm/'complete.json'
   if p.exists():images.append(a.read(p))
 a.atomic_json(root/'writer_cost.json',costs)
 nulls=[x for x in rows if x['arm'] in ('no_content','unmarked') or x['key']=='wrong']
 summary={'stage':c.CONFIG['stage'],'status':'completed' if all(x['status']=='completed' for x in rr) and len(images)==6 else 'incomplete',
  'planned_new_images':6,'completed_new_images':len(images),'planned_updates':96,'committed_updates':sum(x['committed'] for x in costs),
  'planned_physical_conditions':32,'completed_physical_conditions':sum(x['status']=='completed' for x in rr),
  'planned_key_mode_conditions':128,'completed_key_mode_conditions':sum(x['status']=='completed' for x in rows),'content_path_rows':len(paths),
  'primary_single':tally([x for x in rows if x['arm']==x['mode']=='single' and x['key']=='main']),
  'primary_dual':tally([x for x in rows if x['arm']==x['mode']=='dual' and x['key']=='main']),
  'nulls':tally(nulls),'source_unchanged':unchanged(input_root),'source_generation':False,
  'threshold':c.THRESHOLD,'threshold_status':'unchanged development scalar, neither single nor dual complete search calibrated',
  'quality_review':'pending all6 new marked images, especially test04 sky','scientific_status':'two-source repetition/partial-loss mechanism development, not bits/ECC/generalization/FPR',
  'read_vae_encodes':sum(x.get('cost',{}).get('vae_encodes',0) for x in rr),'read_attempt_seconds':sum(x.get('attempt_seconds',0) for x in rr),
  'missing_or_failed':[x['case_id'] for x in rr if x['status']!='completed'],'automatic_expansion':False,'old_45_5_failure':'unchanged, not retested or repaired'}
 a.atomic_json(root/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(2,2,figsize=(12,7))
 for i,sid in enumerate(c.CONFIG['sources']):
  for k,mode in enumerate(('single','dual')):
   ax=axes[i,k]
   for route in ('direct','blind','oracle'):
    q=[x for x in paths if x['source']==sid and x['arm']==mode and x['mode']==mode and x['key']=='main' and x['route']==route]
    ax.plot(range(4),[int(x['accepted']) if x['status']=='completed' else float('nan') for x in q],'o-',label=route)
   ax.set_title(sid+' '+mode+' content acceptance');ax.set_xticks(range(4),['clean','46deg','drop copy1','drop copy2']);ax.set_ylim(-.05,1.05);ax.set_yticks([0,1]);ax.legend();ax.grid(alpha=.2)
 fig.tight_layout();fig.savefig(root/'comparison.png',dpi=140);plt.close(fig)

def main():
    global c,OUTPUT,PROTECTED
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True)
    args=parser.parse_args();source=args.source.resolve()
    if source.name!=EXPECTED_RUN:raise ValueError('Unexpected run; do not repair a different experiment')
    original=read(source/'run.json');cfg=original['config']
    if original['stage']!='two_copy_content_crop_closure_v1' or original['mode']!='sd35_real':raise ValueError('Wrong stage/mode')
    if cfg['sources']!=['test03','test04'] or cfg['arms']!=['single','dual','no_content','unmarked']:raise ValueError('Frozen roster mismatch')
    c=SimpleNamespace(CONFIG=cfg,CASES=cfg['cases'],THRESHOLD=cfg['content_threshold'])
    OUTPUT=source/REPAIR_NAME
    if OUTPUT.is_symlink() or not OUTPUT.resolve().is_relative_to(source):raise ValueError('Unsafe repair directory')
    tick=time.perf_counter();PROTECTED=snapshot(source,OUTPUT)
    identity={'source_run':str(source),'source_run_sha256':sha(source/'run.json'),'repair_code_sha256':sha(__file__)}
    OUTPUT.mkdir(exist_ok=True)
    if (OUTPUT/'repair_identity.json').exists() and read(OUTPUT/'repair_identity.json')!=identity:raise ValueError('Repair identity changed; use a separate repair version')
    if (OUTPUT/'source_snapshot_before.json').exists() and read(OUTPUT/'source_snapshot_before.json')!=PROTECTED:raise ValueError('Saved source changed since repair')
    atomic_json(OUTPUT/'repair_identity.json',identity);atomic_json(OUTPUT/'source_snapshot_before.json',PROTECTED)
    if (OUTPUT/'summary.json').exists() and read(OUTPUT/'summary.json').get('report_repair',{}).get('status')=='completed':
        print('Existing complete repair reused:',OUTPUT);return
    missing=[]
    for case in cases():
        p=source/'readout'/case['case_id']/'result.json'
        if not p.exists():missing.append(str(p))
    for sid in cfg['sources']:
        for arm in ('single','dual','no_content'):
            p=source/'images'/sid/arm/'image.png';meta=p.with_name('complete.json')
            if not p.exists() or not meta.exists():missing.append(str(p));continue
            if sha(p)!=read(meta)['image_sha256']:raise ValueError('Image checksum mismatch: '+str(p))
            cost=source/'optimization'/sid/arm/'cost.json'
            if not cost.exists():missing.append(str(cost));continue
            v=read(cost)
            if v['committed']!=16 or v['reserved']!=16:raise ValueError('Unexpected writer ledger')
    if missing:
        atomic_json(OUTPUT/'missing_inputs.json',missing)
        raise ValueError('Missing saved inputs; no generation or optimization attempted')
    report(OUTPUT,args)
    if not unchanged(source):raise ValueError('Protected source files changed during report repair')
    summary=read(OUTPUT/'summary.json')
    summary['report_repair']={'stage':'two_copy_crop_report_only_repair_v1','status':'completed',**identity,
       'original_run_identity_unchanged':True,'scientific_inputs_unchanged':True,'protected_files':len(PROTECTED),
       'newly_generated_images':0,'optimization_updates':0,'model_calls':0,'loaded_models':[],
       'fix':'merge selected geometry once; then serialize true_visible/predicted_visible consistently',
       'source_integrity_scope':'all saved files under source run; external source cache is not reloaded',
       'seconds':time.perf_counter()-tick}
    atomic_json(OUTPUT/'summary.json',summary)
    print('修复结果目录：',OUTPUT);print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
