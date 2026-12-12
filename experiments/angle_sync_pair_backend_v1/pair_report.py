"""Fixed denominators: content decisions primary; geometry separate; all null paths."""
from pathlib import Path
import json

def report(root,a,c,base,cases):
    rows=[];paths=[];regions=[];physical=[]
    for case in cases:
        path=root/'readout'/case['case_id']/'result.json';rec=a.read(path) if path.exists() else dict(status='missing')
        physical.append(rec)
        old=a.read(Path(rec['baseline_path'])) if rec['status']=='completed' else None
        for key in ('main','wrong'):
            row={**case,'key':key,'status':rec['status'],'positive':case['arm'] in c.POSITIVE_ARMS and key=='main'}
            if old:
                original=old['detections'][key]['blind'];new=rec['routes'][key]
                od=original['decisions']['nine'];nd=new['decisions']['nine']
                row.update(old_accepted=od['accepted'],new_accepted=nd['accepted'],old_decision=od['status'],new_decision=nd['status'],
                    old_strict=old['audits'][key]['modes']['nine']['strict_full_chain'],new_strict=rec['audits'][key]['modes']['nine']['strict_full_chain'],
                    content_gain=not od['accepted'] and nd['accepted'],content_loss=od['accepted'] and not nd['accepted'],
                    new_acceptance_type=nd['acceptance_type'],pair_eligible=new['pair']['eligible'],pair_reason=new['pair'].get('reason'),
                    added_branch_count=new['added_branch_count'],baseline_replay=new['baseline_replay_decisions_equal'],
                    direct_accepted=old['detections'][key]['direct']['decisions']['nine']['accepted'],
                    oracle_accepted=old['detections'][key]['oracle']['decisions']['nine']['accepted'],
                    selected_geometry=rec['audits'][key]['modes']['nine']['selected'])
                for route,det in [('original',original),('pair_added',new)]:
                    decision=det['decisions']['nine']
                    for i,cr in enumerate(det['candidates']):
                        paths.append({**case,'key':key,'route':route,'candidate':i,'branch':cr.get('branch','archived'),
                            'pose':cr.get('pose'),'reference':cr.get('reference'),'content_executed':bool(cr.get('copies')),
                            'status':cr.get('status'),'selected':decision['selected_index']==i,**decision['candidate_decisions'][i]})
                        for slot in range(1,10):regions.append({**case,'key':key,'route':route,'candidate':i,'slot':slot,
                            'predicted_readable':slot in cr['predicted_readable_copies'],'read':str(slot) in cr['copies'],
                            'statistics':cr['copies'].get(str(slot))})
            else:row['message']=rec.get('message','missing')
            rows.append(row)
    comparisons=[]
    for arm in c.ARMS:
        for key in ('main','wrong'):
            group=[x for x in rows if x['arm']==arm and x['key']==key]
            comparisons.append(dict(arm=arm,key=key,planned=len(group),completed=sum(x['status']=='completed' for x in group),
                old_content=sum(bool(x.get('old_accepted')) for x in group),new_content=sum(bool(x.get('new_accepted')) for x in group),
                gains=sum(bool(x.get('content_gain')) for x in group),losses=sum(bool(x.get('content_loss')) for x in group),
                old_strict=sum(bool(x.get('old_strict')) for x in group),new_strict=sum(bool(x.get('new_strict')) for x in group),
                ambiguous=sum(x.get('new_decision')=='ambiguous' for x in group),eligible_pairs=sum(bool(x.get('pair_eligible')) for x in group)))
    for name,data in [('paired_readout',rows),('comparison',comparisons),('candidate_paths',paths),('region_readout',regions)]:base.write_csv(root/(name+'.csv'),data)
    pos=[x for x in rows if x['positive']];null=[x for x in rows if not x['positive']]
    changed=[p for p,h in a.read(root/'source_snapshot.json').items() if not Path(p).exists() or a.sha(Path(p))!=h]
    history=[json.loads(line) for line in (root/'cost_history.jsonl').read_text().splitlines()] if (root/'cost_history.jsonl').exists() else []
    summary=dict(stage=a.read(root/'run.json')['stage'],mode=a.read(root/'run.json')['mode'],
        status='completed' if all(x['status']=='completed' for x in rows) and not changed else 'incomplete_or_failed',
        planned_key_conditions=len(rows),completed_key_conditions=sum(x['status']=='completed' for x in rows),
        core_planned=len(pos),old_content_accepted=sum(bool(x.get('old_accepted')) for x in pos),new_content_accepted=sum(bool(x.get('new_accepted')) for x in pos),
        content_gains=sum(bool(x.get('content_gain')) for x in pos),content_losses=sum(bool(x.get('content_loss')) for x in pos),
        old_strict_full_chain=sum(bool(x.get('old_strict')) for x in pos),new_strict_full_chain=sum(bool(x.get('new_strict')) for x in pos),
        null_planned=len(null),old_null_accepts=sum(bool(x.get('old_accepted')) for x in null),new_null_accepts=sum(bool(x.get('new_accepted')) for x in null),
        newly_accepted_nulls=sum(bool(x.get('content_gain')) for x in null),ambiguous=sum(x.get('new_decision')=='ambiguous' for x in rows),
        baseline_replay_decisions_equal=all(x.get('baseline_replay',False) for x in rows),fixed_top2_unchanged=all(x.get('fixed_top2_unchanged',False) for x in physical),
        source_integrity=dict(unchanged=not changed,changed_paths=changed),
        new_encodes_recorded_attempts=sum(x.get('new_encodes',0) for x in history),recorded_attempt_seconds=sum(x.get('seconds',0) for x in history),
        cost_scope='completed/failed attempt logs; abruptly interrupted uncaptured work not measurable; cache can preserve partial scores',
        newly_generated_images=0,optimization_updates=0,front_end_encodes=0,
        missing_or_failed=[{k:x.get(k) for k in ('case_id','key','status','message')} for x in rows if x['status']!='completed'],
        quality_scope='saved RGB unchanged; no new naturalness claim',threshold_status='old content scalar unchanged; added search/acceptance not independently calibrated',
        scientific_status='development backend diagnostic; strict geometry separate from content',automatic_expansion=False)
    summary['development_improvement_check']=bool(summary['status']=='completed' and summary['content_gains']>0 and summary['content_losses']==0 and summary['newly_accepted_nulls']==0)
    a.atomic_json(root/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2))
