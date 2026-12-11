"""Fixed-denominator paired report; no test-derived threshold or detector choice."""
import json,statistics

PAIRS=(('padding_same_runtime','writer_common','padded_single_common'),
       ('phases_same_archive_common','archived_single_common','padded16_common'),
       ('phases_same_archive_deployment','archived_single_deployment','padded16_deployment'),
       ('single_search_extent','padded_single_common','padded_single_deployment'),
       ('sixteen_search_extent','padded16_common','padded16_deployment'),
       ('phase0_replay','archived_single_common','padded_single_common'))
METRICS=('compatible_true_score','compatible_true_margin','highest_false_location_score','highest_false_location_margin',
         'highest_real_off_direction_score','highest_real_off_direction_margin','compatible_false_score_gap',
         'compatible_false_margin_gap','compatible_off_direction_score_gap','compatible_off_direction_margin_gap',
         'candidate_count','sampled_window_count','maximum_legal_score')

def report(root,a,p,c,cases,write_csv):
    rows=[];channels=[];local=[];paired=[];replay=[];failures=[];complete=0
    for case in cases():
        path=root/'readout'/case['case_id']/'result.json'
        rec=a.read(path) if path.exists() else dict(status='missing')
        status=rec['status'];complete+=status=='completed'
        if status!='completed':failures.append(dict(**case,status=status,message=rec.get('message')))
        for key in ('main','wrong'):
            common=dict(**case,key=key,status=status)
            for variant in p.VARIANTS:
                audit=rec.get('audits',{}).get(key,{}).get(variant,{})
                rows.append(dict(**common,variant=variant,pose_compatible_top2=audit.get('pose_compatible_top2'),
                    any_top2=audit.get('any_top2'),off_direction_real_top2=len(audit['off_direction_real_top2']) if audit else None,
                    **{k:audit.get(k) for k in METRICS}))
                by_id={(x['site'],x['channel']):x for x in audit.get('channels',[])}
                for idx in c.LAYOUT['assignments'][case['source']]:
                    ident=c.IDENTITIES[idx];row=by_id.get((ident['site'],ident['channel']),{})
                    channels.append(dict(**common,variant=variant,marker_index=idx,**ident,
                        **{k:v for k,v in row.items() if k not in ('site','channel')}))
            if status!='completed':continue
            replay.append(dict(**common,**rec['replay'][key]))
            for input_path,bank in rec['local'][key].items():
                for idx,values in bank.items():
                    for value in values:
                        local.append(dict(**common,input_path=input_path,marker_index=int(idx),**c.IDENTITIES[int(idx)],
                            phase_x=value['phase'][0],phase_y=value['phase'][1],**{k:v for k,v in value.items() if k!='phase'},
                            scope='truth-nearest diagnostic only; never blind phase selection'))
        for key in ('main','wrong'):
            for name,left,right in PAIRS:
                l=rec.get('audits',{}).get(key,{}).get(left,{});rr=rec.get('audits',{}).get(key,{}).get(right,{})
                row=dict(**case,key=key,status=status,comparison=name,left=left,right=right,
                    gain=(not l['pose_compatible_top2'] and rr['pose_compatible_top2']) if l and rr else None,
                    loss=(l['pose_compatible_top2'] and not rr['pose_compatible_top2']) if l and rr else None)
                for metric in METRICS:
                    lv,rv=l.get(metric),rr.get(metric);row['delta_'+metric]=rv-lv if lv is not None and rv is not None else None
                paired.append(row)
    write_csv(root/'path_comparison.csv',rows);write_csv(root/'channel_comparison.csv',channels)
    write_csv(root/'local_phase_diagnostics.csv',local);write_csv(root/'paired_path_changes.csv',paired);write_csv(root/'phase0_replay.csv',replay)
    grouped=[];deltas=[]
    for arm in c.ARMS:
        for key in ('main','wrong'):
            for variant in p.VARIANTS:
                xs=[x for x in rows if x['arm']==arm and x['key']==key and x['variant']==variant]
                grouped.append(dict(arm=arm,key=key,variant=variant,planned=len(xs),completed=sum(x['status']=='completed' for x in xs),
                    compatible_captured=sum(x['pose_compatible_top2'] is True for x in xs),
                    actual_marker_captured=sum(x['any_top2'] is True for x in xs),
                    legal_response_rows=sum(x.get('candidate_count',0)>0 for x in xs if x.get('candidate_count') is not None),
                    scope='no_content contains markers; wrong/unmarked responses not content accepts or FPR'))
            for name,_,_ in PAIRS:
                xs=[x for x in paired if x['arm']==arm and x['key']==key and x['comparison']==name]
                row=dict(arm=arm,key=key,comparison=name,planned=len(xs),completed=sum(x['status']=='completed' for x in xs),
                    gains=sum(x['gain'] is True for x in xs),losses=sum(x['loss'] is True for x in xs))
                for metric in METRICS:
                    values=[x['delta_'+metric] for x in xs if x['delta_'+metric] is not None]
                    row['paired_n_'+metric]=len(values);row['median_delta_'+metric]=statistics.median(values) if values else None
                deltas.append(row)
    write_csv(root/'comparison.csv',grouped);write_csv(root/'paired_summary.csv',deltas)
    # Check small controlling inputs and all RGB again; large candidates were SHA checked when consumed.
    snap=a.read(root/'source_snapshot.json');changed=[name for name,sha in snap.items() if not __import__('pathlib').Path(name).exists() or a.sha(__import__('pathlib').Path(name))!=sha]
    cost=[json.loads(x) for x in (root/'cost_history.jsonl').read_text().splitlines()] if (root/'cost_history.jsonl').exists() else []
    summary=dict(stage='saved_RGB_padding_phase_path_diagnostic_v1',status='completed' if complete==len(cases()) and not changed else 'incomplete_or_changed',
        planned_physical=len(cases()),completed_physical=complete,planned_key_records=2*len(cases()),
        planned_variant_rows=2*len(cases())*len(p.VARIANTS),reported_variant_rows=len(rows),missing_or_failed=failures,
        source_integrity=dict(unchanged=not changed,changed_paths=changed,scope='input hashes checked at consumption; RGB and controlling records checked again at report'),
        new_encodes=sum(x.get('new_calls',{}).get('encode',0) for x in cost),read_seconds=sum(x['seconds'] for x in cost),
        interrupted_reads=(root/'interrupted_reads.jsonl').read_text().count('\n') if (root/'interrupted_reads.jsonl').exists() else 0,
        interrupted_work_cost='uncommitted work may be repeated; not included in committed cost total',
        replay_top2_equal=sum(x['top2_decisions_equal'] for x in replay),replay_planned=2*len(cases()),
        replay_max_score_error=max((x['max_score_error'] for x in replay if x['max_score_error'] is not None),default=None),
        replay_max_nearest_error=max((x['max_nearest_error'] for x in replay if x['max_nearest_error'] is not None),default=None),
        newly_generated_images=0,optimization_updates=0,backend_executed=False,loaded_models=['VAE encoder only'],
        local_diagnostic='truth-nearest/phase sensitivity only; fixed EVAL dictionary, saved quantized RGB, not exact TRAIN loss replay',
        phase_attribution='compare archive single versus archive16; fresh pad pair isolates padding in same runtime; replay drift separately reported',
        quality_scope='saved images unchanged; no new quality claim',threshold_status='unchanged ranks; no content decisions or FPR calibration',
        scientific_status='two-source read-path diagnostic only; no automatic repair or carrier decision',automatic_expansion=False)
    a.atomic_json(root/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2))
