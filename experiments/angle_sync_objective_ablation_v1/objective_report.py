"""Post-detection objective comparison; geometry truth never enters detection."""
def enrich(summary,captures,channels,closures,write_csv,root):
    groups={}
    for row in channels:
        groups.setdefault((row['source'],row['arm'],row['angle'],row['key']),[]).append(row)
    comparisons=[]
    for row in captures:
        meta={k:row[k] for k in ('source','arm','angle','key','status')}
        compatible=[v for v in groups.get(tuple(meta[k] for k in ('source','arm','angle','key')),[]) if abs(v['channel']-row['angle'])<=2]
        true_score=max((v['true_score'] for v in compatible if v.get('true_score') is not None),default=None)
        true_margin=max((v['true_margin'] for v in compatible if v.get('true_margin') is not None),default=None)
        rec={**meta,'compatible_true_score':true_score,'compatible_true_margin':true_margin,
             'scope':'post-truth explanation; missing remains missing; no_content has real markers'}
        for measure,true in [('score',true_score),('margin',true_margin)]:
            for label,field in [('false_location','highest_false_location_'+measure),('off_direction_real','highest_real_off_direction_'+measure)]:
                value=row.get(field);rec[field]=value
                rec['compatible_minus_'+label+'_'+measure]=true-value if true is not None and value is not None else None
        rec['compatible_top2']=row.get('pose_compatible_top2')
        rec['only_off_direction_real_top2']=bool(row.get('any_top2') and not row.get('pose_compatible_top2'))
        comparisons.append(rec)
    write_csv(root/'competition_readout.csv',comparisons)
    for arm,info in summary['route_comparison'].items():
        front=[r for r in captures if r['arm']==arm and r['key']=='main']
        back=[r for r in closures if r['arm']==arm and r['key']=='main']
        info.update(only_off_direction_real_top2=sum(bool(r.get('any_top2') and not r.get('pose_compatible_top2')) for r in front),
            center_capture=sum(bool(r.get('pose_compatible_top2')) for r in front if r['angle'] in range(-20,21,2)),
            integer_midpoint_capture=sum(bool(r.get('pose_compatible_top2')) for r in front if r['angle'] in range(-19,20,2)),
            fractional_capture=sum(bool(r.get('pose_compatible_top2')) for r in front if not float(r['angle']).is_integer()),
            nonzero_backend_planned=sum(r['angle']!=0 for r in back),
            nonzero_blind_accepted=sum(r['angle']!=0 and bool(r.get('blind_accepted')) for r in back),
            oracle_accepted=sum(bool(r.get('oracle_accepted')) for r in back))
    summary['reuse']=dict(images=4,historical_updates=64,front_physical=270,backend_key_records=60,new_model_calls=0)
    summary['new_evaluation_plan']=dict(front_physical=360,front_key_records=720,front_encodes=5760,backend_key_records=80)
    summary['numerical_gate_scope']='all-arm complete coverage including archived D; not an incremental objective selection gate'
    summary['paired_objective_changes']={}
    for new,old in [('score','D'),('direction','score'),('direction','D')]:
        left=summary['route_comparison'][new];right=summary['route_comparison'][old]
        summary['paired_objective_changes'][new+'-'+old]={
            'compatible_capture_delta':left['marker_front_captured']-right['marker_front_captured'],
            'off_direction_occupancy_delta':left['only_off_direction_real_top2']-right['only_off_direction_real_top2'],
            'nonzero_content_delta':left['nonzero_blind_accepted']-right['nonzero_blind_accepted'],
            'scope':'paired gains/losses and null paths remain separately reported; no automatic winner'}
