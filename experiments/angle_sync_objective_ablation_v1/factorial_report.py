"""Paired post-detection summaries; missing statistics stay missing."""
PAIRS=(('score','D'),('direction','score'),('direction','D'))

def paired(channels,closures,captures,write_csv,root):
    index={(r['source'],r['arm'],r['angle'],r.get('site'),r.get('channel')):r for r in channels if r['key']=='main'}
    fields=('true_score','true_margin','highest_false_location_score','highest_false_location_margin',
            'score_gap','margin_gap','first_correct_raw_rank','first_correct_nms_rank')
    rows=[]
    for key,left in index.items():
        source,arm,angle,site,channel=key
        for new,old in PAIRS:
            if arm!=new:continue
            right=index.get((source,old,angle,site,channel),{})
            row=dict(source=source,new=new,old=old,angle=angle,site=site,channel=channel,
                     new_status=left['status'],old_status=right.get('status','missing'),
                     new_top2=left.get('top2'),old_top2=right.get('top2'))
            for f in fields:
                a,b=left.get(f),right.get(f);row['new_'+f]=a;row['old_'+f]=b
                row['delta_'+f]=a-b if a is not None and b is not None else None
            for name,data in [('new',left),('old',right)]:
                phases=data.get('nearest_phase_diagnostics',[])
                row[name+'_diagnostic_best_score']=max((v['target_score'] for v in phases),default=None)
                row[name+'_diagnostic_best_margin']=max((v['target_margin'] for v in phases),default=None)
            for f in ('diagnostic_best_score','diagnostic_best_margin'):
                a,b=row['new_'+f],row['old_'+f];row['delta_'+f]=a-b if a is not None and b is not None else None
            rows.append(row)
    write_csv(root/'factorial_channel_pairs.csv',rows)
    ci={(r['source'],r['arm'],r['angle']):r for r in closures if r['key']=='main'}
    pairs=[]
    for (source,arm,angle),left in ci.items():
        for new,old in PAIRS:
            if arm!=new:continue
            right=ci.get((source,old,angle),{})
            row=dict(source=source,new=new,old=old,angle=angle,new_status=left['status'],old_status=right.get('status','missing'))
            for f in ('direct_accepted','blind_accepted','oracle_accepted','strict_full_chain'):
                row['new_'+f]=left.get(f);row['old_'+f]=right.get(f)
                row['gain_'+f]=bool(left[f] and not right[f]) if f in left and f in right else None
                row['loss_'+f]=bool(right[f] and not left[f]) if f in left and f in right else None
            pairs.append(row)
    write_csv(root/'factorial_closure_pairs.csv',pairs)
