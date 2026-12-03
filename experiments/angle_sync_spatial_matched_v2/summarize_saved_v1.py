"""Read-only v1 score supplement; no model, re-embedding, or matched-code claim."""
import argparse,hashlib,json
from pathlib import Path
import spatial_bootstrap
from common import a,b
from assets import Assets
from response_diagnostics import candidate_metrics,build_pairs


def supplement(source,output):
    if source.resolve().is_relative_to(output.resolve()) or output.resolve().is_relative_to(source.resolve()):
        raise ValueError('Supplement output must not overlap old run')
    manifest={};rows=[]
    for path in sorted((source/'acquisition').glob('*/*/*/*/*/result.json')):
        raw=path.read_bytes();manifest[str(path.relative_to(source))]=hashlib.sha256(raw).hexdigest()
        r=json.loads(raw);scope='deployment_full'
        row={k:r[k] for k in ('config','variant','objective','source','arm','pose_id','detector_key','primary')}
        row.update(response_scope=scope,acquisition_status=r['status'])
        if r['status']=='completed':
            # v1 already performed truth-labelled audit. Do not reconstruct truth
            # or regenerate images; use its saved local diagnostic and admitted set.
            audit=r['audit'];best=max(audit['nearest_lattice_diagnostics'],key=lambda x:x['target_margin'],default=None)
            row.update({k:audit.get(k) for k in ('true_candidate_score','true_candidate_margin','highest_false_location_margin','highest_false_pose_margin')})
            truth=audit['truth_marker'];import math
            false=[x for x in r['scan']['all_candidates'] if math.dist(x['observed_point'],truth)>16]
            row['highest_false_location_raw_score']=max((x['winner_score'] for x in false),default=None)
            row['score_at_highest_false_location_margin']=max(false,key=lambda x:x['marker_margin'])['winner_score'] if false else None
            row['diagnostic_target_score']=best['target_score'] if best else None
            row['diagnostic_target_margin']=best['target_margin'] if best else None
            from response_diagnostics import difference
            row['candidate_margin_gap']=difference(row['true_candidate_margin'],row['highest_false_location_margin'])
            row['diagnostic_margin_gap']=difference(row['diagnostic_target_margin'],row['highest_false_location_margin'])
            row['diagnostic_raw_score_gap']=difference(row['diagnostic_target_score'],row['highest_false_location_raw_score'])
            row['diagnostic_scope']='saved nearest true-position best phase; post-selection only; uncalibrated'
        rows.append(row)
    identity=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()[:20]
    dest=output/identity;dest.mkdir(parents=True,exist_ok=True)
    # Do not include cross-route attribution when old codebooks were unequal.
    pairs=[r for r in build_pairs(rows) if r['pair_kind']!='ABC_minus_matched_upright']
    for name,data in (('response_metrics.csv',rows),('response_pairs.csv',pairs)):
        fields=list(dict.fromkeys(k for r in data for k in r));b.write_csv(dest/name,[{k:r.get(k) for k in fields} for r in data])
    unchanged=all(hashlib.sha256((source/name).read_bytes()).hexdigest()==digest for name,digest in manifest.items())
    a.atomic_json(dest/'summary.json',{'stage':'v1_read_only_response_supplement','source':str(source),
        'source_unchanged':unchanged,'saved_records':len(rows),'planned_records':480,
        'missing_records':480-len(rows),'snapshot_manifest':manifest,'new_images':0,'optimization_updates':0,
        'scope':'partial/full v1 snapshot; no matched-code or equal-search diagnostic; no calibrated FPR'})
    if not unchanged:raise ValueError('Source records changed during snapshot; keep this invalid snapshot separate')
    return dest


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();print(supplement(args.source,args.output))
