"""Read-only reuse of the exact completed D experiment; never silently rerun."""
import json
from pathlib import Path


def prepare(root,args,a,c,r,snapshot):
    origin=a.read(args.baseline/'run.json')
    if not args.synthetic:
        expected=a.read(Path(__file__).with_name('baseline_expected.json'))
        if a.sha(args.baseline/'run.json')!=expected['run_sha256'] or origin!=expected['run']:
            raise ValueError('Baseline identity mismatch; no automatic regeneration')
        for group,path in [('worker_code',args.worker),('frozen_code',args.frozen)]:
            for name,sha in origin[group].items():
                if a.sha(path/name)!=sha:raise ValueError('Baseline runtime drift '+name)
        if a.sha(Path(r.__file__))!=origin['code']['reader21.py']:
            raise ValueError('Reader changed')
        for name in ('channels','points','identities','public_layout','angles','backend_angles','updates',
                     'relative_l2','stronger_total_relative_l2','denominator','allocation','content_threshold','initialization'):
            if json.loads(json.dumps(c.CONFIG[name]))!=origin['config'][name]:
                raise ValueError('Baseline invariant changed '+name)
        if origin['source_sha256']!=a.sha(args.source/'run.json'):
            raise ValueError('Different source cache run')
    snapshot[str(args.baseline/'run.json')]=a.sha(args.baseline/'run.json')
    rows=[]

    def preserve(path):
        sha=a.sha(path)
        if str(path) in snapshot and snapshot[str(path)]!=sha:raise ValueError('Input drift '+str(path))
        snapshot[str(path)]=sha
        return sha

    def write_once(dest,value):
        if dest.exists():
            if a.read(dest)!=value:raise ValueError('Reused artifact changed '+str(dest))
        else:a.atomic_json(dest,value)

    for sid in c.SOURCES:
        for arm in ('D','D_no_content'):
            parent=args.baseline/'images'/sid/arm
            complete=a.read(parent/'complete.json');preserve(parent/'complete.json')
            sha=preserve(parent/'image.png')
            if sha!=complete['image_sha256'] or complete['updates']!=16:
                raise ValueError('Incomplete baseline image '+sid+'/'+arm)
            dest=root/'images'/sid/arm;dest.mkdir(parents=True,exist_ok=True)
            if (dest/'image.png').exists():
                if a.sha(dest/'image.png')!=sha:raise ValueError('Reused image changed')
            else:
                tmp=dest/'image.copy.tmp';tmp.write_bytes((parent/'image.png').read_bytes());tmp.replace(dest/'image.png')
            write_once(dest/'complete.json',{**complete,'reused_from':str(parent),'new_updates':0})
        for arm in ('D','D_no_content','unmarked'):
            for angle in c.ANGLES:
                case_id=f'{sid}/{arm}/{float(angle):g}'
                for stage in ('capture','closure'):
                    if stage=='closure' and angle not in c.BACKEND_ANGLES:continue
                    path=args.baseline/stage/case_id/'result.json'
                    rec=a.read(path);sha=preserve(path)
                    if rec['status']!='completed':raise ValueError('Baseline incomplete '+str(path))
                    if arm=='unmarked':
                        for field in ('audits','scans','detections'):
                            if field in rec:
                                rec[field]={key:rec[field]['large_'+key] for key in ('main','wrong')}
                    rec['reuse']=dict(source_path=str(path),source_sha256=sha,new_model_calls=0,
                        scope='archived exact D/large-template results; not fresh timing or replay')
                    if stage=='capture':
                        rec['archived_candidates_path']=str(path.with_name('candidates.json.gz'))
                    write_once(root/stage/case_id/'result.json',rec)
                    rows.append(dict(stage=stage,case_id=case_id,source_sha256=sha))
    write_once(root/'baseline_reuse.json',dict(source=str(args.baseline),reused_images=4,
        historical_updates=64,new_updates=0,capture_physical=270,capture_key_records=540,
        backend_physical=30,backend_key_records=60,records=rows))
