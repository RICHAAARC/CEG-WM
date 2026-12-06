"""Detection-only recovery. Frozen method files are imported without modification."""
import argparse, hashlib, json, os, platform, shutil, sys, time, uuid
from pathlib import Path

def recover_interrupted(w, root):
    counts={'completed':0,'failed':0,'missing':0,'archived_interrupted':0}
    for c in w.cases():
        path=w.path_for(root,c)
        if not path.exists():counts['missing']+=1;continue
        value=json.loads(path.read_text())
        if any(value.get(k)!=v for k,v in w.meta(c).items()):
            raise ValueError('Case identity mismatch: '+str(path))
        state=value['status']
        if state in ('completed','failed'):
            counts[state]+=1;continue
        if state!='started_unresolved':raise ValueError('Unknown saved status: '+state)
        archive=root/'read_resume_history'/uuid.uuid4().hex
        archive.mkdir(parents=True)
        backup=archive/'result.json'
        shutil.copyfile(path,backup)
        if backup.read_bytes()!=path.read_bytes():raise ValueError('Archive verification failed')
        (archive/'event.json').write_text(json.dumps({'case_id':value['case_id'],
            'time':time.time(),'reason':'runtime disconnected before result commit',
            'lost_attempt_seconds':None,'retry_policy':'same frozen read; no outcome selection'},indent=2))
        path.unlink()  # Only the verified, archived incomplete placeholder.
        counts['archived_interrupted']+=1
    return counts

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['inspect','read','report','gallery'])
    p.add_argument('--worker',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    args=p.parse_args();sys.path.insert(0,str(args.worker))
    import run_resume as r
    w=r.w;root=args.run;identity=r.a.read(root/'run.json')
    if root.name!='11d258d9f4175b307e9f' or identity['mode']!='sd35_real':raise ValueError('Wrong existing run')
    for name,sha in identity['resume_code'].items():
        if r.a.sha(args.worker/name)!=sha:raise ValueError('Frozen worker mismatch: '+name)
    source=Path(identity['source_root']);calibration=Path(identity['calibration_root'])
    if not w.integrity(calibration,identity):raise ValueError('Frozen CAL changed')
    costs=r.a.read(root/'writer_cost.json')
    if len(costs)!=24 or any(c['completed_updates']!=16 for c in costs):raise ValueError('Writing incomplete; this notebook cannot write')
    images={w.prior.image_path(root,c[0]['id'],c[1]['source'],c[2]) for c in w.cases()}
    if len(images)!=120 or any(not x.exists() for x in images):raise ValueError('Missing saved RGB; regeneration prohibited')
    r.torch.set_num_threads(4);r.torch.manual_seed(w.f.configuration()['seed'])
    with (root/'read_resume_runtime.jsonl').open('a') as f:
        f.write(json.dumps({'stage':args.stage,'time':time.time(),'torch':r.torch.__version__,
            'gpu':r.torch.cuda.get_device_name(0) if r.torch.cuda.is_available() else 'none',
            'python':platform.python_version(),'driver_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})+'\n')
    if args.stage=='inspect':
        statuses={}
        for c in w.cases():
            path=w.path_for(root,c);state=r.a.read(path)['status'] if path.exists() else 'missing'
            statuses[state]=statuses.get(state,0)+1
        print('Saved conditions:',json.dumps(statuses),'planned:',len(w.cases()),flush=True)
        return
    if args.stage=='read':
        # Save pre-resume summaries once; no completed result is changed.
        backup=root/'read_resume_history'/'initial_reports';backup.mkdir(parents=True,exist_ok=True)
        for name in ('summary.json','readout.csv','comparison.csv','source_cluster_nulls.csv'):
            if (root/name).exists() and not (backup/name).exists():shutil.copyfile(root/name,backup/name)
        print('Recovery:',json.dumps(recover_interrupted(w,root)),flush=True)
        try:w.read(root,False)
        finally:r.report(root,source,calibration,identity)
    elif args.stage=='report':r.report(root,source,calibration,identity)
    elif args.stage=='gallery':w.gallery(root)

if __name__=='__main__':main()
