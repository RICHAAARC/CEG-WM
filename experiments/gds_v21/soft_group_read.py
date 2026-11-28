"""Bounded stage-1 distance-to-group readout comparison; no model training."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import time
import traceback
import zipfile
import numpy as np
import pandas as pd
import torch
from geometry import groups,IDENTITY,hypothesis_pairs,score
from g2a_reader import load_saved_g1,digest,write_json,write_csv,metrics
from vq_readback import read_rgb,validate_loading


def distance_scale(calibration_distances, floor):
    gaps=[]
    for d in calibration_distances:
        if d.shape!=(1024,4096) or not np.isfinite(d).all() or np.any(d<0):
            raise ValueError('Invalid full native distance matrix')
        nearest=np.partition(d,1,axis=1)[:,:2]
        gaps.append((nearest.max(1)-nearest.min(1)).astype(np.float64))
    values=np.concatenate(gaps)
    s=float(np.median(values))
    if not np.isfinite(s) or s<=floor:
        raise ValueError('Degenerate fixed calibration scale; stop, do not search a replacement')
    return s,dict(median=s,minimum=float(values.min()),maximum=float(values.max()),
                  zero_gap_positions=int((values==0).sum()),positions=len(values))


def group_weights(distances, scale, temperature):
    """Full-candidate log-sum-exp with native Euclidean distances. No labels."""
    d=np.asarray(distances,dtype=np.float64)
    if d.ndim!=2 or d.shape[1]!=4096 or not np.isfinite(d).all() or np.any(d<0):
        raise ValueError('Expected full finite nonnegative native distances')
    if not np.isfinite(scale*temperature) or min(scale,temperature)<=0:
        raise ValueError('Invalid global scale/temperature')
    group=groups()
    if not np.array_equal(np.bincount(group,minlength=16),np.full(16,256)):
        raise ValueError('Frozen balanced group mapping changed')
    order=np.argsort(group,kind='stable')
    logits=-(d-d.min(1,keepdims=True))/(scale*temperature)
    packed=logits[:,order].reshape(len(d),16,256)
    maxima=packed.max(2)
    grouped=maxima+np.log(np.exp(packed-maxima[:,:,None]).sum(2))
    maximum=grouped.max(1,keepdims=True)
    logz=maximum+np.log(np.exp(grouped-maximum).sum(1,keepdims=True))
    log_weights=grouped-logz
    weights=np.exp(log_weights)
    if not np.isfinite(log_weights).all() or not np.allclose(weights.sum(1),1,atol=1e-12):
        raise FloatingPointError('Invalid normalized group weights')
    return weights,log_weights


def select_temperature(records, config):
    """Only predeclared dev N/B0 distances and actual-group labels enter."""
    expected={(s,a) for s in config['calibration_sources'] for a in config['calibration_arms']}
    if len(records)!=4 or {(r['source_id'],r['arm']) for r in records}!=expected:
        raise ValueError('Calibration must use exactly the four predeclared dev N/B0 images')
    scale,description=distance_scale([r['distances'] for r in records],config['scale_floor'])
    rows=[]
    for temp in config['temperatures']:
        for r in records:
            _,logp=group_weights(r['distances'],scale,temp)
            y=np.asarray(r['target']).reshape(-1)
            loss=float(-logp[np.arange(1024),y].mean())
            rows.append(dict(temperature=temp,unit=r['unit'],source_id=r['source_id'],arm=r['arm'],group_log_loss=loss))
    frame=pd.DataFrame(rows)
    # Source, not position or arm, is the independent aggregation unit.
    means=frame.groupby(['temperature','source_id']).group_log_loss.mean().groupby('temperature').mean()
    best=float(means.min())
    chosen=min(float(t) for t,v in means.items() if v<=best+config['selection_tie_tolerance'])
    return dict(scale=scale,temperature=chosen,scale_details=description,
                candidate_losses=[dict(temperature=float(t),source_mean_group_log_loss=float(v)) for t,v in means.items()],
                selection_uses_geometry=False),rows


def fields_from_distances(distances,native_indices,scale,temperature):
    if not np.array_equal(distances.argmin(1),native_indices):
        raise ValueError('Official native argmin does not match current distance table')
    p,logp=group_weights(distances,scale,temperature)
    a=groups()[native_indices]
    b=p.argmax(1)
    return dict(A=np.eye(16)[a],B=np.eye(16)[b],C=p),logp


def geometry_rows(data, fields):
    wrong=[h for r,h in hypothesis_pairs()[0] if r==IDENTITY]
    if len(wrong)!=8:raise ValueError('Original eight clean competitors changed')
    rows=[]
    for d in data:
        unit=d['unit']
        candidates=dict(ideal=np.eye(16)[d['target'].reshape(-1)],**fields[unit])
        for name,field in candidates.items():
            obs=field.reshape(32,32,16).repeat(2,0).repeat(2,1).reshape(4096,16)
            sid=score(obs,IDENTITY)
            for pair_id,h in enumerate(wrong):
                sh=score(obs,h)
                rows.append({k:d[k] for k in ('unit','source_id','arm','split')}|dict(
                    method=name,pair_id=pair_id,wrong_h=json.dumps(h),identity_score=sid,wrong_score=sh,margin=sid-sh))
    return rows


def progression(geometry,config):
    """Frozen finite development rule; no absolute-margin gain comparison."""
    g=pd.DataFrame(geometry)
    wide=g.pivot(index=['unit','source_id','arm','pair_id'],columns='method',values='margin').reset_index()
    tol=config['comparison_sign_tolerance']
    p=wide[(wide.arm=='P') & ~wide.source_id.isin(config['calibration_sources'])]
    if p.source_id.nunique()!=6 or len(p)!=48:raise ValueError('Noncalibration P roster incomplete')
    a_reversal=int(((p.ideal>tol)&(p.A<=tol)).sum())
    c_reversal=int(((p.ideal>tol)&(p.C<=tol)).sum())
    by_image=wide.groupby(['unit','source_id','arm'])[['ideal','A','B','C']].min().reset_index()
    by_image['A_pass']=by_image.A>tol;by_image['C_pass']=by_image.C>tol
    p6=by_image[(by_image.arm=='P') & ~by_image.source_id.isin(config['calibration_sources'])]
    p_all=by_image[by_image.arm=='P']
    p_lost=p_all[p_all.A_pass & ~p_all.C_pass].unit.tolist()
    other=by_image[by_image.arm.isin(['B0','B1','B2','P-E'])]
    other_lost=other[other.A_pass & ~other.C_pass].unit.tolist()
    conditions=dict(fewer_reader_induced_reversals=c_reversal<a_reversal,
                    more_noncalibration_P_sources_all_positive=int(p6.C_pass.sum())>int(p6.A_pass.sum()),
                    no_lost_P_sources=not p_lost,no_lost_other_synchronized_sources=not other_lost)
    return dict(conditions=conditions,noncalibration_P_reversals_A=a_reversal,
        noncalibration_P_reversals_C=c_reversal,noncalibration_P_sources_pass_A=int(p6.A_pass.sum()),
        noncalibration_P_sources_pass_C=int(p6.C_pass.sum()),lost_P_units=p_lost,lost_other_units=other_lost,
        decision='eligible_for_stage2_review_only' if all(conditions.values()) else 'stop_soft_read_revision_and_review',
        automatic_stage2=False,automatic_stage3=False),wide,by_image


def make_plots(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cal=pd.read_csv(out/'calibration.csv').groupby(['temperature','source_id']).group_log_loss.mean().groupby('temperature').mean()
    fig,ax=plt.subplots(figsize=(7,4));ax.plot(cal.index,cal.values,'o-')
    ax.set_xscale('log',base=2);ax.set_xticks(cal.index,[str(x) for x in cal.index])
    ax.set(xlabel='Global temperature multiplier',ylabel='Actual-group log loss',
           title='Calibration only: two dev sources, N/B0 (no geometry selection)')
    fig.tight_layout();fig.savefig(out/'calibration.png',dpi=140);plt.close(fig)
    t=pd.read_csv(out/'classification.csv');t=t[(t.arm=='P') & (t.method.isin(['A','B','C']))]
    table=t.pivot(index='source_id',columns='method',values='balanced_accuracy')
    fig,ax=plt.subplots(figsize=(10,4));x=np.arange(len(table))
    for j,name in enumerate(['A','B','C']):ax.bar(x+(j-1)*.25,table[name],.25,label=name)
    ax.set_xticks(x,table.index,rotation=25);ax.set_ylim(0,1);ax.set_ylabel('Group balanced accuracy')
    ax.set_title('All P images are development diagnostics; B and C share argmax')
    ax.legend();fig.tight_layout();fig.savefig(out/'P_classification.png',dpi=140);plt.close(fig)


def run(source,reference,output):
    root=Path(__file__).resolve().parent
    config=json.loads((root/'soft_read_config.json').read_text())
    base_config=json.loads((root/'g2a_config.json').read_text())
    source,reference,out=map(lambda x:Path(x).resolve(),(source,reference,output))
    for original in (source,reference):
        if out==original or original in out.parents or out in original.parents:raise ValueError('Separate output required')
    out.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report=dict(stage=config['stage'],status='running',phase='input_checks',config=config,
        encoder_forwards=0,decoder_forwards=0,training_steps=0,new_generations=0,attacks=0,
        full_search_executed=False,automatic_stage2=False,automatic_stage3=False,
        units=[dict(unit=f'g1-{i:03}_{a}',status='not_run') for i in range(8) for a in ('N','B0','B1','B2','P','P-E')],
        scope='All existing sources are development diagnostics, not independent confirmation')
    write_json(out/'report.json',report)
    input_hashes={};ref_hashes={};hooks=[];old_handler=None
    try:
        def timeout(signum,frame):raise TimeoutError('Stage-1 wall-time budget exhausted')
        old_handler=signal.signal(signal.SIGALRM,timeout);signal.alarm(config['max_run_seconds'])
        if not torch.cuda.is_available():raise RuntimeError('GPU runtime required')
        if importlib.metadata.version('diffusers')!='0.39.0':raise RuntimeError('Run the pinned package setup')
        def refpath(name):
            path=(reference/name).resolve()
            if reference not in path.parents or not path.is_file():raise ValueError('Missing native result: '+name)
            ref_hashes[name]=digest(path);return path
        ref=json.loads(refpath('report.json').read_text())
        if ref.get('status')!='complete' or ref.get('completed_units')!=48 or ref.get('encoder_forwards')!=48:
            raise ValueError('Completed 48-image native readback required')
        for name in ('geometry.py','g2a_reader.py','g2a_config.json','vq_readback.py'):
            if digest(root/name)!=ref['code_hashes'][name]:raise ValueError('Changed reused helper: '+name)
        data,input_hashes,split=load_saved_g1(source,base_config)
        if input_hashes!=json.loads(refpath('input_hashes.json').read_text())['G1']:
            raise ValueError('Original G1 inputs have changed')
        old_geometry=pd.read_csv(refpath('clean_geometry.csv'))
        previous={};inventory=[]
        expected_keys={'predicted_token','predicted_group','true_token_rank','true_minus_nearest_distance'}
        for d in data:
            with np.load(refpath(d['unit']+'/readback.npz'),allow_pickle=False) as z:
                keys=set(z.files)
                if keys!=expected_keys:raise ValueError('Unexpected old cache schema; review before any reencoding')
                previous[d['unit']]=z['predicted_token'].copy()
            inventory.append(dict(unit=d['unit'],keys=sorted(keys),has_full_features_or_distances=False))
        write_json(out/'prior_cache_inventory.json',inventory)
        write_json(out/'input_hashes.json',dict(G1=input_hashes,native=ref_hashes))
        (out/'protocol.txt').write_text((root/'SOFT_READ_STAGE1.txt').read_text())
        report.update(source=str(source),reference=str(reference),source_split=split,
            versions={p:importlib.metadata.version(p) for p in ('torch','diffusers','transformers','numpy','Pillow','pandas')},
            gpu=torch.cuda.get_device_name(0),code_hashes={p.name:digest(p) for p in root.iterdir() if p.suffix in ('.py','.json','.txt')})
        report['phase']='model_loading';write_json(out/'report.json',report)
        from huggingface_hub import snapshot_download
        from diffusers import VQModel
        snapshot=Path(snapshot_download(config['model_id'],revision=config['revision'],
                      allow_patterns=['vqvae/config.json','vqvae/diffusion_pytorch_model.bin']))/'vqvae'
        ck={n:digest(snapshot/n) for n in ('config.json','diffusion_pytorch_model.bin')}
        if ck!=ref['checkpoint_hashes']:raise ValueError('Original VQ checkpoint hash mismatch')
        native,info=VQModel.from_pretrained(snapshot,local_files_only=True,use_safetensors=False,
            torch_dtype=torch.float32,low_cpu_mem_usage=False,output_loading_info=True)
        write_json(out/'loading_info.json',info);validate_loading(info)
        if native.config.num_vq_embeddings!=4096 or native.config.vq_embed_dim!=128 or native.quantize.remap is not None:
            raise ValueError('Unexpected VQ interface')
        native.eval().requires_grad_(False).to('cuda')
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        captured={}
        def count_encoder(module,args):
            if report['encoder_forwards']>=48:raise RuntimeError('Encoder cap exceeded')
            report['encoder_forwards']+=1
        def prohibit_decoder(module,args):
            report['decoder_forwards']+=1;raise RuntimeError('Decoder call prohibited')
        def capture_quant_input(module,args):captured['h']=args[0].detach().cpu().numpy().copy()
        hooks=[native.encoder.register_forward_pre_hook(count_encoder),native.decoder.register_forward_pre_hook(prohibit_decoder),
               native.quantize.register_forward_pre_hook(capture_quant_input)]
        np.savez_compressed(out/'public_codebook.npz',embeddings=native.quantize.embedding.weight.detach().cpu().numpy())
        report['checkpoint_hashes']=ck
        ledger={r['unit']:r for r in report['units']};features={};classification=[];confusions={};fields={}
        torch.cuda.reset_peak_memory_stats()
        def encode(d):
            unit=d['unit'];entry=ledger[unit];entry['status']='encoding'
            write_json(out/'report.json',report);start=time.monotonic()
            try:
                captured.clear();pred,distances=read_rgb(native,d['rgb'],'cuda')
                h=captured.pop('h')
                if h.shape!=(1,128,32,32):raise ValueError('Invalid captured feature')
                folder=out/unit;folder.mkdir(exist_ok=False)
                np.savez_compressed(folder/'features.npz',encoded_latents=h)
                mismatch=int((pred!=previous[unit]).sum())
                entry.update(native_index_mismatches=mismatch,feature_sha256=digest(folder/'features.npz'))
                if mismatch:raise ValueError('New A differs from saved native A; stop before attributing soft-read effects')
                entry.update(status='encoded',encoding_seconds=time.monotonic()-start)
                return dict(**{k:d[k] for k in ('unit','source_id','arm','target')},pred=pred,distances=distances)
            except BaseException as error:
                entry.update(status='failed',error=f'{type(error).__name__}: {error}');raise
            finally:
                report.update(wall_seconds=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated())
                write_json(out/'report.json',report)
        cal=[d for d in data if d['source_id'] in config['calibration_sources'] and d['arm'] in config['calibration_arms']]
        if len(cal)!=4 or any(d['split']!='dev' for d in cal):raise ValueError('Frozen calibration split mismatch')
        report['phase']='calibration_encoding'
        records=[encode(d) for d in cal]
        selected,cal_rows=select_temperature(records,config)
        write_csv(out/'calibration.csv',cal_rows);write_json(out/'frozen_readout.json',selected)
        report.update(phase='selected_readout',selected_readout=selected)
        write_json(out/'report.json',report)  # selection is persisted BEFORE all geometry
        print('Frozen global readout:',json.dumps(selected),flush=True)
        lookup={d['unit']:d for d in data}
        def consume(rec):
            d=lookup[rec['unit']];unit=d['unit']
            abc,logp=fields_from_distances(rec['distances'],rec['pred'],selected['scale'],selected['temperature'])
            fields[unit]=abc
            np.savez_compressed(out/unit/'reading.npz',A_group=abc['A'].argmax(1).reshape(32,32),
                B_group=abc['B'].argmax(1).reshape(32,32),C_weights=abc['C'].reshape(32,32,16))
            for name,p in abc.items():
                m,cm=metrics(p,d['target']);m.pop('ce')
                m['group_log_loss']=float(-logp[np.arange(1024),d['target'].reshape(-1)].mean()) if name=='C' else None
                classification.append({k:d[k] for k in ('unit','source_id','arm','split')}|dict(method=name,**m))
                confusions[unit+'__'+name]=cm
            ledger[unit]['status']='complete'
            write_csv(out/'classification.csv',classification);write_json(out/'report.json',report)
            print(unit,'complete | encoder forwards:',report['encoder_forwards'],flush=True)
        for rec in records:consume(rec)
        records.clear()
        cal_units={d['unit'] for d in cal}
        for d in data:
            if d['unit'] not in cal_units:consume(encode(d))
        if report['encoder_forwards']!=48 or report['decoder_forwards']!=0:raise RuntimeError('Forward-count invariant failed')
        np.savez_compressed(out/'group_confusions.npz',**confusions)
        geo=geometry_rows(data,fields);write_csv(out/'clean_geometry.csv',geo)
        g=pd.DataFrame(geo)
        old=old_geometry[old_geometry.method=='native_vq'][['unit','pair_id','margin']]
        compared=g[g.method=='A'].merge(old,on=['unit','pair_id'],suffixes=('','_old'),validate='one_to_one')
        error=float(abs(compared.margin-compared.margin_old).max())
        if len(compared)!=384 or error>1e-12:raise ValueError('A geometry no longer matches frozen baseline')
        review,transitions,images=progression(geo,config)
        transitions.to_csv(out/'pair_transitions.csv',index=False);images.to_csv(out/'image_outcomes.csv',index=False)
        write_json(out/'stage2_review_rule.json',review)
        make_plots(out)
        report.update(status='complete',phase='await_review',decision=review['decision'],stage2_review=review,
                      A_geometry_max_difference=error)
    except BaseException as error:
        report.update(status='stopped',error=f'{type(error).__name__}: {error}',decision='incomplete_stop_no_retry')
        (out/'failure.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
    finally:
        signal.alarm(0)
        if old_handler is not None:signal.signal(signal.SIGALRM,old_handler)
        for h in hooks:h.remove()
        changed=[]
        for parent,records in ((source,input_hashes),(reference,ref_hashes)):
            for name,value in records.items():
                if not (parent/name).is_file() or digest(parent/name)!=value:changed.append(str(parent/name))
        report.update(original_files_unchanged=not changed,changed_inputs=changed,
                      completed_units=sum(x['status']=='complete' for x in report['units']),wall_seconds=time.monotonic()-started)
        if changed:report.update(status='stopped',decision='input_integrity_failure')
        write_json(out/'report.json',report)
        with zipfile.ZipFile(str(out)+'_review.zip','w',zipfile.ZIP_DEFLATED) as z:
            for file in sorted(out.rglob('*')):
                if file.is_file() and file.name not in ('features.npz','public_codebook.npz') and not file.name.endswith('.tmp'):
                    z.write(file,str(file.relative_to(out)))
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',required=True)
    parser.add_argument('--reference',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();r=run(args.source,args.reference,args.output)
    if r['status']!='complete':raise SystemExit(2)
