import json,html,secrets,zipfile,os,torch
from PIL import Image,ImageDraw

def precheck_summary(root,cfg):
    records={};missing=[];failures=[];quality=[];source_checks=[]
    for sid in cfg['loop']['source_ids']:
        local={}
        for arm in ARMS:
            emb=image_path(root,sid,arm).parent/'embedding.json'
            if emb.exists() and arm!='unmarked':quality.append(a.read(emb)['quality'])
            for angle in cfg['loop']['attack_angles']:
                p=case_path(root,sid,arm,angle)/'readout.json'
                if not p.exists():missing.append({'source':sid,'arm':arm,'angle':angle});continue
                r=a.read(p);local[(arm,angle)]=r;records[(sid,arm,angle)]=r
                if r['status']!='completed':failures.append({'source':sid,'arm':arm,'angle':angle,'error':r.get('message')})
        source_checks.append({'source':sid,**source_gate(local)})
    complete=sum(r['status']=='completed' for r in records.values())
    return {'planned_cases':(len(cfg['loop']['source_ids'])*len(ARMS)*len(cfg['loop']['attack_angles'])),'completed_cases':complete,'missing':missing,'failures':failures,'source_checks':source_checks,
        'passed_sources':sum(r['pass'] for r in source_checks),'required_sources':len(cfg['loop']['source_ids']),'quality_pairs':len(quality),
        'gate_pass':complete==(len(cfg['loop']['source_ids'])*len(ARMS)*len(cfg['loop']['attack_angles'])) and all(r['pass'] for r in source_checks),
        'gate_scope':'same clean/oracle readability checks on all twelve sources; no numeric quality gate'}

def run_blind(root,cfg,synthetic=False):
    pre=a.read(root/'precheck.json') if (root/'precheck.json').exists() else None
    if not pre or not pre['gate_pass']:
        a.atomic_json(root/'blind_status.json',{'status':'skipped_by_precheck','reason':'C0 must pass on all twelve sources; no model loaded','planned_cases':(len(cfg['loop']['source_ids'])*len(ARMS)*len(cfg['loop']['attack_angles'])),'completed_cases':0});return
    cases=[(sid,arm,x) for sid in cfg['loop']['source_ids'] for arm in ARMS for x in cfg['loop']['attack_angles']]
    def path(sid,arm,x):return root/'blind'/sid/arm/f'angle_{x:+03d}'/'result.json'
    if all(path(*case).exists() for case in cases):return
    rt=(m.ToyRuntime if synthetic else m.Runtime)(cfg);reader=Readers(rt,cfg)
    try:
        for sid,arm,angle in cases:
            out=path(sid,arm,angle)
            if out.exists():continue
            try:
                input_path=case_path(root,sid,arm,angle)/'attacked.png'
                with Image.open(input_path) as im:observed=im.convert('RGB')
                result,corrected=blind_read(observed,reader.geometry,reader.content)
                if corrected is not None:m.write_image(out.parent/'selected.png',corrected)
                # Ground-truth error is appended AFTER blind selection and content reading.
                result.update(status='completed',source=sid,arm=arm,attack_angle=angle,
                    selected_angle_error=None if result['selected_angle'] is None else result['selected_angle']-angle,
                    minimum_candidate_angle_error=min(abs(x-angle) for x in result['initial']['candidate_angles']),input_sha=a.sha(input_path))
            except Exception as error:result={'status':'failed','type':type(error).__name__,'message':str(error)[:700]};m.clear()
            a.atomic_json(out,result)
            print('C1 read',sid,arm,angle,result['status'],flush=True)
    finally:rt.close()

def report(root,cfg,identity):
    pre=a.read(root/'precheck.json') if (root/'precheck.json').exists() else precheck_summary(root,cfg)
    rows=[];miss=[];blind_errors=[]
    for sid in cfg['loop']['source_ids']:
        for arm in ARMS:
            for angle in cfg['loop']['attack_angles']:
                pp=case_path(root,sid,arm,angle)/'readout.json';bp=root/'blind'/sid/arm/f'angle_{angle:+03d}'/'result.json'
                p=a.read(pp) if pp.exists() else {};br=a.read(bp) if bp.exists() else {}
                if br.get('status')=='failed':blind_errors.append({'source':sid,'arm':arm,'angle':angle,'error':br.get('message')})
                if br.get('status')!='completed':miss.append({'source':sid,'arm':arm,'angle':angle})
                rows.append({'source':sid,'arm':arm,'angle':angle,'direct_content_pass':p.get('direct',{}).get('content',{}).get('rank_pass'),
                    'oracle_content_pass':p.get('oracle',{}).get('content',{}).get('rank_pass'),
                    'direct_content_margin':p.get('direct',{}).get('content',{}).get('margin'),
                    'oracle_content_margin':p.get('oracle',{}).get('content',{}).get('margin'),
                    'blind_completed':br.get('status')=='completed','blind_content_pass':br.get('content_rank_accept') if br.get('status')=='completed' else None,
                    'selection_status':br.get('selection_status'),'selected_angle':br.get('selected_angle'),'selected_angle_error':br.get('selected_angle_error'),
                    'candidate_min_error':br.get('minimum_candidate_angle_error'),
                    'blind_content_margin':(br.get('content') or {}).get('margin'),
                    'direct_wrong_key_top1':p.get('direct',{}).get('content',{}).get('wrong_key_top1_count'),
                    'blind_wrong_key_top1':(br.get('content') or {}).get('wrong_key_top1_count',0) if br.get('status')=='completed' else None})
    comparison=[]
    for arm in ARMS:
        for angle in cfg['loop']['attack_angles']:
            rr=[r for r in rows if r['arm']==arm and r['angle']==angle];complete=sum(r['blind_completed'] for r in rr)
            comparison.append({'arm':arm,'angle':angle,'planned_sources':len(cfg['loop']['source_ids']),'direct_available':sum(r['direct_content_pass'] is not None for r in rr),
                'direct_content_pass':sum(r['direct_content_pass'] is True for r in rr) if any(r['direct_content_pass'] is not None for r in rr) else None,
                'oracle_content_pass':sum(r['oracle_content_pass'] is True for r in rr) if any(r['oracle_content_pass'] is not None for r in rr) else None,
                'blind_completed':complete,'blind_content_pass':sum(r['blind_content_pass'] is True for r in rr) if complete else None,
                'gained_content_cases':sum(r['blind_content_pass'] is True and r['direct_content_pass'] is False for r in rr) if complete else None,
                'lost_content_cases':sum(r['blind_completed'] and r['direct_content_pass'] is True and not r['blind_content_pass'] for r in rr) if complete else None,
                'unique_candidates':sum(r['selection_status']=='unique' for r in rr) if complete else None,
                'ambiguous':sum(r['selection_status']=='ambiguous' for r in rr) if complete else None,
                'rejected':sum(r['selection_status']=='rejected' for r in rr) if complete else None})
    completed=(len(cfg['loop']['source_ids'])*len(ARMS)*len(cfg['loop']['attack_angles']))-len(miss);negative=[r for r in rows if r['arm'] in ('unmarked','sync_only','reference_only')]
    gains=sum(r['arm']=='combined' and r['angle']==10 and r['blind_content_pass'] is True and r['direct_content_pass'] is False for r in rows)
    nominal_ok=all(r['blind_content_pass'] is True and r['selected_angle']==r['angle'] for r in rows if r['arm']=='combined' and r['angle'] in (0,10))
    new_negative=sum(r['blind_content_pass'] is True and r['direct_content_pass'] is False for r in negative)
    direct_wrong=sum(r['direct_wrong_key_top1'] or 0 for r in rows);blind_wrong=sum(r['blind_wrong_key_top1'] or 0 for r in rows)
    checks={'nominal_and_zero_all_sources_content_and_angle_correct':nominal_ok,'at_least_one_nominal_content_gain':gains>0,
        'no_new_negative_content_rank_pass':new_negative==0,'wrong_key_top1_count_not_increased':blind_wrong<=direct_wrong}
    blind_status='completed' if completed==(len(cfg['loop']['source_ids'])*len(ARMS)*len(cfg['loop']['attack_angles'])) else ('skipped_by_precheck' if not pre['gate_pass'] else 'incomplete')
    if blind_status!='completed':checks={k:None for k in checks}
    quality=[]
    for sid in cfg['loop']['source_ids']:
        for arm in ARMS:
            p=image_path(root,sid,arm).parent/'embedding.json'
            if p.exists() and arm!='unmarked':
                rec=a.read(p);quality.append({'source':sid,'arm':arm,'relative_l2_actual':rec['relative_l2_actual'],**rec['quality']})
    output={'mode':identity['mode'],'stage':identity['stage'],'planned_sources':len(cfg['loop']['source_ids']),'new_generation_trajectories':0,'new_optimization_updates':0,
        'planned_output_images':len(cfg['loop']['source_ids'])*len(ARMS),'completed_output_images':sum(written(root,sid,arm) for sid in cfg['loop']['source_ids'] for arm in ARMS),
        'precheck':pre,'blind':{'status':blind_status,'planned_cases':(len(cfg['loop']['source_ids'])*len(ARMS)*len(cfg['loop']['attack_angles'])),'completed_cases':completed,'missing_or_skipped_cases':miss,'failures':blind_errors,
            'decision_checks':checks,'limited_loop_supported':completed==(len(cfg['loop']['source_ids'])*len(ARMS)*len(cfg['loop']['attack_angles'])) and all(checks.values()),'nominal_content_gains':gains if completed else None,
            'new_negative_content_rank_pass':new_negative if completed else None,'direct_wrong_key_top1_count':direct_wrong if pre['completed_cases'] else None,
            'blind_wrong_key_top1_count':blind_wrong if completed else None},
        'comparison':comparison,'quality_pairs':len(quality),
        'source_integrity':a.read(root/'source_integrity.json') if (root/'source_integrity.json').exists() else {'status':'pending_final_report'},
        'threshold_status':'rank-only development proxies, no calibrated detection or FPR',
        'visual_quality_review':'pending_user_review',
        'wrong_key_proxy_scope':'top1 among 33 scores; not calibrated false attribution; rejected candidates produce no content decision',
        'scientific_status':'diagnostic_only_not_established','automatic_expansion':False}
    a.atomic_json(root/'summary.json',output);b.write_csv(root/'comparison.csv',comparison);b.write_csv(root/'paired_readout.csv',rows);b.write_csv(root/'quality.csv',quality)
    print(json.dumps({'root':str(root),'completed_output_images':output['completed_output_images'],
        'C0_completed_cases':pre['completed_cases'],'C0_passed_sources':pre['passed_sources'],'C0_gate_pass':pre['gate_pass'],
        'C1_status':blind_status,'C1_completed_cases':completed,'C1_decision_checks':checks},indent=2),flush=True)
    return output

def review_gallery(root,source):
    """All 60 planned outputs, opaque randomized IDs; mapping kept outside reviewer ZIP."""
    review=root/'blinded_review';review.mkdir(parents=True,exist_ok=True)
    mapping_path=root/'private_review_mapping.json'
    if mapping_path.exists():mapping=a.read(mapping_path)
    else:
        mapping=[{'route':r['id'],'source':sid,'arm':arm} for r in design()['routes'] for sid in design()['source_ids'] for arm in loop.ARMS]
        secrets.SystemRandom().shuffle(mapping)
        mapping=[{'review_id':f'Image_{i+1:03d}',**row} for i,row in enumerate(mapping)]
        a.atomic_json(mapping_path,mapping)
    prompts={s['id']:s.get('prompt','Prompt unavailable in source record') for s in a.read(source/'run.json').get('sources',[])}
    cards=[];items=[];ratings=[]
    for row in mapping:
        rid=row['review_id'];p=loop.image_path(root,row['source'],row['arm']);exists=p.exists()
        prompt=prompts.get(row['source'],'Prompt unavailable in source record')
        if exists:
            with Image.open(p) as im:
                rgb=im.convert('RGB');patch=rgb.crop((160,160,352,352))
                rgb.save(review/(rid+'_full.png'));patch.save(review/(rid+'_local.png'))
                panel=Image.new('RGB',(916,552),'white');panel.paste(rgb,(0,40));panel.paste(patch.resize((384,384),Image.Resampling.NEAREST),(532,40))
                draw=ImageDraw.Draw(panel);draw.text((8,10),rid+'   Full image | center crop (2x nearest)',fill='black');panel.save(review/(rid+'_panel.png'))
            cards.append(f'<article><h2>{rid}</h2><p>{html.escape(prompt)}</p><a href="{rid}_full.png"><img src="{rid}_full.png" width="512" loading="lazy"></a> <a href="{rid}_local.png"><img src="{rid}_local.png" width="384" style="image-rendering:pixelated" loading="lazy"></a></article>')
        else:cards.append(f'<article><h2>{rid}</h2><p>Missing output; retain this item.</p></article>')
        items.append({'review_id':rid,'prompt':prompt,'available':exists})
        ratings.append({'review_id':rid,'natural':'','prompt_match':'','ghosting':'','grid_or_fixed_texture':'','color_blocks':'','seams':'','subject_damage':'','notes':''})
    a.atomic_json(review/'items.json',items)
    if not (review/'ratings.csv').exists():b.write_csv(review/'ratings.csv',ratings)
    intro='<h1>Image quality review</h1><p>Judge naturalness and prompt fidelity. Detail changes are allowed. Inspect every full image and center crop. Record natural/prompt_match as yes/no/uncertain; artifacts as none/minor/major/uncertain. Do not inspect the configuration mapping before rating. Missing outputs remain missing.</p>'
    (review/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Blinded image review</title><style>body{font-family:sans-serif;max-width:1050px;margin:auto}article{border-top:1px solid #999;padding:16px 0}img{max-width:100%;vertical-align:top}</style>'+intro+''.join(cards),encoding='utf-8')
    with zipfile.ZipFile(root/'blinded_review.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for p in review.iterdir():archive.write(p,p.name)
    a.atomic_json(root/'review_status.json',{'planned':60,'available':sum(r['available'] for r in items),
        'quality_review':'pending_human_review','configuration_mapping_excluded_from_zip':True,'automatic_configuration_selection':False})

def prepare_sources(cfg,rows,root,atomic_json,synthetic=False):
    """Caches generated final latents for L and injection-point states for W/C. Private writer cache only."""
    from PIL import Image
    if synthetic:
        for row in rows:
            dest=root/'sources'/row['id'];dest.mkdir(parents=True,exist_ok=True)
            if (dest/'cache.pt').exists():continue
            gen=torch.Generator().manual_seed(row['seed'])
            z=torch.randn((1,16,64,64),generator=gen)*.15
            save_tensor(dest/'cache.pt',{'z18':z,'z0':z+.003*torch.tanh(z),'sigma':.003,'sigma_next':0.,'condition':{'embeds':torch.zeros(1),'pooled':torch.zeros(1)}})
        save_tensor(root/'public'/'empty.pt',{'embeds':torch.zeros(1),'pooled':torch.zeros(1)})
        atomic_json(root/'public'/'schedule.json',{'sigma':.003,'sigma_next':0.,'engineering_only':True})
        return
    from diffusers import StableDiffusion3Pipeline
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    pending=[r for r in rows if not (root/'sources'/r['id']/'complete.json').exists()]
    if not pending and (root/'public'/'empty.pt').exists():return
    prepare_conditions(cfg,pending,root,atomic_json)
    if not pending:return
    # All three encoders have been released. Only the generation transformer/scheduler load here.
    atomic_json(root/'preparation_progress.json',{'status':'loading_generator_without_text_encoders','pending_sources':len(pending)})
    pipe=StableDiffusion3Pipeline.from_pretrained(cfg['model_id'],revision=cfg['model_revision'],torch_dtype=dtype,
        token=os.environ.get('HF_TOKEN'),text_encoder=None,text_encoder_2=None,text_encoder_3=None,
        tokenizer=None,tokenizer_2=None,tokenizer_3=None,vae=None)
    pipe.enable_model_cpu_offload()
    empty=load_tensor(root/'public'/'empty.pt')
    sch=schedule(dict(pipe.scheduler.config));sigma=float(sch.sigmas[19]);sigma_next=float(sch.sigmas[20])
    atomic_json(root/'public'/'schedule.json',{'scheduler':dict(pipe.scheduler.config),'sigma':sigma,'sigma_next':sigma_next,
        'write_boundary':'after scheduler.step index18, before step index19','sigmas':sch.sigmas.tolist(),'timesteps':sch.timesteps.tolist()})
    for index,row in enumerate(pending):
        dest=root/'sources'/row['id'];dest.mkdir(parents=True,exist_ok=True)
        atomic_json(dest/'generation_attempt.json',{'source':row,'reserved':1})
        try:
            with torch.no_grad():
                encoded=load_tensor(root/'conditions'/row['id']/'combined.pt')
                pe=encoded['embeds'].to(pipe._execution_device);pp=encoded['pooled'].to(pipe._execution_device)
                ne=empty['embeds'].to(pipe._execution_device);np=empty['pooled'].to(pipe._execution_device)
                condition={'embeds':torch.cat([ne,pe]).detach().cpu(),'pooled':torch.cat([np,pp]).detach().cpu()}
                captured={}
                def callback(p,i,t,kw):
                    if i==18:captured['z18']=kw['latents'].detach().cpu().clone()
                    return kw
                result=pipe(prompt_embeds=pe,negative_prompt_embeds=ne,pooled_prompt_embeds=pp,negative_pooled_prompt_embeds=np,
                    height=512,width=512,num_inference_steps=20,guidance_scale=4.5,output_type='latent',
                    generator=torch.Generator('cpu').manual_seed(row['seed']),callback_on_step_end=callback,callback_on_step_end_tensor_inputs=['latents'])
                save_tensor(dest/'cache.pt',{'z18':captured['z18'],'z0':result.images.detach().cpu(),'condition':condition,'sigma':sigma,'sigma_next':sigma_next,'scheduler_config':dict(pipe.scheduler.config)})
            atomic_json(dest/'complete.json',{'source':row,'cache_scope':'PRIVATE WRITER STATE; never passed to a reader','generation_dtype':str(dtype)})
            print('Cached source',index+1,'/',len(pending),row['id'],flush=True)
        except Exception as error:
            atomic_json(dest/'failure.json',{'type':type(error).__name__,'message':str(error)[:700]})
            if isinstance(error,torch.cuda.OutOfMemoryError):torch.cuda.empty_cache()
    del pipe;clear()
