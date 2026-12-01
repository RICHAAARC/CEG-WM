"""Derive independent orchestration; retain the previous blind selector byte-for-byte."""
import ast, json
from pathlib import Path
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'angle_sync_ref_fine_v1'

def replace_function(source,name,new):
    node=next(x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef) and x.name==name)
    old=ast.get_source_segment(source,node)
    return source.replace(old,new.strip(),1)

def build():
    text=(OLD/'run_fine.py').read_text(encoding='utf-8')
    text=replace_function(text,'configuration',"""
def configuration():
    return a.read(HERE/'source_method.json')['config']
""")
    text=replace_function(text,'source_paths',"""
def source_paths(source):
    paths=[source/'run.json',source/'summary.json']
    for sid in design()['source_ids']:
        for arm in loop.ARMS:
            p=loop.image_path(source,sid,arm)
            paths.extend([p,p.parent/'embedding.json'])
            for angle in design()['legacy_angles']:
                pp=loop.case_path(source,sid,arm,angle)
                paths.extend([pp/'attacked.png',pp/'readout.json',source/'blind'/sid/arm/f'angle_{angle:+03d}'/'result.json'])
    return paths
""")
    text=replace_function(text,'inspect_inputs',"""
def inspect_inputs(root,source,identity,synthetic):
    old=a.read(source/'run.json');expected=a.read(HERE/'source_method.json')
    if old['mode']!=('synthetic_engineering_only' if synthetic else 'sd35_real'):
        raise ValueError('Source mode mismatch')
    for key in ('stage','config','geometry_keys','content_keys'):
        if old[key]!=expected[key]:raise ValueError('Frozen 12-source method mismatch: '+key)
    summary=a.read(source/'summary.json')
    if not synthetic and (summary['status']!='completed' or not summary['precheck']['gate_pass'] or summary['blind']['status']!='completed'):
        raise ValueError('Source confirmation is incomplete or did not pass C0')
    rows=[]
    for sid,arm,angle in cases():
        record={'source':sid,'arm':arm,'angle':angle,'stratum':'legacy' if angle in design()['legacy_angles'] else 'off_grid'}
        try:
            clean=loop.image_path(source,sid,arm);emb=a.read(clean.parent/'embedding.json')
            if emb['source']!=sid or emb['arm']!=arm:raise ValueError('Image identity mismatch')
            paths=[clean]
            if record['stratum']=='legacy':
                pp=loop.case_path(source,sid,arm,angle);paths.append(pp/'attacked.png')
                prior=a.read(pp/'readout.json');blind=a.read(source/'blind'/sid/arm/f'angle_{angle:+03d}'/'result.json')
                for value in (prior,blind):
                    if value['status']!='completed' or value['source']!=sid or value['arm']!=arm or value['attack_angle']!=angle:
                        raise ValueError('Historical condition mismatch')
                    if value['input_sha']!=a.sha(pp/'attacked.png'):raise ValueError('Historical input hash mismatch')
            for path in paths:
                with Image.open(path) as im:
                    if im.mode!='RGB' or im.size!=(512,512):raise ValueError('Saved RGB shape/mode mismatch')
                    im.verify()
            record['status']='ready'
        except Exception as exc:record.update(status='failed',message=str(exc)[:800])
        rows.append(record)
    a.atomic_json(root/'inputs.json',{'conditions':rows,'source_files':len(identity['input_manifest']),
                                   'ready':sum(x['status']=='ready' for x in rows)})
""")
    text=replace_function(text,'result_path',"""
def result_path(root,sid,arm,angle):
    return root/'conditions'/sid/arm/('angle_'+format(angle,'+.1f'))/'result.json'
""")
    text=text.replace("'worker_sha': a.sha(__file__),", "'worker_sha': a.sha(__file__), 'source_method_sha': a.sha(HERE/'source_method.json'),")
    start="""                pp = loop.case_path(route, sid, arm, angle)
                with Image.open(pp / 'attacked.png') as im: observed = im.convert('RGB')"""
    text=text.replace(start,"""                legacy=angle in design()['legacy_angles']
                if legacy:
                    pp=loop.case_path(source,sid,arm,angle);input_path=pp/'attacked.png'
                    with Image.open(input_path) as im:observed=im.convert('RGB')
                else:
                    # Evaluation creates a fixed attack from saved clean RGB, never from a previous rotated view.
                    clean_path=loop.image_path(source,sid,arm)
                    with Image.open(clean_path) as im:observed=b.attack(im.convert('RGB'),angle)
                    input_path=dest.parent/'attacked.png';m.write_image(input_path,observed)""")
    text=text.replace("""                old = a.read(route / 'blind' / sid / arm / f'angle_{angle:+03d}' / 'result.json')
                audit = replay(old, coarse, a.read(pp / 'readout.json'), direct, oracle)""","""                if legacy:
                    old=a.read(source/'blind'/sid/arm/f'angle_{angle:+03d}'/'result.json')
                    audit=replay(old,coarse,a.read(pp/'readout.json'),direct,oracle)
                else:
                    audit={'max_abs_error':None,'decisions_equal':None,'score_atol_pass':None,
                           'historical_coarse_content_rank_accept':None,'scope':'new off-grid attack, no historical counterpart'}""")
    text=text.replace("'input_sha': a.sha(pp / 'attacked.png')", "'input_sha': a.sha(input_path)")
    # Generalize the old reporting code. Selection and all score functions stay unchanged.
    text=text.replace("'planned': 4", "'planned': len(design()['source_ids'])")
    text=text.replace("row = {'source': sid, 'arm': arm, 'angle': angle, 'status': result['status']}",
        "row = {'source': sid, 'arm': arm, 'angle': angle, 'stratum': 'legacy' if angle in design()['legacy_angles'] else 'off_grid', 'status': result['status']}")
    text=text.replace("'completed': len(group)}", "'completed': len(group), 'stratum': 'legacy' if angle in design()['legacy_angles'] else 'off_grid'}")
    # Explicit marginal readability statistics are needed when binary success is already at ceiling.
    text=text.replace("            comparisons.append(comp)","""            for name in ('coarse','fine','oracle'):
                margins=[x[name+'_content_margin'] for x in group if x[name+'_content_margin'] is not None]
                comp[name+'_mean_content_margin_selected_only']=sum(margins)/len(margins) if margins else None
            paired=[x for x in group if x['coarse_content_margin'] is not None and x['fine_content_margin'] is not None]
            comp['paired_margin_count']=len(paired)
            comp['paired_mean_content_margin_gain']=sum(x['fine_content_margin']-x['coarse_content_margin'] for x in paired)/len(paired) if paired else None
            comp['paired_margin_improved']=sum(x['fine_content_margin']>x['coarse_content_margin'] for x in paired)
            comparisons.append(comp)""")
    check_start=text.index("    nominal = [x for x in complete")
    check_end=text.index("    summary = {",check_start)
    text=text[:check_start]+"""    legacy=[x for x in complete if x['stratum']=='legacy']
    nominal=[x for x in complete if x['arm']=='combined' and x['angle'] in (0,10)]
    offsets=[x for x in complete if x['arm']=='combined' and x['angle'] not in (0,10)]
    controls=[x for x in complete if x['arm'] in ('unmarked','sync_only','reference_only')]
    paired=[x for x in offsets if x['coarse_angle_error'] is not None and x['fine_angle_error'] is not None]
    checks={'all_480_completed':len(complete)==480,'source_unchanged':not changed,
        'historical_replay_decisions_equal':len(legacy)==240 and all(x['replay_decisions_equal'] for x in legacy),
        'nominal_no_content_loss':len(nominal)==24 and not any(x['coarse_pass'] and not x['fine_pass'] for x in nominal),
        'nominal_no_angle_degradation':len(nominal)==24 and all(x['fine_angle_error'] is not None and x['coarse_angle_error'] is not None and abs(x['fine_angle_error'])<=abs(x['coarse_angle_error']) for x in nominal),
        'offset_no_content_loss':len(offsets)==72 and not any(x['coarse_pass'] and not x['fine_pass'] for x in offsets),
        'offset_all_selected_and_mean_angle_error_improved':len(paired)==72 and sum(abs(x['fine_angle_error']) for x in paired)<sum(abs(x['coarse_angle_error']) for x in paired),
        'offset_all_selected_and_mean_content_margin_improved':len(paired)==72 and sum(x['fine_content_margin'] for x in paired)>sum(x['coarse_content_margin'] for x in paired),
        'no_new_no_content_control_accept':len(controls)==288 and not any(x['fine_pass'] and not x['coarse_pass'] for x in controls)}
"""+text[check_end:]
    text=text.replace("len(complete) == 80", "len(complete) == 480")
    text=text.replace("'planned_sources': 4, 'planned_conditions': 80", "'planned_sources': 12, 'planned_conditions': 480, 'planned_legacy_conditions':240, 'planned_off_grid_conditions':240")
    text=text.replace("max((x['replay_score_error'] for x in complete), default=None)", "max((x['replay_score_error'] for x in legacy), default=None)")
    text=text.replace("len(complete) == 480 and all(x['replay_score_error'] <= design()['baseline_replay_atol'] for x in complete)", "len(legacy) == 240 and all(x['replay_score_error'] <= design()['baseline_replay_atol'] for x in legacy)")
    text=text.replace("[x for x in complete if not x['replay_decisions_equal']]", "[x for x in legacy if not x['replay_decisions_equal']]")
    text=text.replace("'loaded_models': ['VAE encoder only']", "'loaded_models': ['frozen VAE, encode only']")
    text=text.replace("'scientific_status': 'development_diagnostic_only'", "'scientific_status': 'independent_source_readback_diagnostic_not_calibrated', 'quality_review': 'pending_human_review_of_existing_60_images'")
    (HERE/'run_fine.py').write_text(text,encoding='utf-8')
    # Make the transfer of the selector verifiable, not a new algorithm disguised as a confirmation.
    for name in ('select_fine','blind_pair','ref_margin','replay'):
        def fn(src):
            node=next(x for x in ast.parse(src).body if isinstance(x,ast.FunctionDef) and x.name==name)
            return ast.get_source_segment(src,node)
        assert fn(text)==fn((OLD/'run_fine.py').read_text(encoding='utf-8'))
    compile(text,'run_fine.py','exec')

if __name__=='__main__':build()
