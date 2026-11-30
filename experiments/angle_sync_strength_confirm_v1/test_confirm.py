import ast,base64,json,sys,zlib
from pathlib import Path
import nbformat,pytest,torch
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import run_confirm as x
torch.set_num_threads(2)

def test_method_and_keys_frozen_only_sources_changed():
    cfg,rows=x.configuration();old=x.s.route_config({'relative_l2':.048,'pixel_mse_weight':0})
    old.pop('strength_study');cfg.pop('confirmation')
    for name in ('joint','loop'):cfg[name]['source_ids']=old[name]['source_ids']
    assert cfg==old and len(rows)==12
    assert x.j.accumulate_update is x.s.accumulate_no_mse
    assert x.e.blind_read is x.loop.blind_read and x.e.Readers is x.loop.Readers
    assert x.j.training_keys(cfg)==x.j.training_keys(old)
    assert x.loop.content_keys(cfg)==x.loop.content_keys(old)
    assert len(x.a.read(HERE/'prior_sources.json'))>=64

def populated(root):
    cfg,rows=x.configuration();yes={'geometry':{'candidate_angles':[10,0],'reference_pass':True},'content':{'rank_pass':True}}
    for row in rows:
        for arm in x.loop.ARMS:
            for angle in cfg['loop']['attack_angles']:
                x.a.atomic_json(x.loop.case_path(root,row['id'],arm,angle)/'readout.json',{'status':'completed','direct':yes,'oracle':yes})
    return cfg

def test_dynamic_C0_no_relaxed_gate(tmp_path):
    cfg=populated(tmp_path);r=x.e.precheck_summary(tmp_path,cfg)
    assert r['gate_pass'] and r['completed_cases']==r['planned_cases']==240 and r['passed_sources']==r['required_sources']==12
    p=x.loop.case_path(tmp_path,'confirm12','combined',10)/'readout.json'
    q=x.a.read(p);q['oracle']['content']['rank_pass']=False;x.a.atomic_json(p,q)
    r=x.e.precheck_summary(tmp_path,cfg);assert not r['gate_pass'] and r['passed_sources']==11
    p.unlink();r=x.e.precheck_summary(tmp_path,cfg);assert r['planned_cases']==240 and r['completed_cases']==239 and len(r['missing'])==1

def test_C1_skip_without_model_and_not_null_success(tmp_path,monkeypatch):
    cfg,_=x.configuration()
    def boom(*a,**kw):raise AssertionError('model must not load')
    monkeypatch.setattr(x.m,'Runtime',boom)
    x.e.run_blind(tmp_path,cfg)
    r=x.e.report(tmp_path,cfg,{'mode':'fixture','stage':'fixture'})
    assert r['planned_sources']==12 and r['planned_output_images']==60
    assert r['blind']['planned_cases']==240 and r['blind']['completed_cases']==0
    assert all(v is None for v in r['blind']['decision_checks'].values())
    assert r['blind']['new_negative_content_rank_pass'] is None

def test_blind_path_count_and_no_truth_interface(tmp_path,monkeypatch):
    cfg,_=x.configuration();cfg['loop']['source_ids']=['confirm01']
    x.a.atomic_json(tmp_path/'precheck.json',{'gate_pass':True})
    for arm in x.loop.ARMS:
        for angle in cfg['loop']['attack_angles']:
            x.m.write_image(x.loop.case_path(tmp_path,'confirm01',arm,angle)/'attacked.png',x.s.Image.new('RGB',(512,512),(100,110,120)))
    calls=[]
    def blind(image,read_geometry,read_content):
        calls.append(image.size)
        return {'initial':{'candidate_angles':[0,10]},'selected_angle':None,'selection_status':'rejected','content_rank_accept':False},None
    monkeypatch.setattr(x.e,'blind_read',blind)
    monkeypatch.setattr(x.e,'Readers',lambda rt,cfg:type('R',(),{'geometry':lambda self,i:None,'content':lambda self,i:None})())
    x.e.run_blind(tmp_path,cfg,True)
    assert len(calls)==20 and len(list((tmp_path/'blind').rglob('result.json')))==20

def test_generation_does_not_reuse_reserved_source(tmp_path,monkeypatch):
    cfg,rows=x.configuration();x.a.atomic_json(tmp_path/'sources/confirm01/generation_attempt.json',{'reserved':1})
    seen=[]
    monkeypatch.setattr(x.e,'prepare_sources',lambda cfg,rs,*args:seen.extend(rs))
    x.prepare(tmp_path,cfg,rows,True)
    assert len(seen)==11 and all(r['id']!='confirm01' for r in seen)
    assert (tmp_path/'sources/confirm01/failure.json').exists()

def payload(name):
    nb=nbformat.read(HERE.parents[1]/'notebooks'/name,4)
    source=next(c.source for c in nb.cells if c.cell_type=='code' and c.source.startswith('raw=zlib.decompress'))
    value=next(n.value for n in ast.walk(ast.parse(source)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>1000)
    return nb,json.loads(zlib.decompress(base64.b64decode(value)))

def test_standalone_payload_and_unchanged_prior_assets():
    _,old=payload('CEG_WM_AngleSync_Strength_NoMSE_Colab.ipynb')
    nb,new=payload('CEG_WM_AngleSync_048_Confirm12_Colab.ipynb')
    assert all(new['frozen_strength/'+k]==v for k,v in old.items())
    assert next(c.source.strip() for c in nb.cells if c.cell_type=='code')=="from google.colab import drive\ndrive.mount('/content/drive')"
    for c in nb.cells:
        if c.cell_type=='code':compile(c.source,'cell','exec')
    assert all(new[n]==(HERE/n).read_text(encoding='utf-8') for n in ['run_confirm.py','evaluation.py','config.json'])
