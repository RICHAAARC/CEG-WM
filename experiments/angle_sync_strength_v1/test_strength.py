import ast,base64,json,sys,zlib,zipfile
from pathlib import Path
import torch,pytest,nbformat
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import run_strength as x
torch.set_num_threads(2)

def test_only_predeclared_writer_factors_change():
    old=x.j.configuration()
    for route in x.design()['routes']:
        cfg=x.route_config(route);cfg.pop('strength_study')
        for obj in (cfg,cfg['loop'],cfg['joint']):obj['relative_l2']=.012
        cfg['joint']['quality_global_weight']=cfg['joint']['quality_local_weight']=100
        assert cfg==old
    assert [r['relative_l2'] for r in x.design()['routes']]==[.012,.012,.024,.048]

def test_satisfied_zero_gradient_allowed_but_broken_gradient_rejected():
    p=torch.nn.Parameter(torch.ones(3));p.grad=torch.zeros_like(p)
    x.validate_gradient(p,{'rank':{'content':0.},'quality':0.})
    with pytest.raises(ValueError,match='Positive objective'):x.validate_gradient(p,{'rank':{'content':.1}})
    p.grad[0]=float('nan')
    with pytest.raises(ValueError,match='Invalid'):x.validate_gradient(p,{'rank':{'content':0.}})

def test_no_mse_gradient_matches_frozen_math():
    cfg=x.route_config(x.design()['routes'][1]);rt=x.m.ToyRuntime(cfg)
    z=torch.randn(1,16,64,64)*.15;cache={'z18':z};clean=rt.decode(rt.tail(z,cache)).detach();banks=x.j.training_banks(cfg,'cpu')
    p=torch.nn.Parameter(x.j.fixed_initialization(cfg,'cpu'));q=torch.nn.Parameter(p.detach().clone())
    left=x.frozen_accumulate_update(rt,cache,p,banks,cfg,clean)
    right=x.accumulate_no_mse(rt,cache,q,banks,cfg,clean)
    assert left==right
    torch.testing.assert_close(p.grad,q.grad,atol=1e-9,rtol=1e-6)

@pytest.mark.parametrize('cap',[.012,.024,.048])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
def test_actual_shared_budget(cap,dtype):
    route={'relative_l2':cap,'pixel_mse_weight':0};cfg=x.route_config(route)
    host=torch.randn(1,16,24,24).to(dtype)
    patches,meta=x.j.joint_patches(x.j.fixed_initialization(cfg,'cpu'),host,cfg)
    assert all(v<=cap*(1+1e-6) for v in meta['actual_relative_l2'].values())
    assert meta['actual_relative_l2']['combined']>.9*cap

def populate_C0(root):
    cfg=x.j.configuration();read={'geometry':{'candidate_angles':[10,0],'reference_pass':True},'content':{'rank_pass':True}}
    for sid in cfg['loop']['source_ids']:
        for arm in x.loop.ARMS:
            if arm!='unmarked':x.a.atomic_json(x.loop.image_path(root,sid,arm).parent/'embedding.json',{'quality':{'psnr_db':1,'patch_psnr_db':1}})
            for angle in cfg['loop']['attack_angles']:
                x.a.atomic_json(x.loop.case_path(root,sid,arm,angle)/'readout.json',{'status':'completed','direct':read,'oracle':read})
    return cfg

def test_low_PSNR_cannot_block_readability_C0(tmp_path):
    cfg=populate_C0(tmp_path)
    assert not x.original_precheck_summary(tmp_path,cfg)['gate_pass']
    rec=x.readability_precheck(tmp_path,cfg)
    assert rec['gate_pass'] and 'quality_screen_pass' not in rec
    p=x.loop.case_path(tmp_path,'new02','content_only',0)/'readout.json'
    r=x.a.read(p);r['direct']['content']['rank_pass']=False;x.a.atomic_json(p,r)
    assert not x.readability_precheck(tmp_path,cfg)['gate_pass']

def test_human_review_ids_and_ratings_preserved(tmp_path):
    source=tmp_path/'input';x.a.atomic_json(source/'run.json',{'sources':[{'id':s,'prompt':'A natural image.'} for s in x.design()['source_ids']]})
    for route in x.design()['routes']:
        for sid in x.design()['source_ids']:
            for arm in x.loop.ARMS:x.m.write_image(x.loop.image_path(tmp_path/route['id'],sid,arm),x.Image.new('RGB',(512,512),(50,60,70)))
    x.review_gallery(tmp_path,source);mapping=(tmp_path/'private_review_mapping.json').read_bytes()
    ratings=tmp_path/'blinded_review/ratings.csv';ratings.write_text('human-entered-rating\n')
    x.review_gallery(tmp_path,source)
    assert ratings.read_text()=='human-entered-rating\n' and (tmp_path/'private_review_mapping.json').read_bytes()==mapping
    assert x.a.read(tmp_path/'review_status.json')['available']==80
    with zipfile.ZipFile(tmp_path/'blinded_review.zip') as z:
        assert 'private_review_mapping.json' not in z.namelist()
        public=z.read('index.html').decode()
        assert all(r['id'] not in public for r in x.design()['routes'])
        assert len([n for n in z.namelist() if n.endswith('_full.png')])==80

def test_frozen_joint_payload_and_drive_first():
    repo=HERE.parents[1]
    def payload(name):
        nb=nbformat.read(repo/'notebooks'/name,as_version=4)
        source=next(c.source for c in nb.cells if c.cell_type=='code' and c.source.startswith('raw=zlib.decompress'))
        value=next(n.value for n in ast.walk(ast.parse(source)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>1000)
        return nb,json.loads(zlib.decompress(base64.b64decode(value)))
    _,old=payload('CEG_WM_AngleSync_Joint16_C0_C1_Colab.ipynb');nb,new=payload('CEG_WM_AngleSync_Strength_NoMSE_Colab.ipynb')
    assert all(new['frozen_joint/'+k]==v for k,v in old.items())
    assert new['run_strength.py']==(HERE/'run_strength.py').read_text(encoding='utf-8')
    assert next(c.source.strip() for c in nb.cells if c.cell_type=='code')=="from google.colab import drive\ndrive.mount('/content/drive')"
    nbformat.validate(nb)
    for c in nb.cells:
        if c.cell_type=='code':compile(c.source,'cell','exec')
