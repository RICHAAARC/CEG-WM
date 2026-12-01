"""Selected CPU engineering tests; no pretrained models and no scientific claims."""
import inspect,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pytest,torch
import geometry as g
from common import core,m,f
from assets import Assets,MASTER,WRONG_MASTER
from blind import Detector
import run_coordinate as w
torch.set_num_threads(2)

def test_rigid_anchor_mapping_and_crop_origin():
    for pose in w.design()['poses']:
        t=[-pose['crop'][0],-pose['crop'][1]];theta=pose['angle']
        h=pose['crop'][3]-pose['crop'][1];width=pose['crop'][2]-pose['crop'][0]
        origin=g.move(g.ORIGIN,theta,t)
        assert origin!=[width/2,h/2]
        assert 84<origin[0]<width-84 and 84<origin[1]<h-84
        for site in g.SITES:
            observed=g.move(site,theta,t)
            assert g.translation_from_anchor(observed,site,theta)==pytest.approx(t)
            # Radial support remains inside the cropped image for every assignment.
            assert 84<observed[0]<width-84 and 84<observed[1]<h-84

def test_isotropic_rectangular_rotation_and_sign():
    image=torch.full((1,1,160,240),128/255);image[...,79:81,159:161]=1
    rotated=g.rotate_canvas(image,90)
    weighted=(rotated[0,0]-128/255).clamp_min(0)
    points=g.grid(160,240,'cpu')
    center=(points*weighted[...,None]).sum((0,1))/weighted.sum()
    assert center.tolist()==pytest.approx([120,40],abs=.01)
    square=torch.rand(1,3,64,64)
    assert torch.allclose(g.rotate_canvas(square,10),core.rotate(square,10,128/255),atol=2e-5)

def test_warp_crop_and_exact_rigid_inverse():
    image=torch.rand(1,3,512,512)
    crop=[16,0,512,480];attacked=g.attack(image,0,crop)
    result=g.rectify(attacked,0,[-16,0])
    assert torch.allclose(result[...,8:472,24:504],image[...,8:472,24:504],atol=5e-5)
    assert g.shift_translation([-16,0],90,8,0)==pytest.approx([-16,-8])

def test_union_norm_all_arms_actual_dtype():
    for dtype in (torch.float32,torch.float16,torch.bfloat16):
        host=(torch.randn(1,16,64,64)*.3).to(dtype)
        for site in g.SITES:
            units=[core.unit(torch.randn(1,16,24,24)*g.support()) for _ in range(3)]
            fields,record=g.mixtures(host,units,site)
            assert record['union_pixels']==1088
            assert all(x<=.048*(1+1e-6) for x in record['relative_l2'].values())
            mask=g.union_mask(host,site)
            for name,value in fields.items():
                assert torch.count_nonzero((value.float()-host.float())*(~mask))==0

def test_public_codebook_and_heldout_banks():
    for variant in w.VARIANTS:
        train=Assets('cpu',variant,training=True);test=Assets('cpu',variant);wrong=Assets('cpu',variant,WRONG_MASTER)
        n=len(train.keys)
        assert n==(4 if variant=='ABC' else 2)
        assert torch.equal(train.marker_bank.template[:n],test.marker_bank.template[:n])
        assert not torch.equal(train.marker_bank.template[n:],test.marker_bank.template[n:n+8])
        assert not torch.equal(test.content_bank.template,wrong.content_bank.template)
        assert not any(name in vars(test) for name in ('source','assignment','crop','pose','cache'))
    assert list(inspect.signature(Detector.detect).parameters)==['self','rgb']

def test_one_update_has_all_three_gradients_and_ten_views():
    rt=m.ToyRuntime(f.configuration());cache={'z18':torch.randn(1,16,64,64)*.15}
    for variant in w.VARIANTS:
        assets=Assets('cpu',variant,training=True);assignment=w.assignments()[0]
        param=torch.nn.Parameter(w.initialization(assets,assignment))
        logs=w.loss_update(rt,cache,param,assets,assignment)
        assert len(logs)==10
        assert torch.isfinite(param.grad).all() and all(param.grad[i].norm()>0 for i in range(3))

def test_scan_finds_noncenter_marker_without_assignment():
    assets=Assets('cpu','AB_reference');assets.scan_angles=(0,)
    field=torch.zeros(1,16,68,70)
    # Padded frame marker at (224,192), observed frame at (192,160), site identity 1.
    field=g.insert(field,assets.carrier(assets.keys[1]),(224,192))
    class Runtime:
        def encode(self,rgb):return field
    detector=Detector(Runtime(),assets);detector.encodes=0
    proposals,_=detector.scan(torch.zeros(1,3,480,496))
    assert proposals[0]['site']==1 and proposals[0]['observed_point']==pytest.approx([192,160])
    assert detector.encodes==1

def test_content_read_occurs_only_after_reference_selection(monkeypatch):
    assets=Assets('cpu','AB_reference');rt=m.ToyRuntime(f.configuration());d=Detector(rt,assets)
    p={'site':1,'channel':0,'observed_point':[360,120],'coarse_angle':0}
    monkeypatch.setattr(d,'scan',lambda rgb:([p],1))
    field=torch.zeros(1,16,64,64);field=g.insert(field,assets.carrier(assets.content_key),g.ORIGIN)
    monkeypatch.setattr(d,'refine',lambda rgb,proposal:({'status':'unique','proposal':proposal,'reference':{'margin':1},'angle':0,'translation':[-24,-8]},field))
    result=d.detect(torch.zeros(1,3,480,488))
    assert result['content_accept'] and result['cost']['content_evaluations']==1
    assert result['pose']['predicted_observed_origin']==[232,248]
    monkeypatch.setattr(d,'refine',lambda *args:({'status':'reference_rejected'},None))
    result=d.detect(torch.zeros(1,3,480,488))
    assert result['content'] is None and result['cost']['content_evaluations']==0

def test_reserved_update_is_not_silently_replaced(tmp_path):
    w.a.atomic_json(tmp_path/'attempts.json',{'reserved':1})
    with pytest.raises(ValueError,match='Uncommitted'):
        w.optimize(m.ToyRuntime(f.configuration()),{},Assets('cpu','ABC',training=True),w.assignments()[0],tmp_path)

def test_missing_units_keep_full_denominator(tmp_path):
    root=tmp_path/'results';root.mkdir();source=tmp_path/'source';source.mkdir()
    summary=w.report(root,source,{'mode':'synthetic_engineering_only','input_manifest':{}})
    assert summary['planned_detector_runs']==240 and summary['completed_detector_runs']==0
    assert len(summary['missing_or_failed'])==240 and summary['status']=='incomplete'
    assert sum(x['planned'] for x in summary['comparison'])==240
