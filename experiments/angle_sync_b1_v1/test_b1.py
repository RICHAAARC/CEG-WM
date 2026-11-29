"""B1: exact baseline, key-blind feature weights, immutable sources and fixed denominators."""
import copy
import inspect
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import b1
from readers import FeatureBank
b=b1.b; a=b1.a
pytestmark=pytest.mark.quick


@pytest.fixture
def settings(): return a.read(b1.HERE/"config.json")


@pytest.fixture
def cfg():
    cfg=a.read(b.HERE/"config.json"); cfg.update(image_size=64,patch_size=24,downsample=1)
    return cfg


@pytest.mark.parametrize("channels",[3,16])
def test_original_reader_exact(channels,cfg,settings):
    bank,_=b1.make_bank(cfg,settings,channels)
    observed=torch.randn((1,channels,24,24),generator=torch.Generator().manual_seed(71))
    scores,diagnostics=bank.score(observed)
    assets=a.asset_view(a.ToyVAE(),a.ToyProcessor())
    expected=[a.score_observation(observed,key,assets) for key in b.READER_KEYS]
    assert np.allclose(scores["original"],expected,rtol=0,atol=1e-12)
    assert set(scores)==set(b1.READERS)
    assert all(d["common_to_all_keys"] for d in diagnostics.values())


def test_same_weights_under_candidate_permutation(cfg,settings):
    bank,carriers=b1.make_bank(cfg,settings,3)
    observed=torch.randn((1,3,24,24),generator=torch.Generator().manual_seed(3))
    scores,diag=bank.score(observed)
    reverse=FeatureBank(carriers.flip(0),settings)
    scores2,diag2=reverse.score(observed)
    assert diag==diag2
    for name in b1.READERS: assert np.allclose(scores[name][::-1],scores2[name],atol=1e-14)
    x=bank.features(observed); _,weights=bank.estimate_weights(x)
    bank.templates.fill_(999.)
    _,weights2=bank.estimate_weights(x)
    for name in weights: assert torch.equal(weights[name],weights2[name])


def test_whitening_stability_and_common_transform(cfg,settings):
    bank,_=b1.make_bank(cfg,settings,3)
    x=torch.randn_like(bank.templates[0]); x[0]*=1000; x[1]*=.00001
    centered,weights=bank.estimate_weights(x)
    for w in weights.values():
        assert torch.isfinite(w).all()
        assert w.min()>=.25 and w.max()<=4.
    # Nonuniform feature weights, unlike a common affine transformation of final scores.
    assert weights["regularized_whitening"].std()>0
    assert not torch.equal(weights["group_normalized"],weights["regularized_whitening"])
    assert list(inspect.signature(b1.observe_image).parameters)==["image","assets","cfg"]


def test_roundtrip_zero_identity(tmp_path,cfg,settings):
    result=b1.carrier_roundtrip(tmp_path,cfg,settings,16)
    zero=next(r for r in result if r["channel"]==0)
    assert zero["spatial_cosine_after_roundtrip"]==pytest.approx(1.,abs=1e-12)
    assert zero["original_reader_matched_score_after_roundtrip"]==pytest.approx(1.,abs=1e-12)
    assert all(r["latent_patch_side"]==24 for r in result)


def fixture_source(path,cfg):
    path.mkdir(); cfg=copy.deepcopy(cfg)
    cfg["sources"]=cfg["sources"][:1]; cfg["attack_angles"]=[-10,0,10]
    identity={"stage":"B_separate_angle_channels","mode":"synthetic_engineering_only","config":cfg,
        "reader_keys":list(b.READER_KEYS),"arms":b.arms()}
    a.atomic_json(path/"run.json",identity)
    b.synthetic_generate(path,cfg)
    return cfg


def test_source_readonly_no_generation_and_cached_resume(tmp_path,cfg,settings,monkeypatch):
    torch.set_num_threads(2)
    source=tmp_path/"source"; cfg=fixture_source(source,cfg)
    before={str(p.relative_to(source)):a.sha(p) for p in source.rglob("*") if p.is_file()}
    root,cfg,settings,_=b1.initialize(source,tmp_path/"output",True)
    monkeypatch.setattr(b,"generate",lambda *x: (_ for _ in ()).throw(AssertionError("NO GENERATION")))
    monkeypatch.setattr(b,"synthetic_generate",lambda *x: (_ for _ in ()).throw(AssertionError("NO FIXTURE GENERATION")))
    items=b1.audit(source,root,cfg)
    summary=b1.compare(source,root,cfg,settings,items,True)
    assert summary["baseline_replay_pass"] and summary["completed_unique_conditions"]==18
    monkeypatch.setattr(b1,"observe_image",lambda *x: (_ for _ in ()).throw(AssertionError("Cached result must be reused")))
    assert b1.compare(source,root,cfg,settings,items,True)["completed_unique_conditions"]==18
    after={str(p.relative_to(source)):a.sha(p) for p in source.rglob("*") if p.is_file()}
    assert before==after
    with pytest.raises(ValueError,match="inside source"): b1.initialize(source,source/"bad-output",True)


def test_missing_source_has_fixed_denominator(tmp_path,cfg,settings):
    torch.set_num_threads(2)
    source=tmp_path/"source"; cfg=fixture_source(source,cfg)
    (source/cfg["sources"][0]["id"]/"prerotated_+10"/b.angle_name(10)/"attacked.png").unlink()
    root,cfg,settings,_=b1.initialize(source,tmp_path/"output",True)
    items=b1.audit(source,root,cfg)
    assert len(items)==18 and sum(i["status"]=="available" for i in items)==17
    result=b1.compare(source,root,cfg,settings,items,True)
    assert result["planned_unique_conditions"]==18 and result["completed_unique_conditions"]==17
    assert result["status"]=="incomplete" and not result["baseline_replay_pass"]
    assert all(r["planned_prerotated_nonzero_curves"]==2 for r in result["reader_comparison"])


def test_fixed_real_run_identity_rejects_other_run(tmp_path,cfg):
    source=tmp_path/"source"; source.mkdir()
    a.atomic_json(source/"run.json",{"stage":"B_separate_angle_channels","mode":"sd35_real","config":cfg})
    with pytest.raises(ValueError,match="Expected frozen Stage B"): b1.initialize(source,tmp_path/"out")
