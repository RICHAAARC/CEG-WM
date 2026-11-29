"""Stage B semantics: exact zero baseline, rotation signs, budgets and identities."""
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import stage_b as b
a=b.a
pytestmark=pytest.mark.quick


@pytest.fixture
def cfg():
    cfg=a.read(b.HERE/"config.json"); cfg.update(image_size=64,patch_size=24,downsample=1)
    return cfg


@pytest.fixture
def assets(): return a.asset_view(a.ToyVAE(),a.ToyProcessor())


def call(arm,z,cfg,assets):
    cb=b.StageBCallback(arm,assets,cfg)
    for step in range(20): z=cb(None,step,20-step,{"latents":z})["latents"]
    cb.finish(); return z,cb


@pytest.mark.parametrize("dtype",[torch.float32,torch.float16,torch.bfloat16])
def test_zero_exact_stage_a_and_rotated_budget(dtype,cfg,assets):
    z=torch.randn(1,3,64,64,generator=torch.Generator().manual_seed(17)).to(dtype)
    zero=next(arm for arm in b.arms() if arm["id"]=="zero")
    result,cb=call(zero,z,cfg,assets)
    old=a.StageACallback("local",assets,cfg); expected=z
    for step in range(20): expected=old(None,step,20-step,{"latents":expected})["latents"]
    assert torch.equal(result,expected)
    for arm in b.arms():
        result,cb=call(arm,z,cfg,assets)
        delta=(result-z).clone(); a.patch_view(delta,cfg).zero_()
        assert torch.count_nonzero(delta)==0
        if arm["channel"] is not None:
            assert 0<cb.measurement["budget"]["relative_l2"]<=.012
            assert cb.measurement["whole_latent_relative_l2"]<.012
        else: assert torch.equal(result,z)


def test_rotation_ccw_matches_pil_and_pre_sign():
    pattern=torch.zeros(1,1,33,33); pattern[0,0,16,25]=1
    rotated=b.rotate_carrier(pattern,90)
    assert tuple(torch.nonzero(rotated[0,0]==rotated.max())[0].tolist())==(7,16)
    image=Image.fromarray((pattern[0,0].numpy()*255).astype(np.uint8)).convert("RGB")
    actual=np.asarray(b.attack(image,90))[...,0]
    assert tuple(np.unravel_index(actual.argmax(),actual.shape))==(7,16)
    # Also verify the small angles actually used, with an off-center asymmetric marker.
    pattern=torch.zeros(1,1,65,65); pattern[...,30:35,48:53]=1
    image=Image.fromarray((pattern[0,0].numpy()*255).astype(np.uint8)).convert("RGB")
    for degrees in (-10,10):
        x=b.rotate_carrier(pattern,degrees)[0,0].clamp(min=0).numpy()
        y=np.asarray(b.attack(image,degrees))[...,0].astype(float)
        # Discard only the attack's gray outer fill when measuring the marker centroid.
        x=x[8:-8,8:-8]; y=y[8:-8,8:-8]
        yy,xx=np.indices(x.shape)
        assert abs((yy*x).sum()/x.sum()-(yy*y).sum()/y.sum())<.3
        assert abs((xx*x).sum()/x.sum()-(xx*y).sum()/y.sum())<.3
    for arm in b.arms():
        if arm["role"]=="prerotated": assert arm["pre_angle"]+arm["channel"]==0


def test_identities_same_control_and_counts():
    assert len(b.arms())==6 and len({arm["id"] for arm in b.arms()})==6
    assert len(set(b.READER_KEYS))==35 and b.KEYS[0]==a.TARGET_KEY
    assert b.arm_for(0,"upright")==b.arm_for(0,"prerotated")=="zero"
    for c in (-10,10):
        group=[arm for arm in b.arms() if arm["channel"]==c]
        assert len(group)==2 and {arm["pre_angle"] for arm in group}=={0,-c}
    cfg=a.read(b.HERE/"config.json")
    assert len(cfg["sources"])*len(b.arms())*len(cfg["attack_angles"])==312


def test_reader_no_angle_and_exact_stage_a(cfg,assets):
    image=Image.fromarray(np.random.default_rng(5).integers(0,256,(64,64,3),dtype=np.uint8))
    scores=b.read_image(image,b.READER_KEYS,assets,cfg)
    old=a.read_image(image,b.READER_KEYS,assets,cfg)["local"]
    assert scores==old
    assert list(inspect.signature(b.read_image).parameters)==["image","detection_keys","assets","cfg"]
    assert np.array_equal(np.asarray(b.attack(image,0)),np.asarray(image))


def test_no_favorable_tie_resolution():
    result=b.peak_summary([(-10,.5),(0,.5),(10,.5)],10,2)
    assert result["peak_angles"]==[-10,0,10] and not result["peak_in_expected_window"]


def test_resume_missing_conditions_fixed_denominator(tmp_path,cfg,assets,monkeypatch):
    torch.set_num_threads(2); cfg["sources"]=cfg["sources"][:1]; cfg["attack_angles"]=[-10,0,10]
    a.atomic_json(tmp_path/"run.json",{"mode":"synthetic_engineering_only"})
    summary=b.synthetic_generate(tmp_path,cfg)
    assert summary["planned_unique_conditions"]==18 and summary["completed_unique_conditions"]==18
    assert summary["planned_unique_marked_conditions"]==15 and summary["planned_unmarked_conditions"]==3
    snapshots={str(p):a.sha(p) for p in tmp_path.glob("source*/*/image.png")}
    monkeypatch.setattr(b,"read_image",lambda *x: (_ for _ in ()).throw(AssertionError("must use completed cache")))
    assert b.evaluate(tmp_path,cfg,assets)["completed_unique_conditions"]==18
    assert snapshots=={str(p):a.sha(p) for p in tmp_path.glob("source*/*/image.png")}
    unit=tmp_path/cfg["sources"][0]["id"]/"prerotated_+10"
    (unit/b.angle_name(10)/"complete.json").unlink()
    summary=b.report(tmp_path,cfg)
    assert summary["planned_unique_conditions"]==18 and summary["completed_unique_conditions"]==17
    assert summary["completed_sources"]==0
    curve=next(c for c in a.read(tmp_path/"curves.json") if c["arm"]=="prerotated_+10")
    assert curve["peak_in_expected_window"] is None


def test_generation_interface_seed_and_callback(tmp_path,cfg,monkeypatch):
    import diffusers
    cfg["sources"]=cfg["sources"][:1]
    class Pipe:
        def __init__(self):
            self.vae=a.ToyVAE(); self.image_processor=a.ToyProcessor(); self.calls=[]
            self.text_encoder=self.text_encoder_2=self.text_encoder_3=object()
            self.scheduler=SimpleNamespace(config={"fixture":True})
        def enable_model_cpu_offload(self): pass
        def __call__(self,**kwargs):
            self.calls.append(kwargs)
            z=torch.randn((1,3,64,64),generator=kwargs["generator"])*.15
            for step in range(kwargs["num_inference_steps"]):
                z=kwargs["callback_on_step_end"](self,step,20-step,{"latents":z*.999})["latents"]
            pixels=((z[0].permute(1,2,0)/2+.5).clamp(0,1)*255).round().byte().numpy()
            return SimpleNamespace(images=[Image.fromarray(pixels)])
    pipe=Pipe()
    monkeypatch.setattr(diffusers.StableDiffusion3Pipeline,"from_pretrained",lambda *x,**y:pipe)
    b.generate(tmp_path,cfg,{"generation_dtype":"float16"})
    assert len(pipe.calls)==6
    assert {x["generator"].initial_seed() for x in pipe.calls}=={cfg["sources"][0]["seed"]}
    assert all(x["num_inference_steps"]==20 and x["callback_on_step_end_tensor_inputs"]==["latents"] for x in pipe.calls)
    b.generate(tmp_path,cfg,{"generation_dtype":"float16"})
    assert len(pipe.calls)==6
