"""CPU checks for actual CEG primitive reuse and stage-A experiment semantics."""
import inspect
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import stage_a as a
from cegwm.method.hf import inject_hf_carrier, score_hf_image

pytestmark=pytest.mark.quick


@pytest.fixture
def cfg():
    result=a.read(a.HERE/"config.json")
    result.update(image_size=64,patch_size=24,downsample=1)
    return result


@pytest.fixture
def assets():
    return a.asset_view(a.ToyVAE(),a.ToyProcessor())


def invoke(arm,z,cfg,assets):
    cb=a.StageACallback(arm,assets,cfg)
    for step in range(20):
        z=cb(None,step,20-step,{"latents":z})["latents"]
    return z,cb


@pytest.mark.parametrize("dtype",[torch.float32,torch.float16,torch.bfloat16])
def test_original_injection_and_patch_budget(dtype,cfg,assets):
    z=torch.randn(1,3,64,64,generator=torch.Generator().manual_seed(7)).to(dtype)
    full,cb=invoke("global",z,cfg,assets)
    expected,budget=inject_hf_carrier(z,a.TARGET_KEY,assets)
    assert torch.equal(full,expected)
    assert cb.finish()["callback_steps"]==list(range(20))
    local,cb=invoke("local",z,cfg,assets)
    expected_patch,budget=inject_hf_carrier(a.patch_view(z,cfg),a.TARGET_KEY,assets)
    assert torch.equal(a.patch_view(local,cfg),expected_patch)
    outside=(local-z).clone(); a.patch_view(outside,cfg).zero_()
    assert torch.count_nonzero(outside)==0
    assert 0<budget.relative_l2<=.012
    assert cb.measurement["whole_latent_relative_l2"]<.012
    null,cb=invoke("unmarked",z,cfg,assets)
    assert torch.equal(null,z) and cb.finish()["injection"] is None


def test_callback_requires_remaining_denoising_step(cfg,assets):
    cb=a.StageACallback("local",assets,cfg)
    z=torch.ones(1,3,64,64)
    for step in range(19): cb(None,step,20-step,{"latents":z})
    with pytest.raises(RuntimeError,match="20 callbacks"): cb.finish()
    with pytest.raises(RuntimeError,match="repeated"): cb(None,18,2,{"latents":z})


def test_blind_reader_matches_original_ceg(cfg,assets):
    pixels=np.random.default_rng(14).integers(0,256,(64,64,3),dtype=np.uint8)
    image=Image.fromarray(pixels)
    keys=(a.TARGET_KEY,a.WRONG_KEYS[0])
    result=a.read_image(image,keys,assets,cfg)
    for i,key in enumerate(keys):
        assert result["global"][i]==pytest.approx(score_hf_image(image,key,assets),abs=1e-12)
        # Identity VAE makes crop-then-encode equal here ONLY; the production reader encodes full RGB.
        sl=a.bounds(64,24)
        assert result["local"][i]==pytest.approx(score_hf_image(Image.fromarray(pixels[sl,sl]),key,assets),abs=1e-12)
    assert list(inspect.signature(a.read_image).parameters)==["image","detection_keys","assets","cfg"]


def test_reencoding_once_on_full_rgb(cfg):
    class CountVAE(a.ToyVAE):
        def encode(self,pixels):
            self.calls=getattr(self,"calls",[])+[tuple(pixels.shape)]
            return super().encode(pixels)
    vae=CountVAE(); assets=a.asset_view(vae,a.ToyProcessor())
    image=Image.fromarray(np.random.default_rng(1).integers(0,256,(64,64,3),dtype=np.uint8))
    a.read_image(image,(a.TARGET_KEY,)+a.WRONG_KEYS,assets,cfg)
    assert vae.calls==[(1,3,64,64)]


def test_resume_missing_denominator_and_hash_guard(tmp_path,cfg,assets,monkeypatch):
    torch.set_num_threads(2)
    cfg["sources"]=cfg["sources"][:1]
    a.atomic_json(tmp_path/"run.json",{"mode":"synthetic_engineering_only"})
    a.synthetic_generate(tmp_path,cfg)
    saved={str(p.relative_to(tmp_path)):a.sha(p) for p in tmp_path.glob("source*/*/image.png")}
    assert a.read(tmp_path/"summary.json")["completed_source_arms"]==3
    monkeypatch.setattr(a,"read_image",lambda *x: (_ for _ in ()).throw(AssertionError("cached read must not repeat")))
    a.evaluate(tmp_path,cfg,assets)
    assert saved=={str(p.relative_to(tmp_path)):a.sha(p) for p in tmp_path.glob("source*/*/image.png")}
    unit=tmp_path/cfg["sources"][0]["id"]/"local"
    (unit/"readback_complete.json").unlink()
    summary=a.report(tmp_path,cfg)
    assert summary["planned_source_arms"]==3 and summary["completed_source_arms"]==2
    assert summary["completed_sources"]==0 and summary["missing"][0]["arm"]=="local"
    (unit/"image.png").write_bytes(b"modified")
    with pytest.raises(RuntimeError,match="artifact changed"): a.verified(unit,"generated.json")
