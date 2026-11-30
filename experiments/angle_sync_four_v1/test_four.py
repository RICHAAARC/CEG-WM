"""Explicit CPU engineering tests; never claim real watermark success."""
import json
from pathlib import Path
import pytest
import torch
import core
import run as m
from runtime import Runtime,ToyRuntime

def test_projection_includes_rounding_and_gradients():
    torch.manual_seed(9)
    for dtype in (torch.float32,torch.float16,torch.bfloat16):
        host=torch.randn(1,16,24,24).to(dtype)
        raw=torch.randn(1,16,24,24,requires_grad=True)
        direction=core.budget_direction(raw,host)
        marked=core.inject_rounded(host,direction)
        assert float((marked.float()-host.float()).norm()/host.float().norm())<=.012001
        marked.float().square().sum().backward()
        assert torch.isfinite(raw.grad).all() and raw.grad.norm()>0

def test_midpoint_reverse_uses_four_calls_and_public_condition_only():
    calls=[];rt=object.__new__(Runtime)
    public={'embeds':torch.zeros(1),'pooled':torch.zeros(1)}
    def velocity(z,sigma,condition,cfg_scale=1.):
        assert condition is public and cfg_scale==1
        calls.append(sigma);return torch.ones_like(z)*2
    rt.velocity=velocity
    result=rt.reverse(torch.zeros(1,16,24,24),public,.003)
    assert len(calls)==4 and torch.allclose(result,torch.full_like(result,.006))

def test_analytic_rotation_sign_and_identity_peak():
    cfg=m.config();bank=m.carrier_bank(cfg,kind='C')
    for idx,channel in enumerate(core.CHANNELS):
        pre=core.analytic_carrier(m.b.KEYS[channel],-channel)
        curve=[(angle,float(bank(core.rotate(pre,angle))[0,idx])) for angle in cfg['angles']]
        assert max(curve,key=lambda x:x[1])[0]==channel

def test_wrong_keys_and_split_separation():
    rows=m.sources();assert len(rows)==52
    assert len({r['seed'] for r in rows})==52 and len({r['prompt'] for r in rows})==52
    assert sum(r['split']=='train' for r in rows)==32
    assert sum(r['split']=='test' for r in rows)==12
    assert not set(f'four-route-W-TRAIN-WRONG-{i:02d}' for i in range(8))&set(m.a.WRONG_KEYS)

def test_reservation_is_bounded(tmp_path):
    assert [m.reserve(tmp_path/'ledger.json',2) for _ in range(4)]==[0,1,None,None]

def test_missing_conditions_are_not_success(tmp_path):
    root,cfg,identity=m.initialize(tmp_path/'out',tmp_path/'absent',True)
    m.report(root,cfg,identity)
    summary=m.a.read(root/'summary.json')
    assert summary['scientific_status']=='not_established'
    for route in summary['routes']:
        assert route['status']=='incomplete' and route['joint_peak_rank3']==0
        assert len(route['missing_conditions'])==route['planned_conditions']

def test_L_reader_has_background_not_35_fake_keys():
    torch.set_num_threads(2)
    reader=core.RGBReader();result=reader(torch.rand(1,3,512,512))
    assert result.shape==(1,4)
    result.sum().backward()

def test_W_gradient_crosses_tail_decode_rotate_encode():
    torch.set_num_threads(2);cfg=m.config();rt=ToyRuntime(cfg)
    bank=m.carrier_bank(cfg,training=True)
    host=torch.randn(1,16,64,64)*.1
    raw=torch.randn(1,16,24,24,requires_grad=True)
    marked=core.insert(host,core.crop(host,24)+core.budget_direction(raw,core.crop(host,24)))
    rgb=core.quantize_ste(rt.decode(rt.tail(marked,{})))
    observed=rt.encode(core.quantize_ste(core.rotate(rgb,10,128/255)))
    bank(core.crop(observed,24))[0,0].backward()
    assert raw.grad is not None and torch.isfinite(raw.grad).all() and raw.grad.norm()>0

def test_real_scheduler_and_tiny_sd3_transformer_gradient():
    from diffusers import SD3Transformer2DModel,FlowMatchEulerDiscreteScheduler
    from runtime import schedule
    torch.set_num_threads(2)
    rt=object.__new__(Runtime);rt.device='cpu';rt.dtype=torch.float32;rt.cfg=m.config()
    rt.transformer=SD3Transformer2DModel(sample_size=8,patch_size=2,in_channels=16,num_layers=1,
        attention_head_dim=8,num_attention_heads=2,joint_attention_dim=32,caption_projection_dim=16,
        pooled_projection_dim=16,out_channels=16,pos_embed_max_size=8).eval().requires_grad_(False)
    rt.transformer.enable_gradient_checkpointing()
    z=torch.randn(1,16,8,8,requires_grad=True)
    scheduler=FlowMatchEulerDiscreteScheduler(shift=3);sc=schedule(dict(scheduler.config))
    condition={'embeds':torch.randn(2,16,32),'pooled':torch.randn(2,16)}
    cache={'sigma':float(sc.sigmas[19]),'sigma_next':0.,'condition':condition,'scheduler_config':dict(scheduler.config)}
    actual=rt.tail(z,cache)
    with torch.no_grad():
        raw=rt.transformer(hidden_states=torch.cat([z.detach(),z.detach()]),timestep=sc.timesteps[19].expand(2),encoder_hidden_states=condition['embeds'],pooled_projections=condition['pooled'],return_dict=False)[0]
        uncond,cond=raw.chunk(2);v=uncond+4.5*(cond-uncond);sc.set_begin_index(19)
        expected=sc.step(v,sc.timesteps[19],z.detach(),return_dict=False)[0]
    assert torch.equal(actual,expected)
    actual.square().mean().backward()
    assert z.grad is not None and torch.isfinite(z.grad).all() and z.grad.norm()>0
