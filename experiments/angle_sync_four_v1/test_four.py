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
        assert route['status']=='not_executed' and route['joint_peak_rank3'] is None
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


def test_split_text_matches_original_pipeline_and_latent_only_generation():
    from types import SimpleNamespace
    from transformers import CLIPTextConfig,CLIPTextModelWithProjection,T5Config,T5EncoderModel
    from diffusers import StableDiffusion3Pipeline,SD3Transformer2DModel,FlowMatchEulerDiscreteScheduler
    from runtime import text_component,combine_text
    torch.set_num_threads(2);torch.manual_seed(71)
    class Tokens:
        model_max_length=77
        def __call__(self,text,padding=None,max_length=None,**kwargs):
            if isinstance(text,str):text=[text]
            ids=torch.zeros(len(text),max_length or 8,dtype=torch.long)
            for i,value in enumerate(text):ids[i,:3]=torch.tensor([1,3+sum(map(ord,value))%20,2])
            return SimpleNamespace(input_ids=ids)
        def batch_decode(self,ids):return ['']*len(ids)
    def clip(width):return CLIPTextModelWithProjection(CLIPTextConfig(vocab_size=32,hidden_size=width,
        intermediate_size=24,num_hidden_layers=2,num_attention_heads=2,max_position_embeddings=77,projection_dim=8)).eval()
    first,second=clip(8),clip(12)
    third=T5EncoderModel(T5Config(vocab_size=32,d_model=32,d_kv=8,d_ff=48,num_layers=1,num_heads=2,dropout_rate=0)).eval()
    tok=Tokens()
    dit=SD3Transformer2DModel(sample_size=8,patch_size=2,in_channels=16,num_layers=1,attention_head_dim=8,
        num_attention_heads=2,joint_attention_dim=32,caption_projection_dim=16,pooled_projection_dim=16,out_channels=16,pos_embed_max_size=8).eval()
    pipe=StableDiffusion3Pipeline(transformer=dit,scheduler=FlowMatchEulerDiscreteScheduler(shift=3),vae=None,
        text_encoder=first,text_encoder_2=second,text_encoder_3=third,tokenizer=tok,tokenizer_2=tok,tokenizer_3=tok)
    with torch.no_grad():
        full=pipe.encode_prompt(prompt='fixed scene',prompt_2=None,prompt_3=None,negative_prompt='',device=torch.device('cpu'),max_sequence_length=256)
        separate=[]
        for prompt in ('fixed scene',''):
            separate.append(combine_text(text_component(first,tok,prompt,'clip1','cpu'),
                text_component(second,tok,prompt,'clip2','cpu'),text_component(third,tok,prompt,'t5','cpu')))
    for actual,expected in zip((separate[0]['embeds'],separate[1]['embeds'],separate[0]['pooled'],separate[1]['pooled']),full):
        assert torch.equal(actual,expected)
    pipe.register_modules(text_encoder=None,text_encoder_2=None,text_encoder_3=None,tokenizer=None,tokenizer_2=None,tokenizer_3=None)
    pipe.set_progress_bar_config(disable=True)
    captured={}
    def callback(p,i,t,kw):
        if i==18:captured['z18']=kw['latents'].clone()
        return kw
    out=pipe(prompt_embeds=full[0],negative_prompt_embeds=full[1],pooled_prompt_embeds=full[2],negative_pooled_prompt_embeds=full[3],
        height=64,width=64,num_inference_steps=20,guidance_scale=4.5,output_type='latent',callback_on_step_end=callback)
    assert out.images.shape==captured['z18'].shape==(1,16,8,8)
    assert torch.isfinite(out.images).all()


def test_sequential_loader_one_encoder_and_cache_resume(tmp_path,monkeypatch):
    import runtime as rt
    import transformers
    live=[];loads=[]
    class Model:
        def __init__(self,name):
            assert not live,'More than one encoder resident'
            live.append(name);self.name=name
        def eval(self):return self
        def requires_grad_(self,value):return self
        def __del__(self):live.remove(self.name)
    def load(*args,**kwargs):
        assert kwargs['low_cpu_mem_usage'] and kwargs['device_map']=={'':'cuda'}
        loads.append(kwargs['subfolder']);return Model(kwargs['subfolder'])
    for cls in (transformers.CLIPTextModelWithProjection,transformers.T5EncoderModel):monkeypatch.setattr(cls,'from_pretrained',load)
    for cls in (transformers.CLIPTokenizer,transformers.T5TokenizerFast):monkeypatch.setattr(cls,'from_pretrained',lambda *a,**kw:object())
    monkeypatch.setattr(torch.cuda,'is_bf16_supported',lambda:False)
    def component(model,tok,prompt,kind,device):
        value={'embeds':torch.ones(1,256 if kind=='t5' else 77,32 if kind=='t5' else 8)}
        if kind!='t5':value['pooled']=torch.ones(1,8)
        return value
    monkeypatch.setattr(rt,'text_component',component)
    rows=[{'id':'train01','prompt':'scene'}]
    rt.prepare_conditions(m.config(),rows,tmp_path,m.a.atomic_json)
    assert loads==['text_encoder','text_encoder_2','text_encoder_3'] and not live
    assert rt.load_tensor(tmp_path/'conditions/train01/combined.pt')['embeds'].shape==(1,333,32)
    rt.prepare_conditions(m.config(),rows,tmp_path,m.a.atomic_json)
    assert len(loads)==3


def test_dependencies_fail_before_model_load(tmp_path,monkeypatch):
    root,cfg,identity=m.initialize(tmp_path/'out',tmp_path/'source',True)
    def forbidden(*args,**kwargs):raise AssertionError('Model should not load')
    monkeypatch.setattr(m,'ToyRuntime',forbidden)
    monkeypatch.setattr(m,'valid_source_b',lambda *args:{})
    for fn,args in ((m.run_r,(root,tmp_path/'source',cfg,identity,True)),
        (m.run_cw,(root,cfg,identity,True)),(m.run_l,(root,cfg,identity,True))):
        with pytest.raises(FileNotFoundError):fn(*args)


def test_notebook_driver_records_killed_worker(tmp_path):
    import nbformat,sys
    NAME='CEG_WM_AngleSync_FourRoutes_RLWC_MemoryFix_Colab.ipynb'
    REPO=Path(__file__).resolve().parents[2]
    nb=nbformat.read(REPO/'notebooks'/NAME,as_version=4)
    setup=next(c.source for c in nb.cells if c.cell_type=='code' and 'def run_command(' in c.source)
    setup=setup.replace('VALIDATION_ONLY = False','VALIDATION_ONLY = True')
    setup=setup.replace('/content/angle_sync_four_v1',str(tmp_path/'worker')).replace('/content/drive/MyDrive/CEG-WM/angle-sync-four-routes-v1',str(tmp_path/'out'))
    namespace={};exec(compile(setup,'notebook_setup','exec'),namespace)
    log=tmp_path/'killed.log'
    with pytest.raises(RuntimeError,match='-9.*SIGKILL'):
        namespace['run_command']([sys.executable,'-c','import os,signal; os.kill(os.getpid(),signal.SIGKILL)'],log)
    records=[json.loads(line) for line in Path(str(log)+'.process.jsonl').read_text().splitlines()]
    assert [r['state'] for r in records]==['started','exited']
    assert records[-1]['returncode']==-9
