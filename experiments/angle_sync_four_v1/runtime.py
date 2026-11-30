"""SD3.5 frozen forward/gradient operations. The reader reverse path takes only RGB-derived z."""
import gc
import os
from pathlib import Path
from types import SimpleNamespace
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
import core

def text_component(model,tokenizer,prompt,kind,device):
    """Use the pinned pipeline's exact tokenization/hidden-state rule with one encoder resident."""
    from diffusers import StableDiffusion3Pipeline
    view=SimpleNamespace(text_encoder=model,text_encoder_2=model,text_encoder_3=model,
        tokenizer=tokenizer,tokenizer_2=tokenizer,tokenizer_3=tokenizer,tokenizer_max_length=77)
    if kind=='t5':
        embeds=StableDiffusion3Pipeline._get_t5_prompt_embeds(view,[prompt],device=device,max_sequence_length=256)
        result={'embeds':embeds.detach().cpu()}
    else:
        embeds,pooled=StableDiffusion3Pipeline._get_clip_prompt_embeds(view,[prompt],device=device)
        result={'embeds':embeds.detach().cpu(),'pooled':pooled.detach().cpu()}
    if not all(torch.isfinite(v).all() for v in result.values()):raise ValueError('Nonfinite text conditioning')
    return result

def combine_text(first,second,third):
    clip=torch.cat([first['embeds'],second['embeds']],dim=-1)
    clip=F.pad(clip,(0,third['embeds'].shape[-1]-clip.shape[-1]))
    return {'embeds':torch.cat([clip,third['embeds']],dim=-2),
        'pooled':torch.cat([first['pooled'],second['pooled']],dim=-1)}

def prepare_conditions(cfg,rows,root,atomic_json):
    """Sequential CLIP-L / CLIP-G / T5, direct-device streamed loading; no DiT/VAE co-resident."""
    from transformers import CLIPTextModelWithProjection,CLIPTokenizer,T5EncoderModel,T5TokenizerFast
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    jobs=[{'id':'public_empty','prompt':''}]+rows
    def final(row):return root/'public'/'empty.pt' if row['id']=='public_empty' else root/'conditions'/row['id']/'combined.pt'
    jobs=[r for r in jobs if not final(r).exists()]
    if not jobs:return
    for kind,model_cls,tok_cls,sub,tok_sub in [
        ('clip1',CLIPTextModelWithProjection,CLIPTokenizer,'text_encoder','tokenizer'),
        ('clip2',CLIPTextModelWithProjection,CLIPTokenizer,'text_encoder_2','tokenizer_2'),
        ('t5',T5EncoderModel,T5TokenizerFast,'text_encoder_3','tokenizer_3')]:
        pending=[r for r in jobs if not (root/'conditions'/r['id']/(kind+'.pt')).exists()]
        if not pending:continue
        atomic_json(root/'preparation_progress.json',{'status':'loading_text_encoder','component':kind,'pending_prompts':len(pending),'no_generator_loaded':True})
        print('Loading only',kind,'directly to GPU; DiT/VAE/other text encoders are not loaded',flush=True)
        kwargs=dict(revision=cfg['model_revision'],token=os.environ.get('HF_TOKEN'))
        tokenizer=tok_cls.from_pretrained(cfg['model_id'],subfolder=tok_sub,**kwargs)
        model=model_cls.from_pretrained(cfg['model_id'],subfolder=sub,torch_dtype=dtype,
            low_cpu_mem_usage=True,device_map={'':'cuda'},**kwargs).eval().requires_grad_(False)
        try:
            for row in pending:
                with torch.no_grad():component=text_component(model,tokenizer,row['prompt'],kind,torch.device('cuda'))
                save_tensor(root/'conditions'/row['id']/(kind+'.pt'),component)
                print('Cached',kind,row['id'],flush=True)
        finally:
            del model,tokenizer;clear()
    for row in jobs:
        parts=[load_tensor(root/'conditions'/row['id']/(k+'.pt')) for k in ('clip1','clip2','t5')]
        save_tensor(final(row),combine_text(*parts))
    atomic_json(root/'preparation_progress.json',{'status':'text_conditions_ready','completed_prompts_this_call':len(jobs)})

def clear():
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()

def schedule(config,device='cpu'):
    from diffusers import FlowMatchEulerDiscreteScheduler
    scheduler=FlowMatchEulerDiscreteScheduler.from_config(config)
    if scheduler.config.stochastic_sampling:raise ValueError('Stochastic source scheduler unsupported')
    scheduler.set_timesteps(20,device=device)
    return scheduler

class Runtime:
    def __init__(self,cfg,transformer=False):
        from diffusers import AutoencoderKL,SD3Transformer2DModel
        if not torch.cuda.is_available():raise RuntimeError('Real four-route run requires a Colab GPU')
        self.cfg=cfg; self.device='cuda'
        self.dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        kwargs=dict(revision=cfg['model_revision'],token=os.environ.get('HF_TOKEN'))
        self.vae=AutoencoderKL.from_pretrained(cfg['model_id'],subfolder='vae',torch_dtype=torch.float32,**kwargs).to(self.device).eval().requires_grad_(False)
        self.vae.enable_gradient_checkpointing()
        self.transformer=None
        if transformer:
            self.transformer=SD3Transformer2DModel.from_pretrained(cfg['model_id'],subfolder='transformer',torch_dtype=self.dtype,**kwargs).to(self.device).eval().requires_grad_(False)
            self.transformer.enable_gradient_checkpointing()
    def encode(self,rgb):
        def fn(x):return (self.vae.encode(x*2-1).latent_dist.mode()-self.vae.config.shift_factor)*self.vae.config.scaling_factor
        return checkpoint(fn,rgb,use_reentrant=False) if rgb.requires_grad else fn(rgb)
    def decode(self,z):
        def fn(x):return (self.vae.decode(x/self.vae.config.scaling_factor+self.vae.config.shift_factor,return_dict=False)[0]/2+.5).clamp(0,1)
        return checkpoint(fn,z.float(),use_reentrant=False) if z.requires_grad else fn(z.float())
    def velocity(self,z,sigma,condition,cfg_scale=1.):
        if self.transformer is None:raise ValueError('No transformer loaded')
        embeds=condition['embeds'].to(self.device,dtype=self.dtype)
        pooled=condition['pooled'].to(self.device,dtype=self.dtype)
        def fn(x):
            xx=x.to(self.dtype)
            if cfg_scale!=1:xx=torch.cat([xx,xx])
            # Pipeline timesteps remain float32 even when model weights/latents are bf16/fp16.
            t=torch.full((xx.shape[0],),float(sigma)*1000,device=xx.device,dtype=torch.float32)
            v=self.transformer(hidden_states=xx,timestep=t,encoder_hidden_states=embeds,pooled_projections=pooled,return_dict=False)[0]
            if cfg_scale!=1:
                uncond,cond=v.chunk(2);v=uncond+cfg_scale*(cond-uncond)
            return v.float()
        return checkpoint(fn,z,use_reentrant=False) if z.requires_grad else fn(z)
    def tail(self,z,cache):
        # Same scheduler implementation and model-dtype CFG arithmetic as the generation pipeline.
        sch=schedule(cache['scheduler_config'],self.device);sch.set_begin_index(19)
        if abs(float(sch.sigmas[19])-cache['sigma'])>1e-8:raise ValueError('Tail sigma mismatch')
        v=self.velocity(z,cache['sigma'],cache['condition'],self.cfg['guidance_scale']).to(self.dtype)
        return sch.step(v,sch.timesteps[19],z.to(self.dtype),return_dict=False)[0].float()
    def reverse(self,z,public_condition,sigma):
        # Fixed empty conditioning; no source prompt, latent, angle, or key. Four model calls total.
        step=sigma/2
        for i in range(2):
            t=i*step; first=self.velocity(z,t,public_condition)
            mid=z+.5*step*first
            z=z+step*self.velocity(mid,t+.5*step,public_condition)
        return z
    def close(self):
        self.vae=None;self.transformer=None;clear()

class ToyRuntime:
    """CPU engineering only: differentiable surrogate, never real diffusion evidence."""
    device='cpu';dtype=torch.float32
    def __init__(self,cfg,transformer=False):self.cfg=cfg
    def encode(self,rgb):return F.avg_pool2d(rgb*2-1,8).repeat(1,6,1,1)[:,:16]
    def decode(self,z):return (F.interpolate(z[:,:3],scale_factor=8,mode='bilinear',align_corners=False)/2+.5).clamp(0,1)
    def tail(self,z,cache):return z+.003*torch.tanh(z)
    def reverse(self,z,condition,sigma):return z-.003*torch.tanh(z)
    def close(self):pass

def load_tensor(path):return torch.load(path,map_location='cpu',weights_only=True)

def save_tensor(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp.pt');torch.save(value,temp);temp.replace(path)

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
