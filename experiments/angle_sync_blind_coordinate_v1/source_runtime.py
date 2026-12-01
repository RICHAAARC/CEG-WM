import os,torch
from common import m

class SourceDtypeRuntime(m.Runtime):
    """Original frozen runtime, with writer dtype pinned to its source trajectory.

    Loading weights directly in the source dtype avoids bf16->fp16 conversion loss
    when the original source was made on T4 and the new run uses L4.
    """
    def __init__(self, cfg, dtype):
        from diffusers import AutoencoderKL, SD3Transformer2DModel
        if not torch.cuda.is_available(): raise RuntimeError('Real writer requires a Colab GPU')
        if dtype not in (torch.float16, torch.bfloat16): raise ValueError('Unexpected real trajectory dtype')
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            raise RuntimeError('Source trajectory uses bfloat16; select a GPU supporting that dtype')
        self.cfg, self.device, self.dtype = cfg, 'cuda', dtype
        kwargs = dict(revision=cfg['model_revision'], token=os.environ.get('HF_TOKEN'))
        self.vae = AutoencoderKL.from_pretrained(cfg['model_id'], subfolder='vae', torch_dtype=torch.float32, **kwargs).to(self.device).eval().requires_grad_(False)
        self.vae.enable_gradient_checkpointing()
        self.transformer = SD3Transformer2DModel.from_pretrained(cfg['model_id'], subfolder='transformer', torch_dtype=dtype, **kwargs).to(self.device).eval().requires_grad_(False)
        self.transformer.enable_gradient_checkpointing()
