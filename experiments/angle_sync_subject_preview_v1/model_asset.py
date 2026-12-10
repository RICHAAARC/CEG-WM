"""Frozen InSPyReNet asset only. No diffusion, writer, LF/HF or gradient proxy."""
import hashlib,json,time,urllib.request
from pathlib import Path
import numpy as np
from PIL import Image

WEIGHT_SHA256='0a6fe2a73ab0532d6d0b8d82849a9760a226df719e3063d09b4149ece6f80fcd'
WEIGHT_URL='https://github.com/plemeri/transparent-background/releases/download/1.2.12/ckpt_base.pth'
SPEC=dict(architecture='InSPyReNet_SwinB',depth=64,base_size=[1024,1024],threshold=None,
 weight_sha256=WEIGHT_SHA256,weight_url=WEIGHT_URL,
 archived_weight='/home/richar/projects/CEG-WM/archive/CEG-WM-Archive/models/inspyrenet/ckpt_base.pth',
 official_base_md5='d692e3dd5fa1b9658949d452bebf1cda',
 preprocess='PIL RGB -> bilinear1024x1024 -> float32/255 -> ImageNet mean/std -> NCHW; no crop',
 raw_output='sigmoid of final d0; uncalibrated probability-like activation, not semantic confidence',
 saliency='official per-image min-max sigmoid normalization at1024, epsilon1e-8, then bilinear resize to512 align_corners=True',
 output_precision='float32 maps retained; PNG is visualization only',
 source='archived minimal model files copied byte-for-byte; empty package init; no legacy provider fallback or governance',
 training=False,automatic_expansion=False)

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for part in iter(lambda:f.read(1024*1024),b''):h.update(part)
 return h.hexdigest()

def ensure_weight(base,extra_path=None):
 base=Path(base);target=base/'assets'/'inspyrenet-base-0a6fe2a7.pth'
 candidates=([Path(extra_path)] if extra_path else [])+[
  target,Path('/content/drive/MyDrive/CEG-WM/models/inspyrenet/ckpt_base.pth'),
  Path('/content/drive/MyDrive/CEG-WM/models/ckpt_base.pth'),Path.home()/'.transparent-background/ckpt_base.pth']
 checks=[]
 for path in candidates:
  if not path.is_file():continue
  digest=sha(path);checks.append(dict(path=str(path),sha256=digest,match=digest==WEIGHT_SHA256))
  if digest==WEIGHT_SHA256:return path,dict(origin='existing_verified_asset',checks=checks,seconds=0.)
  if path==target or (extra_path and path==Path(extra_path)):raise ValueError('Explicit/frozen weight checksum mismatch: '+str(path))
 target.parent.mkdir(parents=True,exist_ok=True);tmp=target.with_suffix('.download');tick=time.perf_counter()
 with urllib.request.urlopen(WEIGHT_URL,timeout=60) as response, tmp.open('wb') as f:
  while True:
   chunk=response.read(1024*1024)
   if not chunk:break
   f.write(chunk)
 if sha(tmp)!=WEIGHT_SHA256:raise ValueError('Official weight SHA256 mismatch; file retained, no alternate model')
 tmp.replace(target)
 return target,dict(origin='official_exact_asset_download',url=WEIGHT_URL,checks=checks,seconds=time.perf_counter()-tick)

def load_model(path,device='cpu'):
 import torch
 from inspyrenet_frozen.InSPyReNet import InSPyReNet_SwinB
 if sha(path)!=WEIGHT_SHA256:raise ValueError('Frozen weight changed')
 model=InSPyReNet_SwinB(depth=64,pretrained=False,base_size=[1024,1024],threshold=None)
 state=torch.load(path,map_location='cpu',weights_only=True)
 model.load_state_dict(state,strict=True);del state
 model.eval().to(device)
 for p in model.parameters():p.requires_grad_(False)
 return model

def preprocess(image):
 import torch
 rgb=image.convert('RGB').resize((1024,1024),Image.Resampling.BILINEAR)
 array=np.asarray(rgb,dtype=np.float32)/255
 array=(array-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
 return torch.from_numpy(array.transpose(2,0,1).copy())[None]

def infer(model,image,device='cpu'):
 import torch
 import torch.nn.functional as F
 if image.size!=(512,512):raise ValueError('Frozen layout requires512x512 originals; no silent resize or crop')
 tick=time.perf_counter();x=preprocess(image).to(device)
 with torch.inference_mode():
  # This is the exact threshold=None branch of the frozen official model,
  # retaining sigmoid before official normalization for honest diagnostics.
  logits=model.forward_inspyre(x)['saliency'][-1]
  probability=torch.sigmoid(logits)
  lo,hi=probability.min(),probability.max()
  saliency=(probability-lo)/(hi-lo+1e-8)
  raw=F.interpolate(probability,(512,512),mode='bilinear',align_corners=True)[0,0]
  sal=F.interpolate(saliency,(512,512),mode='bilinear',align_corners=True)[0,0]
  raw=raw.cpu().numpy().astype(np.float32);sal=sal.cpu().numpy().astype(np.float32)
 if not np.isfinite(raw).all() or not np.isfinite(sal).all():raise ValueError('Nonfinite model output')
 return sal,raw,dict(seconds=time.perf_counter()-tick,model_forward_calls=1,device=device,raw_sigmoid_min=float(lo),raw_sigmoid_max=float(hi))
