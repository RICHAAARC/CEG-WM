"""Differentiable local primitives. No generation, private-state reader, or threshold selection."""
import hashlib
import math
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

CHANNELS=(-10,0,10)

def seed_for(key):
    return int(hashlib.sha256(str(key).encode()).hexdigest()[:15],16)

def crop(x,n):
    h,w=x.shape[-2:]; y=(h-n)//2; z=(w-n)//2
    return x[...,y:y+n,z:z+n]

def insert(x,patch):
    out=x.clone(); n=patch.shape[-1]; h,w=x.shape[-2:]
    out[...,(h-n)//2:(h+n)//2,(w-n)//2:(w+n)//2]=patch
    return out

def unit(x):
    return x/x.flatten(1).norm(dim=1).clamp_min(1e-12)[:,None,None,None]

def project(raw,host,cap=.012):
    """One total budget, including any host compensation. Ball, not a second carrier budget."""
    limit=host.float().flatten(1).norm(dim=1)*cap
    norm=raw.float().flatten(1).norm(dim=1).clamp_min(1e-12)
    return raw*(limit/norm).clamp(max=1)[:,None,None,None]

def budget_direction(direction,host,cap=.012):
    return unit(direction.float())*(host.float().flatten(1).norm(dim=1)*cap)[:,None,None,None]

def inject_rounded(host,delta,cap=.012):
    # Enforce actual stored-dtype perturbation, including rounding. No gradient suppression in projection.
    delta=project(delta,host,cap)
    for _ in range(6):
        marked=(host.float()+delta).to(host.dtype)
        actual=(marked.float()-host.float()).flatten(1).norm(dim=1)
        limit=host.float().flatten(1).norm(dim=1)*cap
        if bool((actual<=limit*(1+1e-6)).all()): return marked
        delta=delta*(limit/actual.clamp_min(1e-12)*.995).clamp(max=1)[:,None,None,None]
    raise ValueError('Actual-dtype local budget could not be enforced')

def rotate(x,angle,fill=0.):
    r=math.radians(float(angle)); c,s=math.cos(r),math.sin(r)
    matrix=x.new_tensor([[c,-s,0],[s,c,0]])[None].expand(x.shape[0],-1,-1)
    grid=F.affine_grid(matrix,x.shape,align_corners=False)
    return F.grid_sample(x-fill,grid,mode='bicubic',padding_mode='zeros',align_corners=False)+fill

def quantize_ste(x):
    x=x.clamp(0,1); q=(x*255).round()/255
    return x+(q-x).detach()

def to_image(x):
    a=(x.detach().float().cpu()[0].permute(1,2,0).clamp(0,1).numpy()*255).round().astype(np.uint8)
    return Image.fromarray(a)

def from_image(im,device='cpu'):
    return torch.from_numpy(np.asarray(im.convert('RGB')).copy()).permute(2,0,1)[None].float().to(device)/255

def analytic_carrier(key,angle,channels=16,n=24,waves=24,band=(.16,.32)):
    """Evaluate rotated coordinates directly; no pre-rotation interpolation. Radial compact support."""
    rng=np.random.default_rng(seed_for(key)); f=rng.uniform(*band,waves)
    theta=rng.uniform(0,2*np.pi,waves); phases=rng.uniform(0,2*np.pi,(channels,waves))
    amplitude=rng.choice([-1.,1.],(channels,waves))
    axis=np.arange(n)-(n-1)/2; y,x=np.meshgrid(axis,axis,indexing='ij')
    r=math.radians(angle); xx=np.cos(r)*x-np.sin(r)*y; yy=np.sin(r)*x+np.cos(r)*y
    radius=np.hypot(x,y)/(n/2-1)
    window=np.where(radius<1,.5*(1+np.cos(np.pi*np.minimum(radius,1))),0)
    phase=2*np.pi*(f[:,None,None]*np.cos(theta)[:,None,None]*xx+f[:,None,None]*np.sin(theta)[:,None,None]*yy)
    carrier=(amplitude[:,:,None,None]*np.cos(phase[None]+phases[:,:,None,None])).sum(1)*window
    return unit(torch.tensor(carrier[None],dtype=torch.float32))

class Correlation:
    def __init__(self,carriers,band=(.58,1.)):
        self.carriers=carriers.float()
        h,w=carriers.shape[-2:]
        fy=torch.fft.fftfreq(h,device=carriers.device)[:,None]
        fx=torch.fft.rfftfreq(w,device=carriers.device)[None,:]
        radius=torch.hypot(fy,fx)/math.hypot(.5,.5)
        self.mask=(radius>=band[0])&(radius<=band[1])
        self.template=self.feature(self.carriers)
    def feature(self,x):
        f=torch.fft.rfft2(x.float(),norm='ortho').real[...,self.mask].flatten(1)
        return F.normalize(f-f.mean(1,keepdim=True),dim=1,eps=1e-12)
    def __call__(self,x): return self.feature(x)@self.template.T

class Writer(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(19,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,16,3,padding=1))
    def forward(self,host,identity):
        one=F.one_hot(identity,3).float()[:,:,None,None].expand(-1,-1,*host.shape[-2:])
        scale=host.square().mean((1,2,3),keepdim=True).sqrt().clamp_min(1e-6)
        return self.net(torch.cat([host/scale,one],1))

class RGBReader(nn.Module):
    """Known central window; 3 upright identities plus background/non-upright. No xy search."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(6,24,5,stride=2,padding=2),nn.GELU(),
            nn.Conv2d(24,48,3,stride=2,padding=1),nn.GELU(),nn.Conv2d(48,64,3,stride=2,padding=1),nn.GELU(),
            nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Linear(64*16,4))
    def forward(self,rgb):
        patch=crop(rgb,192)
        low=F.avg_pool2d(patch,5,stride=1,padding=2)
        return self.net(torch.cat([patch-.5,(patch-low)*10],1))

def peak(points,label,tolerance=2):
    if not points:return [],False
    maximum=max(s for _,s in points); angles=[a for a,s in points if abs(s-maximum)<1e-10]
    return angles,all(abs(a-label)<=tolerance for a in angles)
