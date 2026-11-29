"""Three frozen image-only readers; weights depend on one observation, never a key."""
import math
import torch
from torch.nn import functional as F

READERS=("original","group_normalized","regularized_whitening")


class FeatureBank:
    def __init__(self,carriers,settings):
        # K,C,H,W public canonical carriers. No source image enters this constructor.
        self.settings=settings
        self.height,self.width=carriers.shape[-2:]
        fy=torch.fft.fftfreq(self.height,dtype=torch.float64)[:,None]
        fx=torch.fft.rfftfreq(self.width,dtype=torch.float64)[None,:]
        radius=torch.hypot(fy,fx)/math.hypot(.5,.5)
        limits=settings["ring_bounds"]
        self.mask=(radius>=limits[0])&(radius<=limits[-1])
        self.rings=[]
        selected=radius[self.mask]
        for i,(lo,hi) in enumerate(zip(limits[:-1],limits[1:])):
            ring=(selected>=lo)&((selected<=hi) if i==len(limits)-2 else (selected<hi))
            if int(ring.sum())<2: raise ValueError("Frequency ring has too few coefficients")
            self.rings.append(ring)
        spectrum=torch.fft.rfft2(carriers.float().cpu(),norm="ortho").real.double()
        self.templates=spectrum[...,self.mask]
        self.centered_templates=self.center_groups(self.templates)

    def center_groups(self,values):
        result=values.clone()
        for ring in self.rings:
            group=values[...,ring]
            result[...,ring]=group-group.mean(dim=-1,keepdim=True)
        return result

    def features(self,observation):
        if observation.ndim!=4 or observation.shape[0]!=1 or observation.shape[1]!=self.templates.shape[1] or tuple(observation.shape[-2:])!=(self.height,self.width):
            raise ValueError("Wrong image-derived patch shape")
        if not torch.isfinite(observation).all(): raise ValueError("Nonfinite observed patch")
        return torch.fft.rfft2(observation.float().cpu(),norm="ortho").real.double()[0,:,self.mask]

    def estimate_weights(self,x):
        """No templates or candidate keys are consulted here."""
        centered=self.center_groups(x)
        power=centered.square(); global_var=power.mean().clamp_min(1e-20)
        group_var=torch.empty_like(power)
        for ring in self.rings: group_var[:,ring]=power[:,ring].mean(dim=-1,keepdim=True)
        floor=self.settings["variance_floor_fraction"]*global_var
        def weights(variance):
            return torch.sqrt(global_var/variance.clamp_min(floor)).clamp(
                self.settings["weight_ratio_min"],self.settings["weight_ratio_max"])
        grouped=weights(group_var)
        grid=torch.zeros((x.shape[0],self.height,self.width//2+1),dtype=torch.float64)
        grid[:,self.mask]=power
        kernel=self.settings["smoothing_kernel"]
        support=self.mask.double()[None,None]
        smooth=F.avg_pool2d(grid[:,None],kernel,stride=1,padding=kernel//2)[:,0]
        count=F.avg_pool2d(support,kernel,stride=1,padding=kernel//2)[0,0]
        smooth=(smooth/count.clamp_min(1e-20))[:,self.mask]
        gamma=self.settings["group_shrink_to_global"]
        prior=(1-gamma)*group_var+gamma*global_var
        shrink=self.settings["diagonal_shrink_to_group"]
        diagonal=shrink*prior+(1-shrink)*smooth
        white=weights(diagonal)
        return centered,{"group_normalized":grouped,"regularized_whitening":white}

    @staticmethod
    def cosine(x,templates):
        flat=x.reshape(-1); matrix=templates.reshape(templates.shape[0],-1)
        denominator=flat.norm()*matrix.norm(dim=1)
        if (denominator<=0).any() or not torch.isfinite(denominator).all():
            raise ValueError("Degenerate correlation")
        return ((matrix@flat)/denominator).tolist()

    def score(self,observation):
        x=self.features(observation)
        scores={"original":self.cosine(x-x.mean(),self.templates-self.templates.mean(dim=(-2,-1),keepdim=True))}
        centered,weights=self.estimate_weights(x)
        diagnostics={}
        for name,w in weights.items():
            # Identical feature transform on observation and every template, shared across keys.
            scores[name]=self.cosine(centered*w,self.centered_templates*w[None])
            diagnostics[name]={"weight_min":float(w.min()),"weight_max":float(w.max()),
                "weight_mean":float(w.mean()),"common_to_all_keys":True}
        if not all(math.isfinite(v) for values in scores.values() for v in values): raise ValueError("Nonfinite scores")
        return scores,diagnostics
