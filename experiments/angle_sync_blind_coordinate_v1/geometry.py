"""Pixel-edge coordinates, fixed scale, rigid image transforms and union budgets."""
import math
import torch
from torch.nn import functional as F

ORIGIN = (256., 256.)
SITES = ((128., 128.), (384., 128.))


def rotation(angle, device='cpu', dtype=torch.float32):
    r=math.radians(float(angle));c,s=math.cos(r),math.sin(r)
    # Positive angles rotate counterclockwise in image coordinates (y points down).
    return torch.tensor([[c,s],[-s,c]],device=device,dtype=dtype)


def move(point, angle, translation=(0.,0.), origin=ORIGIN):
    p=torch.as_tensor(point,dtype=torch.float64);o=torch.as_tensor(origin,dtype=torch.float64)
    return (rotation(angle,dtype=torch.float64)@(p-o)+o+torch.as_tensor(translation,dtype=torch.float64)).tolist()


def sample(rgb, points, fill=128/255):
    h,w=rgb.shape[-2:]
    grid=torch.stack((2*points[...,0]/w-1,2*points[...,1]/h-1),-1)[None]
    return F.grid_sample(rgb-fill,grid,mode='bicubic',padding_mode='zeros',align_corners=False)+fill


def grid(height,width,device):
    y,x=torch.meshgrid(torch.arange(height,device=device)+.5,torch.arange(width,device=device)+.5,indexing='ij')
    return torch.stack((x,y),-1)


def rectify(rgb, angle, translation):
    """Canonical output -> observed sampling. No true pose needed by this function."""
    points=grid(512,512,rgb.device);origin=points.new_tensor(ORIGIN)
    mapped=(points-origin)@rotation(angle,rgb.device).T+origin+points.new_tensor(translation)
    return sample(rgb,mapped)


def attack(rgb,angle,crop):
    """Evaluation/training only; rotate original canvas then crop without resizing."""
    rotated=rotate_canvas(rgb,angle)
    left,top,right,bottom=crop
    return rotated[...,top:bottom,left:right]


def rotate_canvas(rgb,angle):
    """Isotropic pixel rotation, including rectangular cropped observations."""
    h,w=rgb.shape[-2:];points=grid(h,w,rgb.device);origin=points.new_tensor((w/2,h/2))
    return sample(rgb,(points-origin)@rotation(-angle,rgb.device).T+origin)


def translation_from_anchor(observed, original, angle):
    mapped=move(original,angle)
    return [observed[i]-mapped[i] for i in range(2)]


def shift_translation(t, angle, dx, dy):
    delta=rotation(angle,dtype=torch.float64)@torch.tensor([dx,dy],dtype=torch.float64)
    return [t[i]+float(delta[i]) for i in range(2)]


def patch(latent,point,n=24):
    # Public positions and scanner centers are pixel-edge coordinates on the 8x VAE grid.
    x,y=(int(round(v/8)) for v in point);half=n//2
    result=latent[...,y-half:y+half,x-half:x+half]
    if result.shape[-2:]!=(n,n):raise ValueError('Patch outside encoded field')
    return result


def insert(field,value,point):
    x,y=(int(round(v/8)) for v in point);half=value.shape[-1]//2
    out=field.clone();out[...,y-half:y+half,x-half:x+half]+=value
    return out


def support(device='cpu'):
    y,x=torch.meshgrid(torch.arange(24,device=device)-11.5,torch.arange(24,device=device)-11.5,indexing='ij')
    r=torch.hypot(x,y)
    return ((10.5-r)/1.5).clamp(0,1)[None,None]


def union_mask(host,site):
    mask=torch.zeros_like(host[:,:1],dtype=torch.bool)
    for point in (site,ORIGIN):
        x,y=(int(v/8) for v in point);mask[...,y-12:y+12,x-12:x+12]=True
    return mask


def mixtures(host,units,site,cap=.048):
    """One norm over the union of two 24x24 windows; overlap counted once."""
    fields=[insert(torch.zeros_like(host,dtype=torch.float32),u,point) for u,point in zip(units,(site,ORIGIN,ORIGIN))]
    mask=union_mask(host,site);denominator=(host.float()*mask).norm()
    limit=denominator*cap
    raw={'marker_only':fields[0],'reference_only':fields[1],'content_only':fields[2],'combined':sum(fields)}
    alpha=limit/raw['combined'].norm().clamp_min(1e-12)
    for _ in range(10):
        values={k:(host.float()+alpha*v).to(host.dtype) for k,v in raw.items()}
        actual={k:(v.float()-host.float()).norm() for k,v in values.items()}
        largest=max(float(v) for v in actual.values())
        if largest<=float(limit)*(1+1e-6):
            return values,{'union_pixels':int(mask.sum()),'host_union_norm':float(denominator),
                'relative_l2':{k:float(v/denominator) for k,v in actual.items()},'common_scale':float(alpha),
                'global_relative_l2':{k:float(v/host.float().norm()) for k,v in actual.items()}}
        alpha=alpha*min(1.,float(limit)/largest*.995)
    raise ValueError('Cannot enforce total stored-dtype union budget')
