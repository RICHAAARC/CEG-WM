"""Mask-only public-grid feasibility. No model, detector, watermark writer or crop."""
import numpy as np
from scipy import ndimage as ndi

COPY_POINTS=((64,64),(256,64),(448,64),(64,256),(320,320),(448,256),(64,448),(256,448),(448,448))
OLD_MARKERS=((128,128),(384,128))
ORIGIN=(256,256)
SIDE=512
def radial(n,outer,inner):
 y,x=np.mgrid[:n,:n]-(n-1)/2
 return np.clip((outer-np.hypot(x,y))/(outer-inner),0,1).astype(np.float32)

def insert(field,value,point):
 x,y=(int(v//8) for v in point);n=value.shape[0];half=n//2
 out=field.copy();out[y-half:y+half,x-half:x+half]+=value
 return out

def frozen_supports():
 # Exact nonzero support formulas from frozen nine_method/content_mask.
 mask24=radial(24,10.5,9.);blocked=np.zeros((64,64),np.float32)
 for point in (*OLD_MARKERS,ORIGIN):blocked=insert(blocked,(mask24>0).astype(np.float32),point)
 result={'reference':insert(np.zeros_like(blocked),(mask24>0).astype(np.float32),ORIGIN)>0}
 for i,point in enumerate(COPY_POINTS,1):
  x,y=(v//8 for v in point);local=radial(16,6.5,4.5)*(blocked[y-8:y+8,x-8:x+8]==0)
  result['content'+str(i)]=insert(np.zeros_like(blocked),(local>0).astype(np.float32),point)>0
 return result

def pixels(cells):return np.repeat(np.repeat(cells,8,axis=0),8,axis=1)
