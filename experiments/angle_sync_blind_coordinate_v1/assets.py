"""Frozen public codebook; no source assignment or embedding record."""
import torch
from common import core,j
import geometry as geo

MASTER='blind-coordinate-v1-main'
WRONG_MASTER='blind-coordinate-v1-independent-wrong-master'


class Assets:
    def __init__(self,device,variant,master=MASTER,training=False):
        if variant not in ('ABC','AB_reference'):raise ValueError(variant)
        self.device,self.variant,self.master=device,variant,master
        self.identities=[{'site':i,'channel':c} for i in range(2) for c in ((-10,10) if variant=='ABC' else (0,))]
        self.keys=[f'{master}:site:{x["site"]}:channel:{x["channel"]}' for x in self.identities]
        self.origin_key=f'{master}:origin';self.content_key=f'{master}:content'
        namespace='TRAIN' if training else 'EVAL';n=8 if training else 32
        self.marker_bank=self.bank(self.keys+[f'{master}:{namespace}:marker-wrong:{i}' for i in range(n)])
        self.reference_bank=self.bank([self.origin_key]+[f'{master}:{namespace}:reference-wrong:{i}' for i in range(n)])
        self.content_bank=self.bank([self.content_key]+[f'{master}:{namespace}:content-wrong:{i}' for i in range(n)])
        self.scan_angles=(-20,-10,0,10,20) if variant=='ABC' else (-10,0,10)
        self.angle_bounds=(-12.,12.)

    def carrier(self,key):
        return core.unit(j.carrier(key,self.device)*geo.support(self.device))

    def bank(self,keys):return core.Correlation(torch.cat([self.carrier(key) for key in keys]))

    def identity_index(self,site,channel):
        return self.identities.index({'site':site,'channel':channel if self.variant=='ABC' else 0})

    def scores(self,field,point,bank):return bank(geo.patch(field,point))[0]


def information(scores,index=0):
    values=scores.detach().cpu().tolist()
    others=[v for i,v in enumerate(values) if i!=index]
    return {'scores':values,'rank':1+sum(v>=values[index] for v in others),
            'margin':values[index]-max(others),'pass':values[index]>max(others)}
