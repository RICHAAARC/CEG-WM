"""Read-only saved RGB saliency/layout preparation. User runs inference in Colab."""
import argparse,csv,hashlib,json,sys,time,traceback,uuid
from pathlib import Path
import numpy as np
from PIL import Image
import layout
import model_asset as model
HERE=Path(__file__).resolve().parent
SOURCES=('test03','test04')

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def atomic(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp.json')
 tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)
def csv_write(path,rows):
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
  for r in rows:w.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in r.items()})

def source_path(source,sid):return source/'ABC_spatial/images'/sid/'unmarked/image.png'

def initialize(args):
 source=args.source.resolve();base=args.base.resolve()
 if base.is_relative_to(source) or source.is_relative_to(base):raise ValueError('Independent output required')
 meta=read(source/'run.json');rows=[]
 for sid in SOURCES:
  p=source_path(source,sid)
  with Image.open(p) as im:
   if im.size!=(512,512):raise ValueError('Expected original512 RGB: '+sid)
  roster=next((x for x in meta.get('sources',[]) if x['id']==sid),{})
  rows.append(dict(id=sid,path=str(p),sha256=model.sha(p),prompt=roster.get('prompt','')))
 identity=dict(stage=layout.CONFIG['stage'],mode='ENGINEERING_ONLY_synthetic_map_fixture' if getattr(args,'engineering',False) else 'saved_RGB_InSPyReNet_subject_preview',config=layout.CONFIG,model=model.SPEC,device=args.device,
  inputs=rows,source_metadata_sha=model.sha(source/'run.json'),code={str(p.relative_to(HERE)):model.sha(p) for p in HERE.rglob('*.py') if '__pycache__' not in p.parts})
 root=base/'runs'/digest(identity)[:20];root.mkdir(parents=True,exist_ok=True)
 if (root/'run.json').exists() and read(root/'run.json')!=identity:raise ValueError('Run identity changed')
 atomic(root/'run.json',identity);atomic(base/'latest_run.json',dict(root=str(root)))
 return root,rows

def render(rgb,saliency,result,dest,sid):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 mask=result['mask'];base=np.asarray(rgb).copy();overlay=base.astype(np.float32)
 overlay[mask]=overlay[mask]*.65+np.array([20,220,80])*.35
 boundary=mask^layout.ndi.binary_erosion(mask);overlay[boundary]=[255,220,0]
 Image.fromarray(np.uint8(overlay)).save(dest/'overlay.png')
 Image.fromarray(np.uint8(mask)*255).save(dest/'subject_mask.png')
 Image.fromarray(np.uint16(np.clip(saliency,0,1)*65535)).save(dest/'saliency16.png')
 rgb.save(dest/'original.png')
 fig,axes=plt.subplots(2,3,figsize=(16,11));ax=axes.ravel();stats=result['stats']
 ax[0].imshow(rgb);ax[0].set_title(sid+' / original saved RGB')
 ax[1].imshow(saliency,cmap='gray',vmin=0,vmax=1);ax[1].set_title('Relative saliency, not calibrated probability')
 ax[2].imshow(mask,cmap='gray',vmin=0,vmax=1);ax[2].set_title('Fixed0.5 mask / all components retained')
 ax[3].imshow(np.uint8(overlay));ax[3].set_title('Subject overlay and contour / human review pending')
 for index in (4,5):
  ax[index].imshow(rgb);protected=layout.pixels(result['protected']);rgba=np.zeros((512,512,4));rgba[protected]=[1.,0.,0.,.35];ax[index].imshow(rgba)
 legal=[x for x in result['candidates'] if x['legal']]
 if legal:ax[4].scatter([x['x'] for x in legal],[x['y'] for x in legal],s=5,c='#00ff77')
 ax[4].set_title(f"Legal public-grid centers: {len(legal)} / red=protected supports")
 packing=np.zeros((64,64),bool)
 for point in result['selected']:packing|=layout.support_cells((point['x'],point['y']))
 rgba=np.zeros((512,512,4));rgba[layout.pixels(packing)]=[0.,.8,1.,.65];ax[5].imshow(rgba)
 for i,p in enumerate(result['selected']):ax[5].text(p['x'],p['y'],str(i+1),fontsize=6,ha='center',va='center',color='black')
 ax[5].set_title(f"Packing lower bound={stats['greedy_packing_lower_bound']}; area upper bound={stats['area_upper_bound']}\nIllustration only; no C assignment or writing")
 for axis in ax:
  axis.set_xlim(0,512);axis.set_ylim(512,0);axis.set_axis_off();axis.title.set_fontsize(10)
 fig.suptitle(f"{sid} | {stats['capacity_status']} | subject meaning requires review",fontsize=13)
 fig.tight_layout(rect=(0,0,1,.95),h_pad=3.0);fig.savefig(dest/'preview.png',dpi=125);plt.close(fig)
 # Standalone candidate/packing figures at full resolution.
 for name,points in [('candidate_positions',legal),('packing',result['selected'])]:
  fig,axis=plt.subplots(figsize=(8,8));axis.imshow(rgb)
  if name=='candidate_positions' and points:axis.scatter([p['x'] for p in points],[p['y'] for p in points],s=8,c='#00ff77')
  else:
   for i,p in enumerate(points):
    mask=layout.pixels(layout.support_cells((p['x'],p['y'])));layer=np.zeros((512,512,4));layer[mask]=[0.,.8,1.,.55];axis.imshow(layer)
    axis.text(p['x'],p['y'],str(i+1),ha='center',fontsize=8)
  axis.set_axis_off();axis.set_title(name+' / no watermark written');fig.tight_layout();fig.savefig(dest/(name+'.png'),dpi=125);plt.close(fig)

def report(root,inputs):
 rows=[]
 for inp in inputs:
  p=root/'images'/inp['id']/'result.json';row=read(p) if p.exists() else dict(id=inp['id'],status='missing')
  rows.append(dict(id=inp['id'],status=row['status'],**row.get('stats',{}),error=row.get('error')))
 csv_write(root/'capacity.csv',rows)
 unchanged=all(model.sha(Path(x['path']))==x['sha256'] for x in inputs)
 summary=dict(stage=layout.CONFIG['stage'],mode=read(root/'run.json')['mode'],planned_images=len(inputs),completed_images=sum(x['status']=='completed' for x in rows),
  status='completed_preview_pending_review' if all(x['status']=='completed' for x in rows) and unchanged else 'incomplete_or_failed',
  source_unchanged=unchanged,capacity=rows,semantic_review='pending for every image; numeric flags do not establish subject meaning',
  diffusion_generated_images=0,watermark_writes=0,optimization_updates=0,crop_simulations=0,
  detector_or_payload_reads=0,automatic_expansion=False,
  scope='saved final-RGB preparation; no claim that injection-time preview mask matches final subject')
 atomic(root/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2));return summary

def run(args,model_factory=None,inference=None):
 if (model_factory is not None or inference is not None) and not getattr(args,'engineering',False):raise ValueError('Fixture injection requires explicit engineering mode')
 root,inputs=initialize(args);todo=[x for x in inputs if not(root/'images'/x['id']/'result.json').exists()]
 # Complete/failed units remain; a disconnected map can be reused before layout.
 need_model=any(not(root/'images'/x['id']/'maps.npz').exists() for x in todo)
 loaded=None
 if need_model:
  if model_factory is None:
   weight,asset=model.ensure_weight(args.base,args.weight);atomic(root/'weight_resolution.json',asset)
   tick=time.perf_counter();loaded=model.load_model(weight,args.device)
   load_record=dict(seconds=time.perf_counter()-tick,weight_sha256=model.WEIGHT_SHA256,device=args.device,training=False)
   atomic(root/'model_load.json',load_record)
   with (root/'model_load_history.jsonl').open('a') as f:f.write(json.dumps(load_record)+'\n')
  else:loaded=model_factory()
 for inp in todo:
  dest=root/'images'/inp['id'];dest.mkdir(parents=True,exist_ok=True);tick=time.perf_counter()
  try:
   if model.sha(Path(inp['path']))!=inp['sha256']:raise ValueError('Source changed')
   with Image.open(inp['path']) as image:rgb=image.convert('RGB')
   mp=dest/'maps.npz'
   if mp.exists():
    archive=np.load(mp);saliency=archive['saliency'];raw=archive['sigmoid'];cost=read(dest/'inference.json')
   else:
    saliency,raw,cost=(inference or model.infer)(loaded,rgb,args.device)
    atomic(dest/'inference.json',cost)
    with (dest/'inference_attempts.jsonl').open('a') as f:f.write(json.dumps(cost)+'\n')
    temporary=dest/'maps.tmp.npz';np.savez_compressed(temporary,saliency=saliency,sigmoid=raw);temporary.replace(mp)
   result=layout.analyze(saliency,raw);render(rgb,saliency,result,dest,inp['id'])
   csv_write(dest/'candidate_positions.csv',result['candidates']);csv_write(dest/'packing.csv',result['selected']);atomic(dest/'components.json',result['components'])
   atomic(dest/'result.json',dict(id=inp['id'],status='completed',input_sha256=inp['sha256'],map_sha256=model.sha(mp),stats=result['stats'],
    seconds=time.perf_counter()-tick,inference=cost,review='subject meaning and all visual panels pending user review'))
   print('Preview completed',inp['id'],result['stats']['capacity_status'],flush=True)
  except Exception as e:
   atomic(dest/'result.json',dict(id=inp['id'],status='failed',error=str(e),seconds=time.perf_counter()-tick));traceback.print_exc()
 summary=report(root,inputs);return root,summary

def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--base',type=Path,required=True)
 p.add_argument('--weight',default=None);p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
 args=p.parse_args()
 import torch
 torch.set_num_threads(4)
 if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('Requested CUDA unavailable; no silent fallback')
 run(args)

if __name__=='__main__':main()
