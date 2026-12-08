"""Build a standalone standard-library report repair; never import model workers."""
import ast
from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_TwoCopy_Crop_ReportRepair_V1_Colab.ipynb'

HEADER='''"""Report-only repair. No torch, diffusers, optimization, generation or model calls."""
import argparse,csv,hashlib,json,time
from pathlib import Path
from types import SimpleNamespace

EXPECTED_RUN='78c0152c79123390fae2'
REPAIR_NAME='report_repair_v1'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def atomic_json(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(p)
def write_csv(p,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row));tmp=p.with_suffix('.csv.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
    tmp.replace(p)
def cases():
    return [{'source':sid,'arm':arm,'attack':attack,'case_id':sid+'/'+arm+'/'+attack['name']} for sid in c.CONFIG['sources'] for arm in c.CONFIG['arms'] for attack in c.CASES]
def records(source):
    out=[]
    for case in cases():
        p=source/'readout'/case['case_id']/'result.json'
        row=read(p) if p.exists() else {**case,'status':'missing'}
        if row['case_id']!=case['case_id']:raise ValueError('Case identity mismatch')
        out.append(row)
    return out
def snapshot(source,output):
    return {str(p.relative_to(source)):sha(p) for p in sorted(source.rglob('*')) if p.is_file() and not p.is_relative_to(output)}
def unchanged(source):return snapshot(source,OUTPUT)==PROTECTED
a=SimpleNamespace(read=read,atomic_json=atomic_json)
base=SimpleNamespace(write_csv=write_csv)
'''

FOOTER='''
def main():
    global c,OUTPUT,PROTECTED
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True)
    args=parser.parse_args();source=args.source.resolve()
    if source.name!=EXPECTED_RUN:raise ValueError('Unexpected run; do not repair a different experiment')
    original=read(source/'run.json');cfg=original['config']
    if original['stage']!='two_copy_content_crop_closure_v1' or original['mode']!='sd35_real':raise ValueError('Wrong stage/mode')
    if cfg['sources']!=['test03','test04'] or cfg['arms']!=['single','dual','no_content','unmarked']:raise ValueError('Frozen roster mismatch')
    c=SimpleNamespace(CONFIG=cfg,CASES=cfg['cases'],THRESHOLD=cfg['content_threshold'])
    OUTPUT=source/REPAIR_NAME
    if OUTPUT.is_symlink() or not OUTPUT.resolve().is_relative_to(source):raise ValueError('Unsafe repair directory')
    tick=time.perf_counter();PROTECTED=snapshot(source,OUTPUT)
    identity={'source_run':str(source),'source_run_sha256':sha(source/'run.json'),'repair_code_sha256':sha(__file__)}
    OUTPUT.mkdir(exist_ok=True)
    if (OUTPUT/'repair_identity.json').exists() and read(OUTPUT/'repair_identity.json')!=identity:raise ValueError('Repair identity changed; use a separate repair version')
    if (OUTPUT/'source_snapshot_before.json').exists() and read(OUTPUT/'source_snapshot_before.json')!=PROTECTED:raise ValueError('Saved source changed since repair')
    atomic_json(OUTPUT/'repair_identity.json',identity);atomic_json(OUTPUT/'source_snapshot_before.json',PROTECTED)
    if (OUTPUT/'summary.json').exists() and read(OUTPUT/'summary.json').get('report_repair',{}).get('status')=='completed':
        print('Existing complete repair reused:',OUTPUT);return
    missing=[]
    for case in cases():
        p=source/'readout'/case['case_id']/'result.json'
        if not p.exists():missing.append(str(p))
    for sid in cfg['sources']:
        for arm in ('single','dual','no_content'):
            p=source/'images'/sid/arm/'image.png';meta=p.with_name('complete.json')
            if not p.exists() or not meta.exists():missing.append(str(p));continue
            if sha(p)!=read(meta)['image_sha256']:raise ValueError('Image checksum mismatch: '+str(p))
            cost=source/'optimization'/sid/arm/'cost.json'
            if not cost.exists():missing.append(str(cost));continue
            v=read(cost)
            if v['committed']!=16 or v['reserved']!=16:raise ValueError('Unexpected writer ledger')
    if missing:
        atomic_json(OUTPUT/'missing_inputs.json',missing)
        raise ValueError('Missing saved inputs; no generation or optimization attempted')
    report(OUTPUT,args)
    if not unchanged(source):raise ValueError('Protected source files changed during report repair')
    summary=read(OUTPUT/'summary.json')
    summary['report_repair']={'stage':'two_copy_crop_report_only_repair_v1','status':'completed',**identity,
       'original_run_identity_unchanged':True,'scientific_inputs_unchanged':True,'protected_files':len(PROTECTED),
       'newly_generated_images':0,'optimization_updates':0,'model_calls':0,'loaded_models':[],
       'fix':'merge selected geometry once; then serialize true_visible/predicted_visible consistently',
       'source_integrity_scope':'all saved files under source run; external source cache is not reloaded',
       'seconds':time.perf_counter()-tick}
    atomic_json(OUTPUT/'summary.json',summary)
    print('修复结果目录：',OUTPUT);print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
'''

def build():
 source=(HERE/'run_copies.py').read_text();node=next(x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef) and x.name=='report')
 report=ast.get_source_segment(source,node).replace('rr=records(root);','input_root=args.source;rr=records(input_root);')
 report=report.replace("p=root/'optimization'","p=input_root/'optimization'").replace("p=root/'images'","p=input_root/'images'").replace('unchanged(root)','unchanged(input_root)')
 script=HEADER+'\n'+report+'\n'+FOOTER
 compile(script,'report_repair.py','exec');(HERE/'report_repair.py').write_text(script,encoding='utf-8')
 cells=[nbf.v4.new_markdown_cell('''# 双副本裁剪：仅修复报告
原运行 `78c0152c79123390fae2` 已保存6张图和32个读取条件；原汇总在选中姿态的`true_visible`重复参数处报错。
**无需GPU，无需HF_TOKEN，不安装模型。** 直接Run all挂载原Drive，只读取已保存结果，输出到原运行下独立的`report_repair_v1/`。
不重新生成、不优化、不读取私有潜变量、不调用VAE、不修改旧run身份、阈值或接受决定。
'''),nbf.v4.new_code_cell("from google.colab import drive\ndrive.mount('/content/drive')"),
 nbf.v4.new_code_cell("from pathlib import Path\nimport json,sys,subprocess\nSOURCE=Path('/content/drive/MyDrive/CEG-WM/angle-sync-two-copy-crop-v1/runs/78c0152c79123390fae2')\nWORKER=Path('/content/two_copy_report_repair_v1.py')\nWORKER.write_text("+repr(script)+",encoding='utf-8')\n"),
 nbf.v4.new_code_cell("subprocess.run([sys.executable,str(WORKER),'--source',str(SOURCE)],check=True)"),
 nbf.v4.new_code_cell('''from IPython.display import display,Image as DisplayImage
import pandas as pd
REPORT=SOURCE/'report_repair_v1'
print('修复结果目录：',REPORT)
print(json.dumps(json.loads((REPORT/'summary.json').read_text()),ensure_ascii=False,indent=2))
table=pd.read_csv(REPORT/'comparison.csv')
display(table[(table['key']=='main')&(table['arm']==table['mode'])])
display(table[(table['key']=='wrong')|table['arm'].isin(['no_content','unmarked'])])
display(DisplayImage(filename=str(REPORT/'comparison.png')))
print('全部128条件及交叉模式见paired_readout.csv；384路径见content_paths.csv；逐副本分数见copy_readout.csv。')
print('仅修复报告；旧结果未改，未运行任何模型。画质仍需单独检查。')
'''),nbf.v4.new_markdown_cell('## 六张已保存图像复核\n以下只显示已有图像和局部裁切，不生成新图，不自动判画质通过。'),
 nbf.v4.new_code_cell('''from PIL import Image
for sid in ('test03','test04'):
    for arm in ('single','dual','no_content'):
        with Image.open(SOURCE/'images'/sid/arm/'image.png') as im:im=im.convert('RGB')
        print(sid,arm,'quality review pending');display(im)
        panel=Image.new('RGB',(960,192))
        for i,(x,y) in enumerate(((128,128),(384,128),(256,256),(96,416),(416,416))):panel.paste(im.crop((x-96,y-96,x+96,y+96)),(i*192,0))
        print('marker0 / marker1 / reference / copy1 / copy2; original pixels');display(panel)
''')]
 nb=nbf.v4.new_notebook(cells=cells,metadata={'colab':{'name':NAME},'kernelspec':{'name':'python3','display_name':'Python 3'},'language_info':{'name':'python'}})
 for i,cell in enumerate(nb.cells):
  cell.id=f'copy-report-repair-{i:02d}'
  if cell.cell_type=='code':compile(cell.source,f'cell{i}','exec')
 nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME);print(REPO/'notebooks'/NAME)
if __name__=='__main__':build()
