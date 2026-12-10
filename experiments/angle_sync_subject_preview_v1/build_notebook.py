"""Standalone upload-free CPU-first subject/layout preview notebook."""
from pathlib import Path
import base64,hashlib,json,zlib
import nbformat as nbf
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_Subject_Mask_Layout_Preview_V1_Colab.ipynb'

def build():
 paths=[HERE/n for n in ('layout.py','model_asset.py','preview.py','asset_provenance.json')]
 paths+=sorted(p for p in (HERE/'inspyrenet_frozen').rglob('*') if p.is_file() and (p.suffix=='.py' or p.name=='LICENSE') and '__pycache__' not in p.parts)
 files={str(p.relative_to(HERE)):p.read_text(encoding='utf-8-sig') for p in paths}
 payload=base64.b64encode(zlib.compress(json.dumps(files).encode(),9)).decode()
 checks={name:hashlib.sha256(text.encode()).hexdigest() for name,text in files.items()}
 md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
 cells=[md('''# 保存RGB：InSPyReNet主体提取与标记布局预览
直接“全部运行”，无需上传代码。**默认CPU**，不使用正在运行21通道实验的代码目录或输出目录。
仅处理test03/test04已有无水印RGB。没有扩散生成、水印优化、写入、读取或裁剪模拟。
输出独立目录：`MyDrive/CEG-WM/angle-sync-subject-preview-v1/runs/`。
'''),code("from google.colab import drive\ndrive.mount('/content/drive')"),md('''## 本轮固定含义
- 复用旧CEG归档InSPyReNet-SwinB模型代码及同一base权重，SHA256固定为`0a6fe2a73ab0532d6d0b8d82849a9760a226df719e3063d09b4149ece6f80fcd`。优先已存在缓存；没有就从官方1.2.12发布下载同一文件并核验，不换模型、不退化为梯度代理。无需HF_TOKEN。
- RGB先双线性缩放到1024×1024，ImageNet均值/标准差；冻结float32模型。保存最终logit的sigmoid及官方逐图min-max归一化显著图，两者回采样到512。**灰度显著度不是校准概率，也不保证是完整语义主体**。
- 固定`相对显著度>=0.5`二值化。没有最高20%配额，没有Otsu/形态学调参，不删除小连通域，也不只保留最大连通域。所有图均待人工确认主体意义；近空、近全图、弱动态范围等单独标记。
- 保留零参考及九份内容的原位置/实际支持。候选标记沿用21通道构造：12×12 latent读取窗、外半径3.5/内半径2.5实际支持（32个非零latent格）。仅其中心在主体内不够：全部非零格覆盖的2048个RGB像素都必须在掩模内。
- 固定公开8px坐标网格，中心48至464。候选实际支持必须与参考/内容不重叠；96px读取窗在画幅内。读取窗可与其他窗重叠，另报支持到保护区域的像素中心距离。本阶段不改变保护区域来凑位置。
- 输出全部合法中心和一个确定性、互不重叠的贪心排布。**合法中心数不等于同时能放的标记数；贪心个数只是容量下界**。另报所有合法支持并集面积给出的上界。下界>=21才证明这次几何排布能放21个；上界<21说明固定网格下容量不足；其余标为尚未证明，不能误称绝对放不下。
- 公共网格ID能映射原坐标；本轮不分配C、不生成载波、不提供私有mask给检测器、不决定最终自适应码本。以后仍须解决从RGB盲读取实际坐标身份及竞争成本。
- “主体会保留”只是本阶段前提。**不模拟裁剪，不估计保留概率，不声称任意裁剪鲁棒性**。风景或无明确主体由预览人工确认，不静默扩背景或换中心框。
- 本次只用已有最终RGB做资产准备。真正采样内写入时，需从注入前latent的VAE预览提取并冻结选址；不能利用未来最终水印图决定先前位置。本次不证明预览与最终主体一致。
- 完成单图和中间浮点图会复用；显式失败保留，旧RGB只读。运行到预览报告后停止，不启动水印试验。
'''),code('''from pathlib import Path
import os,sys,json,subprocess,base64,zlib,hashlib
SOURCE=Path('/content/drive/MyDrive/CEG-WM/angle-sync-confirm-resume-v1/runs/11d258d9f4175b307e9f')
BASE=Path('/content/drive/MyDrive/CEG-WM/angle-sync-subject-preview-v1')
WORK=Path('/content/ceg_subject_preview_v1')
ENV=Path('/content/ceg_subject_preview_env_v1')
DEVICE='cpu'  # 默认不使用GPU；不影响正在运行的固定21通道实验
WEIGHT=None   # 可选已有同SHA权重路径；留空自动查缓存或下载官方同一资产
BASE.mkdir(parents=True,exist_ok=True);WORK.mkdir(parents=True,exist_ok=True)
'''),md('## 恢复冻结代码'),code('''FILES=json.loads(zlib.decompress(base64.b64decode('''+repr(payload)+''')))
CHECKS='''+repr(checks)+'''
for name,text in FILES.items():
    if hashlib.sha256(text.encode()).hexdigest()!=CHECKS[name]:raise RuntimeError('Embedded file mismatch: '+name)
    path=WORK/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8')
print('Frozen scripts and minimal model assets restored:',len(FILES),'files')
'''),md('## 独立依赖环境\n沿用Colab现有匹配的torch/torchvision，不安装扩散库，不更改其他Notebook环境。'),code('''import time
setup_started=time.perf_counter()
subprocess.run([sys.executable,'-m','venv','--system-site-packages','--without-pip',str(ENV)],check=True)
PYTHON=ENV/'bin/python'
PACKAGES=['timm==1.0.12','kornia==0.7.4','kornia-rs==0.1.7','opencv-python-headless==4.10.0.84',
          'scipy==1.13.1','Pillow==11.0.0','matplotlib==3.9.2','huggingface-hub==0.36.0','safetensors==0.7.0']
with (BASE/'setup.log').open('a') as log:
    subprocess.run([sys.executable,'-m','pip','--python',str(PYTHON),'install','--no-deps',*PACKAGES],stdout=log,stderr=subprocess.STDOUT,check=True)
probe="import torch,torchvision,timm,kornia,cv2,numpy,scipy,PIL,matplotlib; import importlib.metadata as m,json; print(json.dumps({x:m.version(x) for x in ['torch','torchvision','timm','kornia','opencv-python-headless','numpy','scipy','Pillow','matplotlib']}))"
versions=subprocess.check_output([str(PYTHON),'-c',probe],text=True)
(BASE/'environment.json').write_text(versions)
print('Environment:',versions)
print('Setup seconds:',round(time.perf_counter()-setup_started,1))
'''),md('## 两张已有RGB：主体提取与位置容量\n首次可能需要下载约400MB冻结权重；推理时间按CPU实测记录，不占用扩散模型。'),code('''command=[str(PYTHON),str(WORK/'preview.py'),'--source',str(SOURCE),'--base',str(BASE),'--device',DEVICE]
if WEIGHT:command+=['--weight',str(WEIGHT)]
env=os.environ.copy();env['PYTHONUNBUFFERED']='1'
with (BASE/'preview.log').open('a',buffering=1) as log:
    process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env)
    try:
        for line in process.stdout:print(line,end='',flush=True);log.write(line)
        if process.wait()!=0:raise RuntimeError('Preview stopped; inspect preview.log. No proxy fallback.')
    except BaseException:
        if process.poll() is None:process.terminate();process.wait()
        raise
'''),md('## 查看全部预览与容量\n绿色点是合法中心；青色区域是互不重叠排布示意；红色区域是固定参考/内容支持。'),code('''from IPython.display import display,Image as DisplayImage
import pandas as pd
RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
summary=json.loads((RUN/'summary.json').read_text())
print('结果目录：',RUN)
print(json.dumps(summary,ensure_ascii=False,indent=2))
display(pd.read_csv(RUN/'capacity.csv'))
for sid in ('test03','test04'):
    image=RUN/'images'/sid/'preview.png'
    if image.exists():display(DisplayImage(filename=str(image)))
    else:print(sid,'preview missing/failed; retained in denominator')
print('maps.npz: float32 relative saliency + raw sigmoid; subject_mask.png: fixed binary mask.')
print('candidate_positions.csv: every public-grid point and rejection reason; packing.csv: geometric lower-bound witness.')
print('本轮到此停止：没有裁剪模拟、水印生成、优化、写入或检测。主体意义与最终选址仍待确认。')
''')]
 nb=nbf.v4.new_notebook(cells=cells,metadata=dict(colab=dict(name=NAME),kernelspec=dict(name='python3',display_name='Python 3')))
 for i,cell in enumerate(nb.cells):
  cell.id=f'subject-preview-{i:02d}'
  if cell.cell_type=='code':compile(cell.source,f'cell{i}','exec')
 nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME);print(REPO/'notebooks'/NAME)

if __name__=='__main__':build()
