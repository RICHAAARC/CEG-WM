"""Build the self-contained, bounded Stage-1 Colab delivery."""
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile
import nbformat as nbf


def build():
    root=Path(__file__).resolve().parent
    names=('geometry.py','g2a_reader.py','g2a_config.json','vq_readback.py',
           'soft_group_read.py','soft_read_config.json','SOFT_READ_STAGE1.txt')
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            info=zipfile.ZipInfo(name,date_time=(2026,11,28,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            archive.writestr(info,(root/name).read_bytes())
    payload=buffer.getvalue();sha=hashlib.sha256(payload).hexdigest()
    encoded=base64.b64encode(payload).decode()
    nb=nbf.v4.new_notebook(metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
        language_info=dict(name='python'),accelerator='GPU',colab=dict(name='GDS_v2_1_Soft_Group_Read_Stage1.ipynb')))
    nb.cells=[nbf.v4.new_markdown_cell('''# GDS：冻结 VQ 软组读取 · 第一阶段

选择 **GPU runtime**，然后 **全部运行**。可用新的 Colab 环境；只从 Drive 读取已有原件，不依赖旧 `/content`。

比较 A 最近 Token 硬组、B 完整码本聚合后硬组、C 完整16组权重。保持图像、VQ、分组、地址图和几何评分不变。**不训练、不生成、不做攻击，最多48次冻结编码，每图一次。** 任务含模型加载限30分钟，环境安装另计。

旧结果没有保存完整特征/距离，因此本次补一次编码，并保存特征与读出场。全部48张图均为开发诊断，不是新的独立确认。归一化距离权重不等于经过校准的后验概率。

本 notebook 只完成第一阶段。结果有利后另行审查完整 clean 搜索，不自动运行后续搜索、新源或攻击。''')]
    nb.cells.append(nbf.v4.new_markdown_cell('''### 1. 挂载 Drive、检查原件与环境

需要原 G1 的48张图与 Token 轨迹，以及上一轮冻结 VQ 回读的完整输出目录。只有 `review.zip` 不能代替原目录。不会覆盖既有输出；失败请回传日志，不删除记录反复尝试。保留当前 Colab torch/CUDA，只安装固定版本的加载依赖。'''))
    nb.cells.append(nbf.v4.new_code_cell('''from pathlib import Path
import os, sys, json, subprocess, base64, hashlib, io, zipfile
from google.colab import drive
drive.mount('/content/drive')
import torch
assert torch.cuda.is_available(), '请切换到 GPU runtime。'
base=Path('/content/drive/MyDrive/CEG-WM/gds-v21')
source_dir=base/'runs/g1-v21-20261128-8sources-48attempts'
reference_dir=base/'runs/vq-readback-existing-g1-v1'
output_dir=base/'runs/soft-group-read-existing-g1-v1'
assert not output_dir.exists(), f'输出已存在：{output_dir}；请回传记录，不覆盖重跑。'
for folder,names in [(source_dir,['report.json']),
                     (reference_dir,['report.json','input_hashes.json','clean_geometry.csv'])]:
    for name in names: assert (folder/name).is_file(), f'缺少 Drive 原件：{folder/name}'
log_dir=base/'delivery-logs';log_dir.mkdir(parents=True,exist_ok=True)
os.environ['HF_HOME']='/content/drive/MyDrive/CEG-WM/discrete-pair-v1/model-cache'
os.environ['PYTHONUNBUFFERED']='1';os.environ['MPLBACKEND']='Agg'
print('GPU:',torch.cuda.get_device_name(0),'| torch:',torch.__version__)
print('原件:',source_dir,reference_dir)
print('输出:',output_dir)

def run_logged(command,name):
    path=log_dir/(name+'.log')
    print('Running:',name,'| log:',path,flush=True)
    with path.open('x') as log:
        proc=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,bufsize=1,env=os.environ.copy())
        try:
            for line in proc.stdout:
                print(line,end='',flush=True);log.write(line);log.flush()
            code=proc.wait()
        except BaseException:
            proc.send_signal(2)
            try:proc.wait(timeout=15)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
            raise
    if code:raise RuntimeError(f'已停止，不补跑。回传日志：{path}')
    return path

run_logged([sys.executable,'-m','pip','install','--quiet','diffusers==0.39.0',
            'transformers==4.57.6','accelerate','safetensors'],'soft-group-v1-setup')
'''))
    nb.cells.append(nbf.v4.new_markdown_cell('''### 2. 固定程序与有限温度规则

只在原开发源 **g1-003、g1-006 的 N/B0，共4张图**上选择全局温度。
距离尺度为这4张图最近与次近码字距离差的中位数；温度倍率固定 `{0.25, 0.5, 1, 2, 4}`。
选择依据是原实际组标签的预测对数损失，先按源聚合；几何评分、理想地址和已知失败图不参与选择。不追加温度，不逐图调参。

完整4096个候选均参与聚合。B/C的分类预测相同，只有C保留非最高组权重用于几何评分。原 Token 仅用于离线校准/评价，盲读取本身不持原 Token。'''))
    nb.cells.append(nbf.v4.new_code_cell(f'''payload=base64.b64decode('{encoded}')
assert hashlib.sha256(payload).hexdigest()=='{sha}'
task_dir=Path('/content/soft-group-tools-{sha[:12]}');task_dir.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    for member in archive.infolist():
        assert Path(member.filename).name==member.filename
        (task_dir/member.filename).write_bytes(archive.read(member))
print((task_dir/'SOFT_READ_STAGE1.txt').read_text())
'''))
    nb.cells.append(nbf.v4.new_markdown_cell('''### 3. 运行一次，逐图持久保存

先检查原件与模型/代码哈希；4张校准图各编码一次，冻结温度，再编码其余44张。A/B/C共享同一份距离。

新A索引必须与上次原生回读逐项一致；不一致、文件缺失、权重不完整、OOM、超时均停止，不自动重试。48个名额保留失败与未运行状态。输出保存特征、全组权重、指标、混淆、原8个clean竞争对和日志。

读取导致的排序反转是否减少、旧正确图是否新失败，是几何检查重点。不能直接把软化后间隔绝对值变化当作增益。'''))
    nb.cells.append(nbf.v4.new_code_cell('''run_logged([sys.executable,str(task_dir/'soft_group_read.py'),
            '--source',str(source_dir),'--reference',str(reference_dir),
            '--output',str(output_dir)],'soft-group-v1-run')
report=json.loads((output_dir/'report.json').read_text())
keys=['status','completed_units','encoder_forwards','decoder_forwards','training_steps',
      'new_generations','attacks','wall_seconds','original_files_unchanged','decision']
print(json.dumps({k:report.get(k) for k in keys},ensure_ascii=False,indent=2))
'''))
    nb.cells.append(nbf.v4.new_markdown_cell('''### 4. 读取误差与固定温度

显示所有源/臂的A/B/C分类指标。B与C的accuracy/BA相同是设计结果；C的对数损失用于描述软权重。原train/dev/heldout名称仅保留追溯，全部旧源均已反复查看。
'''))
    nb.cells.append(nbf.v4.new_code_cell('''import pandas as pd
from IPython.display import display, Image as DisplayImage
selection=json.loads((output_dir/'frozen_readout.json').read_text())
print('固定全局尺度与温度:',selection['scale'],selection['temperature'])
display(pd.DataFrame(selection['candidate_losses']))
classification=pd.read_csv(output_dir/'classification.csv')
with pd.option_context('display.max_rows',160):
    display(classification[['unit','method','accuracy','balanced_accuracy','group_log_loss']])
display(DisplayImage(filename=str(output_dir/'calibration.png')))
display(DisplayImage(filename=str(output_dir/'P_classification.png')))
'''))
    nb.cells.append(nbf.v4.new_markdown_cell('''### 5. 几何排序与停止规则

`ideal`是实际生成Token的组场，不是完美地址模板。本轮仍只检查原8个clean竞争对，不是完整盲搜索。

进入第二阶段的初步审查条件：6个非校准P源中，C比A减少读取造成的竞争反转，并增加全部8对都为正的源数；8个P源及其他同步臂不得丢失原A全部为正的图。零间隔按未解决处理。N不作为水印阳性或FPR证据。

这是开发阶段有限停止规则，不是论文录用/效果量门槛。即使满足也只回传审查，不自动进入后续实验。若只有分类改善、几何无改善，则停止这轮修正，不扩温度找通过者。'''))
    nb.cells.append(nbf.v4.new_code_cell('''outcomes=pd.read_csv(output_dir/'image_outcomes.csv')
with pd.option_context('display.max_rows',60):
    display(outcomes[['unit','ideal','A','B','C','A_pass','C_pass']])
review=json.loads((output_dir/'stage2_review_rule.json').read_text())
print(json.dumps(review,ensure_ascii=False,indent=2))
print('回传压缩包（Drive 持久保存）：',str(output_dir)+'_review.zip')
print('特征与公开码本另存于输出目录，不包含在 review.zip；后续复用，不需要重新编码。')
print('到此停止。没有运行完整搜索、训练、新生成或攻击。')
'''))
    nbf.validate(nb)
    for i,cell in enumerate(nb.cells):
        if cell.cell_type=='code':ast.parse(cell.source,filename=f'cell-{i}')
    target=root.parents[1]/'notebooks/GDS_v2_1_Soft_Group_Read_Stage1.ipynb'
    nbf.write(nb,target)
    print(json.dumps(dict(notebook=str(target),payload_sha256=sha,real_model_executed=False),indent=2))


if __name__=='__main__':build()
