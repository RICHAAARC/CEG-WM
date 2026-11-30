"""Freeze the previously delivered four-route payload verbatim; append the W replication wrapper."""
import ast,base64,hashlib,json,textwrap,zlib
from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_AngleSync_W_12Sources_Offsets_Colab.ipynb'
BASE='/content/drive/MyDrive/CEG-WM/angle-sync-w-confirm-v1'
ROOT='/content/angle_sync_w_confirm_v1'
def md(x):return nbf.v4.new_markdown_cell(textwrap.dedent(x).strip())
def code(x):return nbf.v4.new_code_cell(textwrap.dedent(x).strip()+'\n')

def build():
    old=nbf.read(REPO/'notebooks/CEG_WM_AngleSync_FourRoutes_RLWC_MemoryFix_Colab.ipynb',as_version=4)
    packed=next(c.source for c in old.cells if c.cell_type=='code' and c.source.startswith('raw=zlib.decompress'))
    encoded=next(n.value for n in ast.walk(ast.parse(packed)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>1000)
    frozen_raw=zlib.decompress(base64.b64decode(encoded));frozen=json.loads(frozen_raw)
    files={'frozen/'+name:text for name,text in frozen.items()}
    files.update({name:(HERE/name).read_text(encoding='utf-8') for name in ('run_w.py','config.json')})
    raw=json.dumps(files,ensure_ascii=False).encode();payload=base64.b64encode(zlib.compress(raw,9)).decode()
    setup=next(c.source for c in old.cells if c.cell_type=='code' and 'def run_command(' in c.source)
    setup='\n'.join(line for line in setup.splitlines() if not line.startswith('SOURCE='))
    setup=setup.replace('/content/angle_sync_four_v1',ROOT).replace('/content/drive/MyDrive/CEG-WM/angle-sync-four-routes-v1',BASE)
    env=next(c.source for c in old.cells if c.cell_type=='code' and 'packages = [' in c.source)
    cells=[md('''
    # W：12个新来源、独立错误密钥与轻微偏角复核

    沿用已运行四线版的W实现；原窗口、0.012预算、每图每身份16步优化及读取器保持不变。
    **选择GPU后Run all，授权Drive并使用已有HF_TOKEN即可；代码全部内置，无需上传文件。**
    结果独立保存到 `MyDrive/CEG-WM/angle-sync-w-confirm-v1/runs/`，不读取或覆盖旧实验结果。
    沿用已修复的分段文本编码器加载路径。同一Colab运行时的模型下载缓存可复用。

    此次只验证单中心、三个分别写入的身份，不叠加三通道，不做九区、xy定位、几何回正或内容水印重判。
    W需要逐图优化，不是训练共享网络，也不是通用一次前向写入。没有自动调参或后续阶段。
    '''),code("from google.colab import drive\ndrive.mount('/content/drive')"),md('''
    ## 固定设计

    - 12个新的场景提示与seed，均不与上轮52来源重复；来源来自同一SD3.5，不能据此声称跨生成器泛化。
    - 原写入对照与W共享每个来源的step18状态、最后一步、VAE和未写入图。两臂各有零通道、±10°预旋转通道及同身份直立对照。
    - 图像512×512，中心RGB192×192/latent24×24；20步采样，callback18后写入，保留最后一步。
    - W仍使用原8个优化错误密钥，Adam学习率0.08、margin0.015、16步、原损失。偏角和新增密钥不参与优化。
    - 评价保留原3候选＋32错误密钥，新增128个独立固定错误密钥。分别报告rank3、rank35、rank131（仅新错误密钥）及rank163（两组并集）。原35个分数仍通过原读取器计算。
    - 保留原13个角度，并加入标称−10°/0°/+10°附近±0.5°、±1°、±2°，去重后27个角度。PIL bicubic、固定画布、灰填充保持不变。

    真实预算：12次20步生成；12×3×16＝576次W更新；132张唯一输出图像；3564个去重图像/角度条件。
    两臂各1944条路线条件，合计3888，包含共享未写入条件的重复引用；这些不是3888个独立来源。
    没有未经测量的最低显存或耗时承诺。失败保留原分母，容量不足不自动改方法。
    '''),code(setup),code(f'''
    raw=zlib.decompress(base64.b64decode({payload!r}))
    for name,text in json.loads(raw).items():
        path=ROOT/name
        if not path.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Unsafe embedded path')
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8')
    print('Frozen W plus independent evaluation wrapper ready:',BASE)
    '''),md('''
    ## 环境
    保留原固定依赖版本，不升级Colab PyTorch。三个文本编码器逐个加载和释放，之后生成latent。
    写入进程加载冻结生成器和VAE；读取进程单独加载VAE，释放不再需要的生成器。
    '''),code(env),code('''
    STAGE_RESULTS={}
    def run_stage(stage):
        if not READY:
            STAGE_RESULTS[stage]='environment_unavailable';return
        env=os.environ.copy()
        env.update({'PYTHONUNBUFFERED':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','TOKENIZERS_PARALLELISM':'false','HF_HUB_DISABLE_TELEMETRY':'1'})
        command=[PYTHON,ROOT/'run_w.py',stage,'--base',BASE]
        if VALIDATION_ONLY:command.append('--synthetic')
        try:
            run_command(command,BASE/(stage+'.log'),env)
            current=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
            s=json.loads((current/'summary.json').read_text())
            if stage=='prepare':ok=s['completed_source_caches']==s['planned_sources']
            elif stage=='write':ok=all(r['quality']['completed']==r['quality']['planned'] for r in s['routes']) and s['completed_W_updates']==s['planned_W_updates'] and not s['W_update_gaps']
            elif stage=='read':ok=all(r['status']=='completed' for r in s['routes'])
            else:ok=True
            STAGE_RESULTS[stage]='report_written' if stage=='report' else ('completed' if ok else 'incomplete_check_failures')
        except Exception as error:
            STAGE_RESULTS[stage]='failed';print('Stage failed:',stage,safe_text(error))
        print('Stage status:',stage,STAGE_RESULTS[stage])
    '''),md('''
    ## 1. 准备12个新来源
    提示、seed及配置在运行前固定。生成缓存是私有写入状态，读取器只接收保存后的RGB。
    不按生成内容或得分筛选来源。完整缓存可续接，未完成及失败记录保留。
    '''),code("run_stage('prepare')"),md('''
    ## 2. 原写入对照与W
    每个身份的直立与预旋转输出共享同一次16步优化得到的规范方向。
    更新前预留预算；如更新中断，该次不追加补做。未完成16步的身份不当作完整W结果。
    全部补偿计入同一0.012预算；不把新增评价错误密钥或偏角加入优化。
    '''),code("run_stage('write')"),md('''
    ## 3. 原读取器：独立错误密钥与偏角
    只读取保存RGB。新错误密钥仅扩展比较集合，原35个分数保持原计算路径。
    共享未写入图只读取一次，在两臂表中引用。原13角度与新增27角度的峰位置分开报告。
    偏角表报告固定目标身份在标称角±0.5°/±1°/±2°处的排名与分差，不使用真角度选择读取器或调整图像。
    '''),code("run_stage('read')"),md('''
    ## 4. 结果与解释
    每臂有24条非零预旋转曲线、12条零通道曲线和24条直立控制曲线。完整峰曲线缺点时不计成功。
    沿用±2°峰位置容差，同时报告峰恰好位于标称角的数量，避免细网格把偏峰隐藏。
    原32、新128及并集160错误密钥的未写入响应分别报告；这些不是已校准FPR，不能直接把不同密钥数量的排名当同一风险水平。
    原画质筛查：全图PSNR≥38、局部≥32；同时保存实际预算、PSNR均值/最差值及PNG供视觉审查。
    四图开发结果不混入这12来源的分母。没有共享模型训练、三通道叠加、九区或回正。

    输出 `summary.json`、`comparison.csv`、`curves.json`、`readout.csv`、`offset_comparison.csv`、
    `offset_readout.csv`、`quality.csv`、`offset_comparison.png` 以及PNG、检查点和阶段成本记录。
    '''),code('''
    run_stage('report')
    from IPython.display import display,Image as DisplayImage
    print('Stage execution:',STAGE_RESULTS)
    if (BASE/'latest_run.json').exists():
        RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
        summary=json.loads((RUN/'summary.json').read_text())
        print('W复核结果目录：',RUN)
        for row in summary['routes']:
            print(json.dumps({k:v for k,v in row.items() if k!='missing_conditions'},ensure_ascii=False,indent=2))
        print('轻微偏角（非零预旋转通道）：')
        for row in summary['offset_comparison']:
            if row['scope']=='nonzero_prerotated':print(row)
        if (RUN/'offset_comparison.png').exists():display(DisplayImage(filename=str(RUN/'offset_comparison.png')))
        print('到此结束。未自动叠加三通道、扩展九区或运行后续实验。')
    ''')]
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python','version':'3.12'},'accelerator':'GPU','colab':{'name':NAME},
        'payload_sha256':hashlib.sha256(raw).hexdigest(),'frozen_four_route_payload_sha256':hashlib.sha256(frozen_raw).hexdigest()})
    for i,c in enumerate(nb.cells):
        c.id=f'wconfirm-{i:02d}'
        if c.cell_type=='code':compile(c.source,f'cell_{i}','exec')
    nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME);print(REPO/'notebooks'/NAME)
if __name__=='__main__':build()
