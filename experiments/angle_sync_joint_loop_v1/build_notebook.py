"""Self-contained joint writer with the previous C0/C1 payload embedded unchanged."""
import ast,base64,hashlib,json,textwrap,zlib
from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_AngleSync_Joint16_C0_C1_Colab.ipynb'
ROOT='/content/angle_sync_joint_loop_v1'
BASE='/content/drive/MyDrive/CEG-WM/angle-sync-joint-loop-v1'
SOURCE='/content/drive/MyDrive/CEG-WM/angle-sync-w-confirm-v1/runs/5ca70e5954cbfb467115'
PREVIOUS='/content/drive/MyDrive/CEG-WM/angle-sync-limited-loop-v1/runs/213593b3350ebe7b2756'
def md(s):return nbf.v4.new_markdown_cell(textwrap.dedent(s).strip())
def code(s):return nbf.v4.new_code_cell(textwrap.dedent(s).strip()+'\n')

def build():
    old=nbf.read(REPO/'notebooks/CEG_WM_AngleSync_C0_C1_LimitedLoop_Colab.ipynb',as_version=4)
    packed=next(c.source for c in old.cells if c.cell_type=='code' and c.source.startswith('raw=zlib.decompress'))
    encoded=next(n.value for n in ast.walk(ast.parse(packed)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>1000)
    oldraw=zlib.decompress(base64.b64decode(encoded));original=json.loads(oldraw)
    files={'baseline/'+name:text for name,text in original.items()}
    files.update({name:(HERE/name).read_text(encoding='utf-8') for name in ('run_joint.py','config.json')})
    raw=json.dumps(files,ensure_ascii=False).encode();payload=base64.b64encode(zlib.compress(raw,9)).decode()
    setup=next(c.source for c in old.cells if c.cell_type=='code' and 'def run_command(' in c.source)
    setup='\n'.join(line for line in setup.splitlines() if not line.startswith('SOURCE='))
    setup=setup.replace('/content/angle_sync_loop_v1',ROOT).replace('/content/drive/MyDrive/CEG-WM/angle-sync-limited-loop-v1',BASE)
    setup+='\nSOURCE=Path('+repr(SOURCE)+')\nPREVIOUS=Path('+repr(PREVIOUS)+')\n'
    env=next(c.source for c in old.cells if c.cell_type=='code' and 'packages = [' in c.source)
    cells=[md('''
    # 联合W：每图16步，同步＋零参考＋内容，C0通过后才执行C1

    **选择GPU后Run all，授权Drive并使用已有HF_TOKEN。代码全部内置，无需上传文件。**
    固定new01–new04，复用W复核中的step18缓存；新优化从固定公开载波开始，不加载旧W优化参数。
    旧C0运行的20张图作为只读拼接对照，在同一运行环境重新读取。
    本轮目标是修复参考和内容可读性，不代表闭环已经成功。

    新输出：`MyDrive/CEG-WM/angle-sync-joint-loop-v1/runs/`。
    旧W和旧C0目录均只读；不覆盖旧Notebook、图像、分数或失败结论。
    '''),code("from google.colab import drive\ndrive.mount('/content/drive')"),md('''
    ## 固定范围与输入

    - W缓存：`angle-sync-w-confirm-v1/runs/5ca70e5954cbfb467115`。
    - 旧拼接图：`angle-sync-limited-loop-v1/runs/213593b3350ebe7b2756`。
    - SD3.5、512×512、中心latent24×24窗口、step18写入、剩余1步采样、VAE读取不变。
    - 三个规范方向分别由+10同步key、0参考key、原独立内容key初始化，每个乘96，与原W参数尺度一致。
    - 同步方向预旋转−10°；三个方向单位化、1:1:1相加后共同缩放。**三部分总相对L2≤0.012**，单分量对照保留相同系数。
    - 每图**总计16次Adam更新**，一个优化器同时更新三部分；4图共64次。无共享模型训练、无新20步生成。
    - 本轮仍为一个非零同步通道＋零参考＋独立密钥HF内容统计，不是任意消息解码；不改正式LF/HF内容链，不扩展九区。
    '''),code(setup),code(f'''
    raw=zlib.decompress(base64.b64decode({payload!r}))
    for name,text in json.loads(raw).items():
        path=ROOT/name
        if not path.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Unsafe embedded path')
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8')
    print('Joint writer ready; inputs read-only:',SOURCE,PREVIOUS)
    '''),md('''
    ## 优化目标和成本

    每次更新累积四种写入臂的梯度，最后只调用一次optimizer.step：

    | 写入臂 | 固定训练视图 | 目标 |
    |---|---|---|
    | 同步单独 | +10° | 正确同步身份进入三候选top2；抑制非本臂内容响应 |
    | 零参考单独 | 干净、+10°再−10° | 零参考排名分差；抑制非本臂内容响应 |
    | 内容单独 | 干净、+10°再−10° | 内容排名分差 |
    | 三者共存 | 干净、+10°再−10° | 参考和内容同时可读 |
    | 三者共存 | +10°、−10°、+10°再+10° | +10°同步top2；错误回正位置不让零参考成为第一 |

    8个几何优化错误key、8个内容优化错误key固定，与评价32错误key完全分离。原真实候选身份可参与优化。
    hinge margin=0.015，Adam lr=0.08；10个视图损失平均，四个写入臂的全图/局部MSE约束平均，权重各100。
    非本臂内容响应以正相关惩罚抑制，属于写入损失，不充当检出阈值。

    **16次更新不等于16次前向：每次包含4个写入分支、10次VAE读取。** 各视图梯度逐个释放，再回传生成尾步，降低同时持有的显存。
    每图固定16步、只用最终检查点，不按评价分数选步数。中断在一次更新中间会留下已预留未提交的失败，不偷偷补做。
    正常完成的检查点可续接。记录阶段累计尝试、耗时和峰值显存；不承诺未经测量的Colab运行时间。
    训练使用可微bicubic与量化近似；最终评价仍用原PIL bicubic/灰填充，保留实现差异的真实验证。
    '''),code(env),code('''
    STAGE_RESULTS={}
    def run_stage(stage):
        if not READY:STAGE_RESULTS[stage]='environment_unavailable';return
        if stage!='report' and any(v in ('failed','incomplete') for v in STAGE_RESULTS.values()):
            STAGE_RESULTS[stage]='skipped_after_engineering_failure';return
        env=os.environ.copy();env.update({'PYTHONUNBUFFERED':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','TOKENIZERS_PARALLELISM':'false','HF_HUB_DISABLE_TELEMETRY':'1'})
        command=[PYTHON,ROOT/'run_joint.py',stage,'--base',BASE,'--source',SOURCE,'--previous',PREVIOUS]
        if VALIDATION_ONLY:command.append('--synthetic')
        try:
            run_command(command,BASE/(stage+'.log'),env)
            current=Path(json.loads((BASE/'latest_run.json').read_text())['root']);s=json.loads((current/'summary.json').read_text())
            if stage=='inspect':ok=all(r['status']=='ready' for r in json.loads((current/'inputs.json').read_text())['sources'])
            elif stage=='write':ok=s['completed_joint_updates']==64 and not s['update_gaps'] and all(r['completed_output_images']==20 for r in s['routes'])
            elif stage=='precheck':ok=all(r['precheck']['completed_cases']==80 for r in s['routes'])
            elif stage=='blind':ok=all(r['blind']['status'] in ('completed','skipped_by_precheck') for r in s['routes'])
            else:ok=s['source_integrity'].get('unchanged',False)
            STAGE_RESULTS[stage]='completed' if ok else 'incomplete'
            if stage in ('precheck','blind'):
                for r in s['routes']:print(r['route'],'C0',r['precheck']['passed_sources'],'/4','C1',r['blind']['status'])
        except Exception as error:STAGE_RESULTS[stage]='failed';print(stage,safe_text(error))
        print('Stage status:',stage,STAGE_RESULTS[stage])
    '''),md('''
    ## 1. 检查缓存及旧对照
    检查原模型/窗口/密钥配置、图像可读性及固定四来源；输入缺失则保留原分母并停止，不替换来源。
    '''),code("run_stage('inspect')"),md('''
    ## 2. 固定初始化联合优化
    新配置产出20张图；旧拼接20张图复制到独立对照目录，原图和原结果不改动。
    两路线均有同步单独、参考单独、内容单独、三者共存、未写入五臂。
    新臂单独输出来自同一次联合优化的分量，没有额外16步；对照也不追加优化。
    '''),code("run_stage('write')"),md('''
    ## 3. C0：沿用原判据
    两路线各80条件（五臂×四来源×0/+10/+9/+11°），直接和真值回正读取都保留。
    每条路线独立检查4/4来源：分量干净/真值回正可读，共存干净/真值回正参考内容同时可读，+10同步top2覆盖。
    每条路线16/16质量对照须过原筛查（全图PSNR≥38、局部≥32）。±1°单独报告，不用于调参。
    零参考仍要求原35密钥严格第一；内容仍要求原独立33密钥严格第一。并列失败，未校准阈值不改变。
    '''),code("run_stage('precheck')"),md('''
    ## 4. C1：通过C0的路线才执行
    未通过的路线在加载C1模型前跳过。通过的路线沿用原算法：仅3个身份分数提出top2，
    从原受攻击图独立回正，零参考恰好筛出一个候选才选角；零个拒绝，两个歧义。
    内容只在选角后读取，不参与挑候选；原图、缓存、提示词、真角度不进入盲读。
    名义0/+10°各4/4正确选角及内容恢复、+10°至少一例比直接读取新增恢复、负对照和错误key诊断不恶化的规则保持不变。
    '''),code("run_stage('blind')"),md('''
    ## 5. 结果
    关注联合写入是否提高参考/内容的干净和oracle可读性，而非只看同步top2。
    旧拼接是历史方案对照，新配置同时改变了初始化与联合目标，不能把差异全部归因为某一项损失。
    已见4来源只是开发验证；每图优化不等于通用一次前向写入。排名不是FPR，错误key top1不是校准错误归属率。
    C0失败就停止该配置，不追加步数、放宽判据、换预算或扩展九区。

    输出总summary/comparison，各路线的逐条件分数、质量、候选/内容读取结果、图像，以及每图16步检查点和成本记录。
    本轮没有正式阈值校准或任意载荷比特解码；视觉质量仍待审查。
    '''),code('''
    run_stage('report')
    print('Stage execution:',STAGE_RESULTS)
    if (BASE/'latest_run.json').exists():
        RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root']);summary=json.loads((RUN/'summary.json').read_text())
        print('联合写入结果目录：',RUN)
        print(json.dumps({k:v for k,v in summary.items() if k!='routes'},ensure_ascii=False,indent=2))
        for r in summary['routes']:
            compact={'route':r['route'],'images':r['completed_output_images'],'C0':r['precheck'],
                'C1':{k:v for k,v in r['blind'].items() if k!='missing_or_skipped_cases'},
                'quality_pairs':r['quality_pairs'],'quality_screen_pass':r['quality_screen_pass']}
            print(json.dumps(compact,ensure_ascii=False,indent=2))
            for row in r['comparison']:print(row)
        print('到此结束。每图总计16步；C0未通过的路线已停止，旧结果保持只读。')
    ''')]
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python','version':'3.12'},'accelerator':'GPU','colab':{'name':NAME},
        'payload_sha256':hashlib.sha256(raw).hexdigest(),'frozen_loop_payload_sha256':hashlib.sha256(oldraw).hexdigest()})
    for i,c in enumerate(nb.cells):
        c.id=f'jointloop-{i:02d}'
        if c.cell_type=='code':compile(c.source,f'cell_{i}','exec')
    nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME);print(REPO/'notebooks'/NAME)
if __name__=='__main__':build()
