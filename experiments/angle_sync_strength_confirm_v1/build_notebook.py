"""Package unchanged strength writer/readers with new-source orchestration and dynamic counts."""
import ast,base64,hashlib,json,re,textwrap,zlib
from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_AngleSync_048_Confirm12_Colab.ipynb'
ROOT='/content/angle_sync_strength_confirm_v1'
BASE='/content/drive/MyDrive/CEG-WM/angle-sync-strength-confirm-v1'
def md(s):return nbf.v4.new_markdown_cell(textwrap.dedent(s).strip())
def code(s):return nbf.v4.new_code_cell(textwrap.dedent(s).strip()+'\n')
def function(path,name):
    source=path.read_text(encoding='utf-8');tree=ast.parse(source)
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    return ast.get_source_segment(source,node)

def accounting():
    """Copy only accounting/iteration functions; do not modify score, source_gate or blind_read."""
    original=REPO/'experiments/angle_sync_loop_v1/run_loop.py'
    functions=[]
    for name in ('precheck_summary','run_blind','report'):
        source=function(original,name)
        source=re.sub(r'\b80\b','(len(cfg[\'loop\'][\'source_ids\'])*len(ARMS)*len(cfg[\'loop\'][\'attack_angles\']))',source)
        source=source.replace("'planned_sources':4","'planned_sources':len(cfg['loop']['source_ids'])")
        source=source.replace("'required_sources':4","'required_sources':len(cfg['loop']['source_ids'])")
        source=source.replace("'planned_output_images':20","'planned_output_images':len(cfg['loop']['source_ids'])*len(ARMS)")
        source=source.replace('all four sources','all twelve sources').replace('all_four_content','all_sources_content')
        source=source.replace(';quality_ok=len(quality)==16 and all(quality_pass(q) for q in quality)','')
        source=source.replace(' and quality_ok and ',' and ')
        source=source.replace("'quality_screen_pass':sum(quality_pass(q) for q in quality),",'')
        source=source.replace("'quality_screen_pass':sum(quality_pass(q) for q in quality) if quality else None,",'')
        source=source.replace('development mechanism gate only; sync top2 coverage, reference/content strict ranks, no calibrated detection',
            'same clean/oracle readability checks on all twelve sources; no numeric quality gate')
        functions.append(source)
    gallery=function(REPO/'experiments/angle_sync_strength_v1/run_strength.py','review_gallery')
    gallery=gallery.replace('All 80 planned outputs','All 60 planned outputs').replace("root/row['route']","root").replace("'planned':80","'planned':60")
    generation=function(REPO/'experiments/angle_sync_four_v1/runtime.py','prepare_sources')
    needle="    for index,row in enumerate(pending):\n        dest=root/'sources'/row['id'];dest.mkdir(parents=True,exist_ok=True)"
    assert generation.count(needle)==1
    generation=generation.replace(needle,needle+"\n        atomic_json(dest/'generation_attempt.json',{'source':row,'reserved':1})")
    header='import json,html,secrets,zipfile,os,torch\nfrom PIL import Image,ImageDraw\n\n'
    (HERE/'evaluation.py').write_text(header+'\n\n'.join(functions+[gallery,generation])+'\n',encoding='utf-8')

def prior_roster():
    tree=ast.parse((REPO/'experiments/angle_sync_universal_v1/roster.py').read_text(encoding='utf-8'));old=[]
    for node in tree.body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id.endswith('_SCENES'):
            split=node.targets[0].id.split('_')[0];start={'TRAIN':2026120100,'DEV':2026120200,'TEST':2026120300}[split]
            old.extend({'seed':start+i,'prompt':f'A photograph of {v}, natural lighting, realistic detail, no text.'} for i,v in enumerate(ast.literal_eval(node.value)))
    old.extend(json.loads((REPO/'experiments/angle_sync_stage_b_v1/config.json').read_text())['sources'])
    w=json.loads((REPO/'experiments/angle_sync_w_confirm_v1/config.json').read_text())
    old.extend({'seed':w['source_seed_start']+i,'prompt':f'A photograph of {v}, natural lighting, realistic detail, no text.'} for i,v in enumerate(w['scenes']))
    (HERE/'prior_sources.json').write_text(json.dumps(old,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def build():
    accounting();prior_roster()
    old=nbf.read(REPO/'notebooks/CEG_WM_AngleSync_Strength_NoMSE_Colab.ipynb',as_version=4)
    packed=next(c.source for c in old.cells if c.cell_type=='code' and c.source.startswith('raw=zlib.decompress'))
    encoded=next(n.value for n in ast.walk(ast.parse(packed)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>1000)
    oldraw=zlib.decompress(base64.b64decode(encoded));original=json.loads(oldraw)
    manifest={'payload_sha256':hashlib.sha256(oldraw).hexdigest(),'source_notebook':'CEG_WM_AngleSync_Strength_NoMSE_Colab.ipynb',
        'files':{name:hashlib.sha256(value.encode()).hexdigest() for name,value in original.items()}}
    (HERE/'frozen_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    files={'frozen_strength/'+name:text for name,text in original.items()}
    files.update({name:(HERE/name).read_text(encoding='utf-8') for name in ('run_confirm.py','evaluation.py','config.json','prior_sources.json','frozen_manifest.json')})
    raw=json.dumps(files,ensure_ascii=False).encode();payload=base64.b64encode(zlib.compress(raw,9)).decode()
    setup=next(c.source for c in old.cells if c.cell_type=='code' and 'def run_command(' in c.source)
    setup='\n'.join(line for line in setup.splitlines() if not line.startswith(('SOURCE=','PREVIOUS=')))
    setup=setup.replace('/content/angle_sync_strength_v1',ROOT).replace('/content/drive/MyDrive/CEG-WM/angle-sync-strength-v1',BASE)
    env=next(c.source for c in old.cells if c.cell_type=='code' and 'packages = [' in c.source)
    cells=[md('''
    # 固定0.048：12个新来源，联合写入与C0/C1复核

    **选择GPU，Run all，授权Drive；沿用已获模型访问权的HF_TOKEN。全部代码内置，无需上传代码。**
    新结果独立存于 `MyDrive/CEG-WM/angle-sync-strength-confirm-v1/runs/`，不依赖旧Colab运行时。
    这是用户运行的真实模型实验；本文件的CPU验证不代表真实结果。
    '''),code("from google.colab import drive\ndrive.mount('/content/drive')"),md('''
    ## 冻结方法，改变来源

    沿用开发运行a046a31ccf045d1c3505的无MSE/0.048方法。生成器与VAE冻结；每个新图固定初始化、总计16步Adam。
    中心latent24×24窗口、step18写入与剩余1步、同步+10°预旋转−10°、零参考、内容统计及三者总预算保持不变。
    保留五臂：同步单独、零参考单独、内容单独、三者共存、未写入。单分量使用共存图中的系数，不能各拿完整预算。
    读取器、8+8优化错误密钥、32个评价错误密钥、严格排名规则和top2候选不变。评价密钥不进入优化。
    这仍是密钥归属诊断，不是任意载荷比特解码或校准检出率；不是共享一次前向嵌入器。

    12个新场景及种子不与之前通用/四线/W来源列表重合；不按结果替换。首次运行生成12条20步轨迹。
    12×16＝192次更新，每次4写入分支、10次VAE读取；共60张输出、240个C0条件。
    本轮**不启用细角度搜索、不新增旋转训练视图**，避免改变固定方法的复核身份。
    '''),code(setup),code(f'''
    raw=zlib.decompress(base64.b64decode({payload!r}))
    assert hashlib.sha256(raw).hexdigest()=={hashlib.sha256(raw).hexdigest()!r}
    for name,text in json.loads(raw).items():
        path=ROOT/name
        if not path.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Unsafe embedded path')
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8')
    print('Independent confirmation worker ready:',BASE)
    print('Frozen new scenes:',json.loads((ROOT/'config.json').read_text())['scenes'])
    '''),md('''
    ## 环境与续跑

    模型版本和依赖沿用上一版，文本编码器依次加载。代码记录耗时/显存，不承诺未经测量的运行时间。
    完整来源缓存、已提交优化检查点和读取结果会复用；中途未提交的优化更新保持失败，不额外补步。
    生成失败或中断的预留来源保留分母，不自动换种子重试。完整缓存写完后才可进入写入。
    GPU或依赖版本变化会形成独立运行身份；不要把不同硬件运行自动当作同一续跑。
    '''),code(env),code('''
    STAGE_RESULTS={}
    def run_stage(stage):
        if not READY:STAGE_RESULTS[stage]='environment_unavailable';return
        if stage!='report' and any(v in ('failed','incomplete') for v in STAGE_RESULTS.values()):
            STAGE_RESULTS[stage]='skipped_after_engineering_failure';return
        env=os.environ.copy();env.update({'PYTHONUNBUFFERED':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','TOKENIZERS_PARALLELISM':'false','HF_HUB_DISABLE_TELEMETRY':'1'})
        cmd=[PYTHON,ROOT/'run_confirm.py',stage,'--base',BASE]
        if VALIDATION_ONLY:cmd.append('--synthetic')
        try:
            run_command(cmd,BASE/(stage+'.log'),env)
            current=Path(json.loads((BASE/'latest_run.json').read_text())['root']);s=json.loads((current/'summary.json').read_text())
            if stage=='prepare':ok=s['completed_source_caches']==12
            elif stage=='write':ok=s['completed_new_updates']==192 and not s['update_gaps'] and s['completed_output_images']==60
            elif stage=='precheck':ok=s['precheck']['completed_cases']==240
            elif stage=='blind':ok=s['blind']['status'] in ('completed','skipped_by_precheck')
            else:ok=s['quality_review'].get('available')==60
            STAGE_RESULTS[stage]='completed' if ok else 'incomplete'
            print('C0:',s['precheck']['passed_sources'],'/12; C1:',s['blind']['status'])
        except Exception as error:STAGE_RESULTS[stage]='failed';print(stage,safe_text(error))
        print('Stage status:',stage,STAGE_RESULTS[stage])
    '''),md('''
    ## 1. 生成12个固定新来源并保存采样状态
    提示词和私有采样缓存只用于写入与画质审查，不进入检测接口。
    '''),code("run_stage('prepare')"),md('''
    ## 2. 固定0.048、无MSE、每图16步联合写入
    不使用旧优化参数，不按测试表现早停或选检查点。自然细节变化允许；PSNR只记录，不作门槛。
    '''),code("run_stage('write')"),md('''
    ## 3. C0：干净图和真值回正可读性
    五臂×12来源×0/+10/+9/+11°＝240条件。名义0/+10°检查与旧版一致，要求12/12来源通过才运行C1。
    ±1°是固定的容忍度评价，不参与优化或来源筛选。C0失败保留全部结果，C1跳过不记为执行成功或零误报。
    '''),code("run_stage('precheck')"),md('''
    ## 4. C1：原始两候选盲回正
    仅输入受攻击RGB与冻结读取资产，先产生最多两个候选，再以零参考唯一筛选，最后读取内容。
    每个候选从原受攻击图独立重采样；真实角度只用于另外的oracle路径及事后误差统计。
    同步参考不能作为内容阳性证据。未写入、仅同步、仅参考对照分别报告；排名响应不等于FPR。
    '''),code("run_stage('blind')"),md('''
    ## 5. 汇总及匿名画质包
    所有成功、失败、缺失和跳过均保留。输出summary.json、paired_readout.csv、comparison.csv、quality.csv、执行账本和匿名60图包。
    最终同时判断跨来源读取收益、轻微偏角损失、无内容响应和自然画质，不自动调强度或放宽排名。
    若C0不过，停止此配置，不执行细搜索以掩盖基础可读性问题。C1名义检查仍要求所有来源0/+10°内容与角度正确。
    完成后到此结束，不自动扩展九区；细角度方案另作独立诊断。
    '''),code('''
    run_stage('report')
    print('Stage execution:',STAGE_RESULTS)
    if (BASE/'latest_run.json').exists():
        RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root']);s=json.loads((RUN/'summary.json').read_text())
        print('12来源复核结果目录：',RUN)
        compact={k:s[k] for k in ['mode','stage','status','planned_sources','completed_source_caches','planned_new_updates','completed_new_updates','update_gaps','completed_output_images','quality_review']}
        compact['C0']={k:s['precheck'][k] for k in ['planned_cases','completed_cases','passed_sources','required_sources','gate_pass']}
        compact['C1']={k:v for k,v in s['blind'].items() if k not in ('missing_or_skipped_cases','failures')}
        compact['C1_missing_or_skipped']=len(s['blind']['missing_or_skipped_cases'])
        compact['C1_failures']=len(s['blind']['failures'])
        print(json.dumps(compact,ensure_ascii=False,indent=2))
        from IPython.display import display,Markdown
        table=['|共存图攻击角|直接读|真值回正|盲回正|','|---|---:|---:|---:|']
        def count(value):return '未执行' if value is None else f'{value}/12'
        for row in s['comparison']:
            if row['arm']=='combined':table.append(f"|{row['angle']}°|{count(row['direct_content_pass'])}|{count(row['oracle_content_pass'])}|{count(row['blind_content_pass'])}|")
        display(Markdown('\\n'.join(table)))
        print('全部缺失与失败明细保留在summary.json；逐图分数见paired_readout.csv。')
        print('到此结束。人工画质审查待完成，不自动运行细角度方案。')
    '''),md('''
    ## 匿名画质预览
    预览第一页不能代表全部60图已经审查。逐图检查整图和2倍最近邻中心裁剪；完整HTML及原PNG在blinded_review.zip。
    允许自然纹理差异，关注可见水印、网格、虚影、接缝与主体破坏。评分前不要打开ZIP外的私有映射。
    '''),code(next(c.source for c in old.cells if c.cell_type=='code' and 'def show_review_page(' in c.source))]
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python','version':'3.12'},'accelerator':'GPU','colab':{'name':NAME},'payload_sha256':hashlib.sha256(raw).hexdigest()})
    for i,c in enumerate(nb.cells):
        c.id=f'confirm048-{i:02d}'
        if c.cell_type=='code':compile(c.source,f'cell_{i}','exec')
    nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME);print(REPO/'notebooks'/NAME)
if __name__=='__main__':build()
