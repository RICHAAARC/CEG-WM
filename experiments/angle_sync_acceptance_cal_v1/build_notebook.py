"""Package exact published V2 dependencies plus the independent CAL runner."""
import ast,base64,hashlib,json,textwrap,zlib
from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_MatchedSpatial_AcceptanceCalibration_V1_Colab.ipynb'
ROOT='/content/angle_sync_acceptance_cal_v1'
BASE='/content/drive/MyDrive/CEG-WM/angle-sync-acceptance-cal-v1'
def md(s):return nbf.v4.new_markdown_cell(textwrap.dedent(s).strip())
def code(s):return nbf.v4.new_code_cell(textwrap.dedent(s).strip()+'\n')


def build():
    prior=nbf.read(REPO/'notebooks/CEG_WM_SpatialCompetition_MatchedCodes_V2_Colab.ipynb',4)
    encoded=next(n.value for n in ast.walk(ast.parse(prior.cells[4].source)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>1000)
    frozen=zlib.decompress(base64.b64decode(encoded));files=json.loads(frozen)
    manifest={k:hashlib.sha256(v.encode()).hexdigest() for k,v in files.items()}
    files['cal_frozen_manifest.json']=json.dumps(manifest,indent=2)
    source=(REPO/'experiments/angle_sync_strength_confirm_v1/evaluation.py').read_text()
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='prepare_sources')
    files['prepare_cal_sources.py']='import os, torch\n'+ast.get_source_segment(source,node)+'\n'
    excluded=[]
    def visit(x):
        if isinstance(x,dict):
            if 'prompt' in x or 'seed' in x:excluded.append({k:x[k] for k in ('prompt','seed') if k in x})
            if isinstance(x.get('scenes'),list):
                for i,scene in enumerate(x['scenes']):
                    r={'prompt':f'A photograph of {scene}, natural lighting, realistic detail, no text.'}
                    if 'source_seed_start' in x:r['seed']=x['source_seed_start']+i
                    excluded.append(r)
            for v in x.values():visit(v)
        elif isinstance(x,list):
            for v in x:visit(v)
    for p in sorted((REPO/'experiments').rglob('*.json')):
        if HERE in p.parents:continue
        try:visit(json.loads(p.read_text(encoding='utf-8')))
        except (UnicodeError,ValueError):pass
    for k,v in files.items():
        if k.endswith('.json'):
            try:visit(json.loads(v))
            except ValueError:pass
    files['excluded_sources.json']=json.dumps(excluded,ensure_ascii=False)
    for name in ('run_calibration.py','acceptance.py','calibration_config.json'):
        files[name]=(HERE/name).read_text(encoding='utf-8')
    raw=json.dumps(files,ensure_ascii=False).encode();sha=hashlib.sha256(raw).hexdigest()
    payload=base64.b64encode(zlib.compress(raw,9)).decode()
    settings=prior.cells[3].source.replace('/content/angle_sync_spatial_matched_v2',ROOT).replace('/content/drive/MyDrive/CEG-WM/angle-sync-spatial-matched-v2',BASE)
    settings=settings[:settings.index('SOURCE=')]+"DEVELOPMENT=Path('/content/drive/MyDrive/CEG-WM/angle-sync-spatial-matched-v2/runs/d3134c13172d2ad3fb6f')\n"
    cells=[md('''
    # AB_local / ABC_spatial：独立完整接受规则校准 V1
    GPU → Run all，挂载 Drive，提供已获 SD3.5 Medium 权限的 HF_TOKEN；无需上传代码。
    复用匹配四身份 V2 的冻结写入器、读取器、16相位、前二候选及零参考选角。
    当前 Notebook 会生成24个新校准来源，并按两条冻结路线逐图优化；不是复用旧图的零生成诊断。
    独立结果目录：`MyDrive/CEG-WM/angle-sync-acceptance-cal-v1/runs/`。旧结果只读。

    两路各24×16步，合计768更新；24个宿主轨迹、240个输出文件、720条完整负例搜索。
    240文件包括重复保存的未写入宿主，不是240个独立来源。耗时与显存由本轮实际记录。
    保持并集总相对L2 0.048、窗口、初始化、目标权重、TRAIN8/EVAL32；不加步、不换图。
    这仍是冻结模型的逐图优化，不是共享网络一次前向。只交付 CAL，不自动执行12来源TEST。
    '''),prior.cells[1],md('''
    ## 接受规则与来源隔离
    每来源在0/−10/+10固定偏心裁剪姿态下测试：未写入主密钥、仅标记主密钥、仅参考主密钥、仅参考错误主密钥、共存错误主密钥。
    错误主密钥使用新的CAL命名空间，逐来源固定；与TRAIN负例、旧开发错误主密钥及后续TEST分开。
    完整盲搜索后，零参考选择最多一个姿态，再读取一次内容。CAL没有真值定位门槛；所有负例都走完整流程。
    角度/裁剪只供攻击构造，私有缓存只供写入，均不传入检测接口。不用内容挑角或挑候选。

    所有720条件完整后冻结一个两路共用门槛：`tau=max(0, 所有CAL选定姿态的内容margin)`。
    最终接受要求内容rank=1且margin严格大于tau；无可选姿态直接拒绝，失败或缺失不当拒绝计数。
    只增加最终内容门槛，不改变几何判定。CAL零接受是构造结果，不能当验证成功或固定FPR保证。
    报告五类负例及24个来源簇；同一来源各姿态和路线相关，不能以720作独立样本量。

    冻结后只读复核旧开发分数：两路核心共存8/8完整链须保留，全部既有无内容/错误密钥接受须消失。
    这是兼容性检查，不是独立TEST；失败就停止，不降低tau。后续12新来源需使用该冻结资产并另给入口。
    画质另外复核全部输出，不设PSNR硬门槛；本Notebook不自动授予人工画质通过。
    '''),code(settings),code(f'''
    raw=zlib.decompress(base64.b64decode({payload!r}))
    assert hashlib.sha256(raw).hexdigest()=={sha!r}
    for name,text in json.loads(raw).items():
        path=ROOT/name
        if not path.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Unsafe embedded path')
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8')
    print('独立校准输出:',BASE,'旧结果只读:',DEVELOPMENT)
    '''),md('## 环境与冻结依赖'),prior.cells[6],code('''
    STAGE_RESULTS={}
    def run_stage(stage):
        if not READY:STAGE_RESULTS[stage]='environment_unavailable';return
        if stage not in ('inspect','report') and STAGE_RESULTS.get('inspect')!='completed':
            STAGE_RESULTS[stage]='not_executed_inspection_failure';return
        env=os.environ.copy();env.update({'PYTHONUNBUFFERED':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','HF_HUB_DISABLE_TELEMETRY':'1'})
        cmd=[PYTHON,ROOT/'run_calibration.py',stage,'--base',BASE,'--development',DEVELOPMENT]
        if VALIDATION_ONLY:cmd.append('--synthetic')
        try:
            run_command(cmd,BASE/(stage+'.log'),env)
            RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root']);s=json.loads((RUN/'summary.json').read_text())
            ok=True
            if stage=='prepare':ok=s['completed_sources']==24
            elif stage=='write':ok=s['completed_updates']==768 and s['completed_output_images']==240
            elif stage=='read':ok=s['completed_conditions']==720
            STAGE_RESULTS[stage]='completed' if ok else 'incomplete'
        except Exception as exc:STAGE_RESULTS[stage]='failed';print(stage,safe_text(exc))
        print('Stage:',stage,STAGE_RESULTS[stage])
    '''),md('## 1. 来源隔离、冻结代码与旧结果检查'),code("run_stage('inspect')"),
    md('## 2. 生成24个独立校准宿主并保存采样写入时刻缓存'),code("run_stage('prepare')"),
    md('## 3. 两条冻结路线，每图各16步'),code("run_stage('write')"),
    md('## 4. 720条负例执行完整搜索、参考选择和最终内容读取'),code("run_stage('read')"),
    md('## 5. 仅当全部负例完成才冻结门槛，然后复核旧开发分数'),code("run_stage('freeze')\nif STAGE_RESULTS.get('freeze')=='completed':run_stage('recheck')"),
    md('## 6. 输出与停止点'),code('''
    run_stage('report');run_stage('gallery')
    from IPython.display import display,Markdown,Image as DisplayImage
    print('Stage execution:',STAGE_RESULTS)
    if (BASE/'latest_run.json').exists():
        RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root']);s=json.loads((RUN/'summary.json').read_text())
        print('校准结果目录：',RUN)
        print(json.dumps({k:v for k,v in s.items() if k not in ('missing_or_failed','comparison')},ensure_ascii=False,indent=2))
        table=['|路线|负例类型|完成/计划|原排名接受|校准后接受|','|---|---|---:|---:|---:|']
        for r in s['comparison']:
            table.append('|'+ '|'.join(map(str,[r['config'],r['family'],str(r['completed'])+'/'+str(r['planned']),r['raw_rank_accept'],r['calibrated_accept']]))+'|')
        display(Markdown('\\n'.join(table)))
        print('frozen_acceptance.json：冻结阈值及完整流水线身份；source_cluster_maxima.csv：24来源簇。')
        print('development_recheck.csv：冻结后旧结果复核；null_readout/：完整候选/参考/内容路径；writer_cost.json：写入成本。')
        print('本轮到此结束。CAL零接受由定义保证，不代表TEST或固定FPR通过。未执行12新来源。')
    '''),md('''
    ## 7. 全部240张输出的匿名画质面板
    允许画面细节变化；检查整图及三个公开窗口的自然度、提示词、虚影、固定纹理、色块、接缝和主体。
    `show_review_page(2)`翻页。图像提示文字不代表画质通过。
    '''),code(prior.cells[-1].source.replace('==80','==240'))]
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},
        'language_info':{'name':'python','version':'3.12'},'accelerator':'GPU','colab':{'name':NAME},'payload_sha256':sha})
    for i,cell in enumerate(nb.cells):
        cell.id=f'acceptance-cal-{i:02d}'
        if cell.cell_type=='code':compile(cell.source,f'cell_{i}','exec')
    nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME)
    (HERE/'delivery_identity.json').write_text(json.dumps({'prior_payload_sha256':hashlib.sha256(frozen).hexdigest(),
        'cal_payload_sha256':sha,'frozen_files':len(manifest),'excluded_source_records':len(excluded)},indent=2)+'\n')
    print(REPO/'notebooks'/NAME)
if __name__=='__main__':build()
