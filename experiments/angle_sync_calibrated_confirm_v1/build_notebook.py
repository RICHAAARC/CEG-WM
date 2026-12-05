import ast,base64,hashlib,json,textwrap,zlib
from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_MatchedSpatial_Calibrated12_Confirmation_Colab.ipynb'
ROOT='/content/angle_sync_calibrated_confirm_v1';BASE='/content/drive/MyDrive/CEG-WM/angle-sync-calibrated-confirm-v1'
def md(s):return nbf.v4.new_markdown_cell(textwrap.dedent(s).strip())
def code(s):return nbf.v4.new_code_cell(textwrap.dedent(s).strip()+'\n')
def build():
    prior=nbf.read(REPO/'notebooks/CEG_WM_MatchedSpatial_AcceptanceCalibration_V1_Colab.ipynb',4)
    encoded=next(n.value for n in ast.walk(ast.parse(prior.cells[4].source)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>1000)
    raw_old=zlib.decompress(base64.b64decode(encoded));files=json.loads(raw_old)
    files['confirmation_frozen_manifest.json']=json.dumps({k:hashlib.sha256(v.encode()).hexdigest() for k,v in files.items()},indent=2)
    for name in ('run_confirmation.py','confirmation_config.json'):
        files[name]=(HERE/name).read_text(encoding='utf-8')
    raw=json.dumps(files,ensure_ascii=False).encode();sha=hashlib.sha256(raw).hexdigest();payload=base64.b64encode(zlib.compress(raw,9)).decode()
    settings=prior.cells[3].source.replace('/content/angle_sync_acceptance_cal_v1',ROOT).replace('/content/drive/MyDrive/CEG-WM/angle-sync-acceptance-cal-v1',BASE)
    settings=settings[:settings.index('DEVELOPMENT=')]+"CALIBRATION=Path('/content/drive/MyDrive/CEG-WM/angle-sync-acceptance-cal-v1/runs/f29f630dc2d397b57f5f')\n"
    cells=[md('''
    # 冻结校准后的12新来源复核：AB_local 与 ABC_spatial
    GPU → Run all；授权Drive，提供已获SD3.5 Medium访问权限的HF_TOKEN。无需上传代码。
    冻结阈值 **0.027525844052433968**；CAL目录与720条校准记录只读，逐文件核对哈希。
    输出独立放在 `MyDrive/CEG-WM/angle-sync-calibrated-confirm-v1/runs/`，不覆盖旧结果。
    12个未参与设计/CAL的新来源，提示词与种子独立；四个坐标/角度身份各安排三次。
    两路线各12×16步，共384更新、120输出文件、720条完整盲读条件。真实耗时/显存另报。
    全部失败保留，不按测试结果加步、调权重、调阈值、换图、换初始化。仍为逐图优化，不是共享一次前向。
    '''),prior.cells[1],md('''
    ## 冻结边界与报告规则
    复用匹配码本V2的AB_local、ABC_spatial写入和读取；并集总预算0.048、三个参数块、两个窗口、每图16步。
    AB保持−10/0/+10三个旋转视图，ABC仅受攻击原视图；均16空间相位、NMS前二、零参考选唯一姿态、一次内容读取。
    正接受要求原内容rank=1且margin严格大于冻结阈值。零参考不能提供正水印证据，内容不用于选角。

    12来源×2路线×5臂×3偏心旋转/裁剪姿态×2密钥=720条；错误主密钥采用独立TEST命名空间，每来源固定。
    无内容主密钥和五臂错误主密钥共576条负例，只有12个独立来源簇。全流程执行，无逐图真值定位门槛。
    先完成盲检测与接受判定，再作独立真值审计：身份、位置、角度、原零点、内容分别报告。
    每路线核心条件：仅标记定位12/12、共存定位12/12、共存校准完整链12/12、所测负例0接受，才通过数值门槛。
    完整链沿用角误差≤0.5°、标记/原点误差≤4px和身份正确；这些真值条件只用于研究评价，不能当检测拒绝规则。
    非核心姿态仍全部报告。单一预旋转标记不应被解释为任意角度覆盖；两路线读取成本分开实报。
    自然度另行检查全部120图，不设PSNR硬门槛；数值门槛不授予画质通过或固定FPR结论。
    不扩展多通道、载荷冗余或九区。未通过就保留失败并停止，不自动启动其他阶段。
    '''),code(settings),code(f'''
    raw=zlib.decompress(base64.b64decode({payload!r}));assert hashlib.sha256(raw).hexdigest()=={sha!r}
    for name,text in json.loads(raw).items():
        path=ROOT/name
        if not path.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Unsafe embedded path')
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8')
    print('冻结CAL只读:',CALIBRATION,'新TEST输出:',BASE)
    '''),md('## 环境：生成/写入使用冻结模型，读取只加载VAE编码器'),prior.cells[6],code('''
    STAGE_RESULTS={}
    def run_stage(stage):
        if not READY:STAGE_RESULTS[stage]='environment_unavailable';return
        if stage not in ('inspect','report') and STAGE_RESULTS.get('inspect')!='completed':
            STAGE_RESULTS[stage]='not_executed_inspection_failure';return
        env=os.environ.copy();env.update({'PYTHONUNBUFFERED':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','HF_HUB_DISABLE_TELEMETRY':'1'})
        cmd=[PYTHON,ROOT/'run_confirmation.py',stage,'--base',BASE,'--calibration',CALIBRATION]
        if VALIDATION_ONLY:cmd.append('--synthetic')
        try:
            run_command(cmd,BASE/(stage+'.log'),env)
            RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root']);s=json.loads((RUN/'summary.json').read_text())
            ok=True
            if stage=='prepare':ok=s['completed_sources']==12
            elif stage=='write':ok=s['completed_updates']==384 and s['completed_output_images']==120
            elif stage=='read':ok=s['completed_conditions']==720
            STAGE_RESULTS[stage]='completed' if ok else 'incomplete'
        except Exception as exc:STAGE_RESULTS[stage]='failed';print(stage,safe_text(exc))
        print('Stage:',stage,STAGE_RESULTS[stage])
    '''),md('## 1. 核对冻结CAL资产、全部720条记录及来源隔离'),code("run_stage('inspect')"),
    md('## 2. 生成12个新来源，保存私有写入缓存'),code("run_stage('prepare')"),
    md('## 3. 两条路线各16步写入，初始化与预算固定'),code("run_stage('write')"),
    md('## 4. 执行全部720条完整盲定位、零参考回正与内容读取'),code("run_stage('read')"),
    md('## 5. 结果与停止点'),code('''
    run_stage('report');run_stage('gallery')
    from IPython.display import display,Markdown,Image as DisplayImage
    print('Stage execution:',STAGE_RESULTS)
    if (BASE/'latest_run.json').exists():
        RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root']);s=json.loads((RUN/'summary.json').read_text())
        print('12来源复核结果目录：',RUN)
        print(json.dumps({k:v for k,v in s.items() if k!='missing_or_failed'},ensure_ascii=False,indent=2))
        table=['|路线|完成/360|核心仅标记top2/12|核心共存top2/12|核心完整链/12|负例接受/完成|数值门槛|','|---|---:|---:|---:|---:|---:|---|']
        for name,r in s['route_gates'].items():
            table.append('|'+ '|'.join(map(str,[name,r['completed'],r['core_top2']['marker_only'],r['core_top2']['combined'],r['core_calibrated_full_chain'],str(r['null_accepted'])+'/'+str(r['null_completed']),r['numerical_gate']]))+'|')
        display(Markdown('\\n'.join(table)))
        print('readout.csv：逐条件定位、几何误差、内容分差及成本；comparison.csv：全部臂/密钥/姿态；source_cluster_nulls.csv：来源簇。')
        print('本轮到此结束；未重新校准、未调参、未执行后续冗余或九区。画质仍需独立复核。')
    '''),md('## 6. 全部120输出匿名画质复核；允许细节变化，不设PSNR门槛'),code(prior.cells[-1].source.replace('==240','==120'))]
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},
        'language_info':{'name':'python','version':'3.12'},'accelerator':'GPU','colab':{'name':NAME},'payload_sha256':sha})
    for i,c in enumerate(nb.cells):
        c.id=f'calibrated-confirm-{i:02d}'
        if c.cell_type=='code':compile(c.source,f'cell_{i}','exec')
    nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME)
    (HERE/'delivery_identity.json').write_text(json.dumps({'prior_payload_sha256':hashlib.sha256(raw_old).hexdigest(),'payload_sha256':sha},indent=2)+'\n')
    print(REPO/'notebooks'/NAME)
if __name__=='__main__':build()
