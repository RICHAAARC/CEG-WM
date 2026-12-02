import ast,base64,hashlib,json,textwrap,zlib
from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_BlindCoordinate_Phase2px_Search_Colab.ipynb'
ROOT='/content/angle_sync_phase_search_v1';BASE='/content/drive/MyDrive/CEG-WM/angle-sync-phase-search-v1'
PREVIOUS='/content/drive/MyDrive/CEG-WM/angle-sync-coordinate-check-v1/runs/db97b70fff3b775776f2'
def md(s):return nbf.v4.new_markdown_cell(textwrap.dedent(s).strip())
def code(s):return nbf.v4.new_code_cell(textwrap.dedent(s).strip()+'\n')

def build():
    old=nbf.read(REPO/'notebooks/CEG_WM_BlindCoordinate_Crop_Search_Check_Colab.ipynb',4)
    encoded=next(n.value for n in ast.walk(ast.parse(old.cells[4].source)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>1000)
    frozen=zlib.decompress(base64.b64decode(encoded));files=json.loads(frozen)
    identity={'previous_notebook':'CEG_WM_BlindCoordinate_Crop_Search_Check_Colab.ipynb','payload_sha256':hashlib.sha256(frozen).hexdigest(),
        'previous_reader_code':{n:hashlib.sha256(files[n].encode()).hexdigest() for n in ('run_check.py','readers.py','bootstrap.py')}}
    (HERE/'phase_frozen_identity.json').write_text(json.dumps(identity,indent=2)+'\n')
    for name in ('phase_bootstrap.py','phase_reader.py','run_phase.py','phase_frozen_identity.json'):files[name]=(HERE/name).read_text()
    raw=json.dumps(files,ensure_ascii=False).encode();payload=base64.b64encode(zlib.compress(raw,9)).decode()
    settings=old.cells[3].source.replace('/content/angle_sync_coordinate_check_v1',ROOT).replace('/content/drive/MyDrive/CEG-WM/angle-sync-coordinate-check-v1',BASE)
    settings+='\nPREVIOUS=Path('+repr(PREVIOUS)+')\n'
    cells=[md('''
    # 2像素相位网格：保存RGB的盲定位比较
    选择GPU → Run all。Drive和HF_TOKEN授权后直接运行，无需上传代码、保留旧运行时或写入缓存。
    复用盲坐标运行 `26ab62de3183517a44f6` 的40张RGB，以及核验运行 `db97b70fff3b775776f2` 的既有读取结果。
    新结果：`MyDrive/CEG-WM/angle-sync-phase-search-v1/runs/`。旧输入只读，零新增写入/生成/优化。
    '''),old.cells[1],md('''
    ## 本轮唯一方法变化：位置扫描的采样相位
    基线：原8像素网格扫描＋上一轮的逐角度平移精调。
    新方案：在旋转后的观测图上，固定采样偏移 `{0,2,4,6}×{0,2,4,6}` 共16相位，
    每个相位重编码VAE并扫描全部窗口；位置换回观测坐标时补回该偏移。
    这里“相位”指图像相对VAE下采样网格的平移，不是修改水印频域相位或写入载波。
    全部来源、角度、主/错误密钥都运行全部相位；不按真值选相位，不插值潜变量冒充RGB重编码。

    两路ABC/AB_reference写入均保留。原公共角度范围、视角、载波、读取统计、32个评价错误码不变。
    合并全部相位候选后，仍按原规则去重并只取top2；不额外保留基线候选，不扩为top8。
    两种扫描都接**同一个逐角度25点平移精调器**，保持边界拒绝和严格排名；内容在选定几何后读取一次。
    原写入0.048并集预算和每图16步没有改变，本轮不接触优化参数。
    真值只在两次盲决策结束后评价身份、候选覆盖、位置、角度与完整链；没有真值相位探针进入新检测器。

    240配对条件：2种写入×4来源×5臂×3姿态×主/独立错误主密钥，共480次盲决策。
    主密钥无内容臂和未写入、全部错误主密钥响应必须保留。增大搜索不等于校准FPR。
    完成分母、失败和每条件排名/分差均落盘；已有成功/失败条目续跑不覆盖。

    扫描编码数由ABC的5次增为80次，B由3次增为48次；两方案各自精调成本也实测。
    最坏总编码数：ABC基线473、新548；B基线471、新516。实际成本取决于候选位置与提前拒绝。
    零相位扫描在配对中复用；单独运行成本会加回它，不把共享计算隐藏为加速。
    此次比较对象是上一轮较慢的逐角度精调版本，不是最初廉价的粗回正读取器。
    '''),code(settings),code(f'''
    raw=zlib.decompress(base64.b64decode({payload!r}))
    assert hashlib.sha256(raw).hexdigest()=={hashlib.sha256(raw).hexdigest()!r}
    for name,text in json.loads(raw).items():
        path=ROOT/name
        if not path.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Unsafe embedded path')
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8')
    print('Image source:',SOURCE,'Prior readout:',PREVIOUS,'New output:',BASE)
    '''),md('## 环境：只加载VAE编码器，冻结依赖和模型版本'),old.cells[6],code('''
    STAGE_RESULTS={}
    def run_stage(stage):
        if not READY:STAGE_RESULTS[stage]='environment_unavailable';return
        if stage!='report' and any(x in ('failed','incomplete') for x in STAGE_RESULTS.values()):
            STAGE_RESULTS[stage]='skipped_after_failure';return
        env=os.environ.copy();env.update({'PYTHONUNBUFFERED':'1','HF_HUB_DISABLE_TELEMETRY':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8'})
        cmd=[PYTHON,ROOT/'run_phase.py',stage,'--base',BASE,'--source',SOURCE,'--previous',PREVIOUS]
        if VALIDATION_ONLY:cmd.append('--synthetic')
        try:
            run_command(cmd,BASE/(stage+'.log'),env)
            current=Path(json.loads((BASE/'latest_run.json').read_text())['root']);s=json.loads((current/'summary.json').read_text())
            ok=json.loads((current/'inputs.json').read_text())['ready'] if stage=='inspect' else s['status']=='completed'
            STAGE_RESULTS[stage]='completed' if ok else 'incomplete'
        except Exception as exc:STAGE_RESULTS[stage]='failed';print(stage,safe_text(exc))
        print('Stage:',stage,STAGE_RESULTS[stage])
    '''),md('## 1. 核对保存图、上一轮代码/结果身份及输入哈希'),code("run_stage('inspect')"),
    md('## 2. 固定240条件比较，只读VAE计算'),code("run_stage('read')"),md('''
    ## 3. 结果与判断
    先看正确候选进入top2是否增加，再看原点误差、内容新增/损失与控制响应。
    控制行的“新增接受”是坏变化，“减少接受”才是改善，不能与共存臂同向解释。
    如果相位扫描改善身份分差，却仍被背景候选压过，不能以局部分差代替盲定位成功。
    如果更多正样本通过但无内容或错误主密钥接受增加，不自动判定优胜。
    新版重放报告分开列相关分数、坐标像素、角度和离散字段；最终布尔相同不等于几何相同。
    `max_score_field_change`也可能涉及不同被选视图，另有同姿态下的选中分数误差。
    不放宽重放容差，不用测试结果逐图选方法；不自动扩九区或启动后续验证。
    '''),code('''
    run_stage('report')
    from IPython.display import display,Markdown
    print('Stage execution:',STAGE_RESULTS)
    if (BASE/'latest_run.json').exists():
        RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root']);s=json.loads((RUN/'summary.json').read_text())
        print('相位盲定位结果目录：',RUN)
        print(json.dumps({k:v for k,v in s.items() if k not in ('comparison','missing_or_failed')},ensure_ascii=False,indent=2))
        table=['|写入|臂|密钥|完成/12|基线/新候选覆盖|基线/新内容|新增/减少接受|基线/新完整链|基线/新编码数|','|---|---|---|---:|---:|---:|---:|---:|---:|']
        for r in s['comparison']:
            def pair(metric):return str(r['baseline_'+metric])+'/'+str(r['phase_'+metric])
            counts='/'.join(str(round(r[k],1)) if r[k] is not None else '?' for k in ('baseline_mean_encodes','phase_mean_encodes'))
            vals=[r['variant'],r['arm'],r['detector_key'],r['completed'],pair('proposal_coverage'),pair('content_accept'),str(r['new_accepts'])+'/'+str(r['lost_accepts']),pair('joint_pass'),counts]
            table.append('|'+ '|'.join(map(str,vals))+'|')
        display(Markdown('\\n'.join(table)))
        print('paired_readout.csv：逐条件误差/排名/分差/成本；scan_phase_counts.csv：每个固定相位的候选数。')
        print('readout/：两种完整盲读取、相位候选、分单位重放核验；summary.json：完整分母与全部对照。')
        print('源RGB未改变，画质结论不更新。本轮到此结束。')
    ''')]
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','name':'python3','language':'python'},
        'language_info':{'name':'python','version':'3.12'},'accelerator':'GPU','colab':{'name':NAME},'payload_sha256':hashlib.sha256(raw).hexdigest()})
    for i,c in enumerate(nb.cells):
        c.id=f'phase-search-{i:02d}'
        if c.cell_type=='code':compile(c.source,f'cell_{i}','exec')
    nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME);print(REPO/'notebooks'/NAME)

if __name__=='__main__':build()
