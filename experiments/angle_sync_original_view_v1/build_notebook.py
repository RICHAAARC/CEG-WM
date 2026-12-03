import ast, base64, hashlib, json, textwrap, zlib
from pathlib import Path
import nbformat as nbf
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NAME = 'CEG_WM_BlindCoordinate_OriginalView_Gated_Colab.ipynb'
ROOT = '/content/angle_sync_original_view_v1'
BASE = '/content/drive/MyDrive/CEG-WM/angle-sync-original-view-v1'
PREVIOUS = '/content/drive/MyDrive/CEG-WM/angle-sync-phase-search-v1/runs/b065e881a08187c0c06e'

def md(s): return nbf.v4.new_markdown_cell(textwrap.dedent(s).strip())
def code(s): return nbf.v4.new_code_cell(textwrap.dedent(s).strip()+'\n')

def build():
    old = nbf.read(REPO/'notebooks/CEG_WM_BlindCoordinate_Phase2px_Search_Colab.ipynb', 4)
    encoded = next(n.value for n in ast.walk(ast.parse(old.cells[4].source))
                   if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) > 1000)
    previous_raw = zlib.decompress(base64.b64decode(encoded)); files = json.loads(previous_raw)
    frozen = {'previous_payload_sha256': hashlib.sha256(previous_raw).hexdigest(),
        'previous_reader_code': {n: hashlib.sha256(files[n].encode()).hexdigest()
            for n in ('phase_bootstrap.py', 'phase_reader.py', 'run_phase.py')}}
    (HERE/'original_frozen_identity.json').write_text(json.dumps(frozen, indent=2)+'\n', encoding='utf-8')
    for name in ('original_bootstrap.py', 'original_reader.py', 'run_original.py', 'original_frozen_identity.json'):
        files[name] = (HERE/name).read_text(encoding='utf-8')
    raw = json.dumps(files, ensure_ascii=False).encode(); payload = base64.b64encode(zlib.compress(raw, 9)).decode()
    settings = old.cells[3].source.replace('/content/angle_sync_phase_search_v1', ROOT)
    settings = settings.replace('/content/drive/MyDrive/CEG-WM/angle-sync-phase-search-v1', BASE)
    settings = settings.replace('/content/drive/MyDrive/CEG-WM/angle-sync-coordinate-check-v1/runs/db97b70fff3b775776f2', PREVIOUS)
    cells = [md('''
    # 原视图盲定位：先定位，再零参考回正和内容读取
    GPU → Run all。授权 Drive 与 HF_TOKEN 后直接运行，无需上传代码或保留旧运行时。
    输入：盲坐标运行 `26ab62de3183517a44f6` 的20张 ABC RGB；相位运行 `b065e881a08187c0c06e` 的既有ABC结果。
    新目录：`MyDrive/CEG-WM/angle-sync-original-view-v1/runs/`。不生成、不优化，不读取私有潜变量缓存。
    本Notebook产出新的读取实验；没有预填成功结论。它检验单标记被攻击转正后的捕获前提，不代表多通道共存已成立。
    '''), old.cells[1], md('''
    ## 冻结方法与两阶段门槛
    只改变首阶段：不枚举图像旋转视图，在原受攻击图上运行固定 `{0,2,4,6}²` 16种空间采样相位。
    四种ABC身份和32个评估错误码都参与每个窗口排名；全图排序、原NMS、前两个候选不变。
    粗角由候选身份C给出，当前位置与读出的原坐标建立平移关系，不假设收到图像中心为原零点。
    空间相位不是角度搜索；原写入仍为两个窗口并集0.048总预算、每图16步，本轮没有优化更新。

    固定120条：4来源×5臂×3姿态×主/错误主密钥。每图只有一个标记，不要求所有姿态都有抵消通道。
    核心条件事先固定：confirm01/03在−10°，confirm02/04在+10°；它们是4来源，不是8独立样本。
    其余姿态和所有对照保留，不能按本图真值选位置、相位、身份或候选。

    **定位门槛：**120条全部完成；核心marker_only与combined各4/4正确身份/角度候选及位置进入前二（位置≤16px）。
    不通过就停止后端，写出`not_executed_localization_gate`，不会把未执行的内容记成失败或成功。
    通过才对同一120条执行原零参考联合细调：C±2°，保持原角步长和位置精调；内容仅在参考选定几何后读一次。
    **闭环门槛：**核心combined 4/4满足身份正确、角误差≤0.5°、标记/零点误差≤4px、内容严格排名第一；
    无内容和错误主密钥不新增内容接受。未校准FPR，0次接受不等于零误报率。

    旧五视图结果只作冻结历史对照，不在本轮重跑；硬件不同则时延不作同机配对解释。
    原视图扫描固定16次VAE编码（旧ABC五视图80次），后端成本另计；不承诺总时延降低五倍。
    完整候选JSON和压缩分数网格NPZ保存到Drive，可能占用数百MB；断点续跑保留已完成与已失败条件，不隐式重试。
    '''), code(settings), code(f'''
    raw=zlib.decompress(base64.b64decode({payload!r}))
    assert hashlib.sha256(raw).hexdigest()=={hashlib.sha256(raw).hexdigest()!r}
    for name,text in json.loads(raw).items():
        path=ROOT/name
        if not path.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Unsafe payload path')
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8')
    print('Image source:',SOURCE,'Historical comparison:',PREVIOUS,'New output:',BASE)
    '''), md('## 环境：仅加载冻结VAE编码器'), old.cells[6], code('''
    STAGE_RESULTS={}
    def run_stage(stage):
        if not READY:
            STAGE_RESULTS[stage]='environment_unavailable';return
        if stage!='report' and any(v in ('failed','incomplete') for v in STAGE_RESULTS.values()):
            STAGE_RESULTS[stage]='not_executed_after_error';return
        env=os.environ.copy();env.update({'PYTHONUNBUFFERED':'1','HF_HUB_DISABLE_TELEMETRY':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8'})
        cmd=[PYTHON,ROOT/'run_original.py',stage,'--base',BASE,'--source',SOURCE,'--previous',PREVIOUS]
        if VALIDATION_ONLY:cmd.append('--synthetic')
        try:
            run_command(cmd,BASE/(stage+'.log'),env)
            current=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
            summary=json.loads((current/'summary.json').read_text())
            if stage=='inspect':ok=json.loads((current/'inputs.json').read_text())['ready']
            elif stage=='acquire':ok=summary['completed_acquisition']==120
            elif stage=='refine':
                if not summary['localization_gate']['pass']:
                    STAGE_RESULTS[stage]='not_executed_localization_gate'
                    print('定位门槛未过：未执行零参考回正与内容读取。');return
                ok=summary['completed_refinement']==120
            else:ok=summary['status'] in ('completed','completed_localization_gate_not_met')
            STAGE_RESULTS[stage]='completed' if ok else 'incomplete'
        except Exception as exc:
            STAGE_RESULTS[stage]='failed';print(stage,safe_text(exc))
        print('Stage:',stage,STAGE_RESULTS[stage])
    '''), md('## 1. 检查保存RGB、历史结果身份与只读哈希'), code("run_stage('inspect')"),
    md('## 2. 原视图盲定位：固定120条，不读取内容'), code("run_stage('acquire')"),
    md('## 3. 定位门槛通过后，才执行零参考回正与一次内容读取'), code("run_stage('refine')"),
    md('''
    ## 4. 结果
    先看抵消条件的身份/位置前二覆盖，再看完整链。全部姿态单独列出，保留未覆盖方向和控制响应。
    定位通过不是水印阳性；只有内容提供阳性证据。本轮不扩展通道、九区或生成新图。
    '''), code('''
    run_stage('report')
    from IPython.display import display,Markdown
    print('Stage execution:',STAGE_RESULTS)
    if (BASE/'latest_run.json').exists():
        RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
        s=json.loads((RUN/'summary.json').read_text())
        print('原视图盲定位结果目录：',RUN)
        print(json.dumps({k:v for k,v in s.items() if k not in ('comparison','missing_or_failed_acquisition','missing_or_failed_refinement')},ensure_ascii=False,indent=2))
        table=['|范围|臂|密钥|定位完成/计划|原/新top2|后端完成|原/新内容|原/新完整链|','|---|---|---|---:|---:|---:|---:|---:|']
        def shown(x):return '未执行' if x is None else str(x)
        for r in s['comparison']:
            vals=[r['scope'],r['arm'],r['detector_key'],str(r['acquired'])+'/'+str(r['planned']),
                str(r['baseline_top2_pose_coverage'])+'/'+str(r['top2_pose_coverage']),r['refined'],
                str(r['baseline_content_accept'])+'/'+shown(r['content_accept']),
                str(r['baseline_joint_pass'])+'/'+shown(r['joint_pass'])]
            table.append('|'+ '|'.join(map(str,vals))+'|')
        display(Markdown('\\n'.join(table)))
        print('acquisition/：全部候选、压缩分数网格与独立真值审计；readout/：仅门槛通过后生成。')
        print('paired_readout.csv：逐条件排名、误差与成本；localization_gate.json：定位门槛；comparison.csv：完整分组。')
        print('旧RGB及旧结果只读；未生成、未优化，画质结论不更新。本轮到此结束。')
    ''')]
    nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'name': 'python3', 'language': 'python'},
        'language_info': {'name': 'python', 'version': '3.12'}, 'accelerator': 'GPU', 'colab': {'name': NAME},
        'payload_sha256': hashlib.sha256(raw).hexdigest()})
    for i, cell in enumerate(nb.cells):
        cell.id = f'original-view-{i:02d}'
        if cell.cell_type == 'code': compile(cell.source, f'cell_{i}', 'exec')
    nbf.validate(nb); nbf.write(nb, REPO/'notebooks'/NAME)
    print(REPO/'notebooks'/NAME)

if __name__ == '__main__': build()
