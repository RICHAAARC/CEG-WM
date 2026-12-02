import ast,base64,hashlib,json,textwrap,zlib
from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_BlindCoordinate_Crop_Search_Check_Colab.ipynb'
ROOT='/content/angle_sync_coordinate_check_v1'
BASE='/content/drive/MyDrive/CEG-WM/angle-sync-coordinate-check-v1'
SOURCE='/content/drive/MyDrive/CEG-WM/angle-sync-blind-coordinate-v1/runs/26ab62de3183517a44f6'
def md(s):return nbf.v4.new_markdown_cell(textwrap.dedent(s).strip())
def code(s):return nbf.v4.new_code_cell(textwrap.dedent(s).strip()+'\n')

def build():
    old=nbf.read(REPO/'notebooks/CEG_WM_BlindCoordinate_ABC_vs_ABReference_Colab.ipynb',4)
    encoded=next(n.value for n in ast.walk(ast.parse(old.cells[4].source)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>1000)
    frozen_raw=zlib.decompress(base64.b64decode(encoded));files=json.loads(frozen_raw)
    identity={'notebook':'CEG_WM_BlindCoordinate_ABC_vs_ABReference_Colab.ipynb','payload_sha256':hashlib.sha256(frozen_raw).hexdigest(),
        'python_sha256':{name:hashlib.sha256(text.encode()).hexdigest() for name,text in files.items() if '/' not in name and name.endswith('.py')}}
    (HERE/'frozen_payload_identity.json').write_text(json.dumps(identity,indent=2)+'\n')
    for name in ('readers.py','run_check.py','bootstrap.py','frozen_payload_identity.json'):files[name]=(HERE/name).read_text()
    raw=json.dumps(files,ensure_ascii=False).encode();payload=base64.b64encode(zlib.compress(raw,9)).decode()
    settings=old.cells[3].source.replace('/content/angle_sync_blind_coordinate_v1',ROOT).replace('/content/drive/MyDrive/CEG-WM/angle-sync-blind-coordinate-v1',BASE)
    settings=settings.replace('/content/drive/MyDrive/CEG-WM/angle-sync-strength-confirm-v1/runs/e83a4c494a1696d0831a',SOURCE)
    cells=[md('''
    # 保存RGB核验：裁剪、候选获取、角度与平移精调
    GPU → Run all，授权Drive与HF_TOKEN。全部代码内置，无需上传文件或保留旧运行时。
    输入为盲坐标实验 `26ab62de3183517a44f6` 的40张保存RGB及240条既有结果。
    **不生成、不优化、不读取私有潜变量缓存**；只加载原版VAE编码器，旧输入只读。
    新目录：`MyDrive/CEG-WM/angle-sync-coordinate-check-v1/runs/`。
    '''),old.cells[1],md('''
    ## 本轮只回答三个问题
    1. 裁剪是否损伤读取：比较同一保存RGB旋转后、不裁剪与偏心裁剪的已知姿态读出。
       仅共存臂主密钥24条件；标记/零参考/内容分别报告。真值只用于诊断，不计作盲成功。
       CPU同时检查圆形支持区、完整192像素方窗与原零点坐标；圆形保留不保证最终RGB所有水印效应保留。
    2. 为什么候选漏检：原扫描原样重放，保存最近8像素网格的身份排名、候选截断前/后名次及top2/top8覆盖。
       另外24条件用真值位置消除亚网格平移误差，仅作VAE相位诊断。
       **top8只是覆盖率统计，未扩成新的盲检测器**；不按真值挑候选。
    3. 是否先选角过早：保留原top2候选、角度±2°/0.5°、位置范围、密钥和排名判据；
       新读法在每个角度上先完成原25点平移细搜索，再用零参考分差选角，最后读一次内容。
       原读法仅在预选角度做25点细搜索。两路都拒绝角度边界峰，不以放宽判据制造提升。

    ABC和AB_reference两种写入路线、五种臂、三种姿态、主/独立错误主密钥全部保留。
    240条件均比较旧读法与新精调；缺失/失败保留。主密钥未写入与错误主密钥响应分别报告。
    新精调最多473/471次VAE编码（ABC/B），旧读法最多73/71次；它是机制核验，不预设效率提升。
    同一条件共享一次盲扫描；报告实际额外成本与加回扫描成本后的单独运行成本。
    已知姿态/相位探针每条件另需5次编码，单独计费，不混入盲检测收益或成本。
    旧结果逐分数与决策复核；跨设备差异超过1e−5会明确标记，不改容差或按图挑版本。
    排名仍不是校准FPR，不新增九区，不自动实施下一阶段。
    '''),code(settings),code(f'''
    raw=zlib.decompress(base64.b64decode({payload!r}))
    assert hashlib.sha256(raw).hexdigest()=={hashlib.sha256(raw).hexdigest()!r}
    for name,text in json.loads(raw).items():
        path=ROOT/name
        if not path.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Unsafe payload path')
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8')
    print('Read-only source:',SOURCE,'New output:',BASE)
    '''),md('## 环境：仅使用VAE编码器；环境改变形成独立结果身份'),old.cells[6],code('''
    STAGE_RESULTS={}
    def run_stage(stage):
        if not READY:STAGE_RESULTS[stage]='environment_unavailable';return
        if stage!='report' and any(x in ('failed','incomplete') for x in STAGE_RESULTS.values()):
            STAGE_RESULTS[stage]='skipped_after_failure';return
        env=os.environ.copy();env.update({'PYTHONUNBUFFERED':'1','HF_HUB_DISABLE_TELEMETRY':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8'})
        cmd=[PYTHON,ROOT/'run_check.py',stage,'--source',SOURCE,'--base',BASE]
        if VALIDATION_ONLY:cmd.append('--synthetic')
        try:
            run_command(cmd,BASE/(stage+'.log'),env)
            run=Path(json.loads((BASE/'latest_run.json').read_text())['root']);s=json.loads((run/'summary.json').read_text())
            ok=json.loads((run/'inputs.json').read_text())['ready'] if stage=='inspect' else s['status']=='completed'
            STAGE_RESULTS[stage]='completed' if ok else 'incomplete'
        except Exception as exc:STAGE_RESULTS[stage]='failed';print(stage,safe_text(exc))
        print('Stage:',stage,STAGE_RESULTS[stage])
    '''),md('## 1. 核对输入身份、全部文件和裁剪坐标'),code("run_stage('inspect')"),
    md('## 2. 重放与只读核验；已完成/失败条件均保留，续跑不改旧条目'),code("run_stage('read')"),
    md('''
    ## 3. 决策依据
    裁剪前后真值读出下降，才支持裁剪损伤；仅凭圆形支持区保留不能排除它。
    最近网格失败而真值相位对齐恢复，支持空间网格/编码相位问题，但尚非盲定位成功。
    正确候选在top8而不在top2，仅说明截断影响，不把top8覆盖率充当检出率。
    新精调须同时看内容新增/损失、位置/角度误差、全搜索控制响应及成本。
    如果错误主密钥/未写入接受增加，不自动接受更高的正样本成功率。
    旧分数重放不一致须先解释，不能将数值漂移归因于方法提升。
    '''),code('''
    run_stage('report')
    from IPython.display import display,Markdown
    print('Stage execution:',STAGE_RESULTS)
    if (BASE/'latest_run.json').exists():
        RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root']);s=json.loads((RUN/'summary.json').read_text())
        print('保存RGB核验结果目录：',RUN)
        print(json.dumps({k:v for k,v in s.items() if k not in ('comparison','missing_or_failed')},ensure_ascii=False,indent=2))
        table=['|写入|臂|密钥|完成/12|原内容|新内容|新增/损失|原完整链|新完整链|原/新平均编码数|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for r in s['comparison']:
            counts='/'.join(str(round(r[k],1)) if r[k] is not None else '?' for k in ('baseline_mean_encodes','joint_mean_encodes'))
            vals=[r['variant'],r['arm'],r['detector_key'],r['completed'],r['baseline_content_pass'],r['joint_content_pass'],str(r['content_gains'])+'/'+str(r['content_losses']),r['baseline_joint_pass'],r['joint_joint_pass'],counts]
            table.append('|'+ '|'.join(map(str,vals))+'|')
        display(Markdown('\\n'.join(table)))
        print('crop_geometry.json：名义支持区与原零点；crop_readability.csv：裁剪前后真值读出；acquisition.csv：网格/截断诊断。')
        print('paired_readout.csv：逐条件配对；readout/：参考曲线、排名、分差、重放误差与独立诊断成本。')
        print('源RGB未改变，不新增画质通过声明。本轮到此结束。')
    ''')]
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','name':'python3','language':'python'},
        'language_info':{'name':'python','version':'3.12'},'accelerator':'GPU','colab':{'name':NAME},'payload_sha256':hashlib.sha256(raw).hexdigest()})
    for i,c in enumerate(nb.cells):
        c.id=f'coordinate-check-{i:02d}'
        if c.cell_type=='code':compile(c.source,f'cell_{i}','exec')
    nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME);print(REPO/'notebooks'/NAME)

if __name__=='__main__':build()
