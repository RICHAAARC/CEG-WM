"""Embedded, upload-free worker payload; no remote branch dependency at execution time."""
import ast,base64,hashlib,json,textwrap,zlib
from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_AngleSync_FourRoutes_RLWC_MemoryFix_Colab.ipynb'
def md(x):return nbf.v4.new_markdown_cell(textwrap.dedent(x).strip())
def code(x):return nbf.v4.new_code_cell(textwrap.dedent(x).strip()+'\n')
def build():
    source_a=(HERE.parent/'angle_sync_stage_a_v1/stage_a.py').read_text(encoding='utf-8')
    tree=ast.parse(source_a)
    modules=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='MODULES' for t in n.targets))
    files={n:(HERE/n).read_text(encoding='utf-8') for n in ('core.py','runtime.py','run.py','config.json')}
    files.update({'stage_a.py':source_a,'stage_b.py':(HERE.parent/'angle_sync_stage_b_v1/stage_b.py').read_text(encoding='utf-8'),
        'stage_b_config.json':(HERE.parent/'angle_sync_stage_b_v1/config.json').read_text(encoding='utf-8'),
        'scene_roster.py':(HERE.parent/'angle_sync_universal_v1/roster.py').read_text(encoding='utf-8')})
    files.update({'cegwm/'+n:(REPO/'src/cegwm'/n).read_text(encoding='utf-8') for n in modules})
    raw=json.dumps(files,ensure_ascii=False).encode();payload=base64.b64encode(zlib.compress(raw,9)).decode()
    old=nbf.read(REPO/'notebooks/CEG_WM_AngleSync_StageB_SeparateAngles_Colab.ipynb',as_version=4)
    setup=old.cells[2].source.replace('/content/angle_sync_stage_b_v1','/content/angle_sync_four_v1').replace('CEG-WM/angle-sync-stage-b-v1/runs','CEG-WM/angle-sync-four-routes-v1')
    setup=setup.replace('READY = False',"os.environ.update({'USE_TF':'0','USE_FLAX':'0','TOKENIZERS_PARALLELISM':'false'})\nREADY = False",1)
    setup=setup.replace('    try:\n        for line in process.stdout:', '''    import time
    def process_record(state):
        record={'state':state,'pid':process.pid,'time':time.time(),'returncode':process.poll()}
        if log:
            with open(str(log)+'.process.jsonl','a',encoding='utf-8') as f:f.write(json.dumps(record)+'\\n')
    process_record('started')
    try:
        for line in process.stdout:''')
    setup=setup.replace('        if process.wait():\n            raise RuntimeError("Worker failed; inspect the redacted output and saved progress.json.")', '''        returncode=process.wait()
        if returncode:
            signal_name=''
            if returncode<0:
                import signal
                signal_name=' ('+signal.Signals(-returncode).name+')'
            raise RuntimeError(f'Worker exited with return code {returncode}{signal_name}; inspect stage log and preparation_progress.json. A signal alone does not prove OOM.')''')
    setup=setup.replace('    finally:\n        if output:', "    finally:\n        process_record('exited')\n        if output:")
    setup+='\nSOURCE=Path("/content/drive/MyDrive/CEG-WM/angle-sync-stage-b-v1/runs/bbc0aff48318fe805c79")\n'
    env=old.cells[6].source.replace('    from google.colab import drive\n    drive.mount("/content/drive")\n','')
    cells=[md('''
    # 四线快速可行性验证：R / L / W / C — 分段加载修复版

    本版调整准备阶段的加载顺序以减少峰值内存；三个文本编码器逐个加载、缓存后释放，再加载生成器。
    不删除T5、不量化权重、不改分辨率、采样、写入、训练预算或评价规则。关闭无关TensorFlow/Flax导入。
    保留旧失败运行 `d9eca06be5ef087f8b7c`；本版代码身份不同，自动建立独立结果目录。同一运行时的模型下载缓存继续复用。

    **独立新实验；不覆盖 A、B、B1 或之前两个 Notebook。** Run all 将运行四条路线；各路线失败独立记录，其余路线继续。
    四线按阶段顺序使用一张 GPU，不需要四个 GPU。所有代码已内置，无需上传代码、克隆仓库或手工拼装模块。

    需要已获 SD3.5 Medium 权限的 Hugging Face 账户及 Colab Secret `HF_TOKEN`。
    先选择 GPU，Run all 并授权挂载 Drive。R 读取已有 B 目录；其余路线会生成新缓存并优化/训练。
    **这是固定预算的快速研究试验，不承诺几分钟完成。** Notebook 打印 GPU 容量并记录实际耗时/峰值显存，不自动降分辨率或改变预算。
    若运行时容量不足，该阶段保留失败与进程退出码；缺少训练缓存时L标为未执行，不输出虚假的零成功率。
    '''),code('''
    from google.colab import drive
    drive.mount('/content/drive')
    '''),md('''
    ## 固定范围与成本

    |路线|具体改变|预算与成本|
    |---|---|---|
    |R|空提示 CFG1 的流模型近似反演；恢复到 callback18 后的 sigma，再用原局部相关读取|已有 B 的312条件；每图固定4次去噪网络评估；无训练、无逐图优化、无新生成|
    |W|原 step18 的宿主感知扰动，梯度经过剩余1步→VAE解码→旋转→VAE读取|4开发来源×3身份×16次逐图更新；每个身份的正向/预旋转共用一个优化方向；所有补偿计入0.012|
    |C|24个带限平面波、圆形余弦支持窗；直接旋转解析坐标，无预旋转插值|无训练/优化；每来源6臂；频率0.16–0.32 cycles/latent-pixel，匹配频带读取；一个固定候选|
    |L|冻结VAE，训练共享局部嵌入器和RGB读取器；同时训练固定HF写入＋RGB读取器对照|32训练、4新开发＋4旧开发、12留出；每臂400次更新，batch1；最终检查点，测试单次前向|

    共同范围：512图像、中心192像素窗口（latent24×24）、三个身份对应−10°/0°/+10°、13个攻击角度。
    分别写入通道，不叠加、不做九区、xy搜索、回正或内容链重判。LF/HF联合检测及SyncSeal关闭；原HF仅作为固定载波基线复用。
    W/C沿原20步采样的callback18写入；L在最后latent解码前写入。均设局部相对L2≤0.012，但跨写入时刻不能仅凭同数值声称画质等价。

    **C仍是探索候选，不是已证实的历史问题修复。** 它同时改变载波频谱和对应读取频带，不能解释为纯写入单因素归因。
    **L读取三种训练过的身份＋背景类，不是任意比特载荷解码。** 32错误密钥比较只适用于R/W/C；最终表保留此区别。
    '''),code(setup),md('''
    ## 内置代码与独立目录
    固定来源B只读。新结果：`MyDrive/CEG-WM/angle-sync-four-routes-v1/runs/<运行身份>/`。
    writer缓存含生成端latent和提示嵌入，只供写入端使用；读取器不接收这些私有信息。
    同一环境和代码重新Run all会复用完整条件、缓存及检查点；环境改变建立新运行身份，避免混用。
    '''),code(f'''
    raw=zlib.decompress(base64.b64decode({payload!r}))
    for name,source_text in json.loads(raw).items():
        target=ROOT/name
        if not target.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Unsafe embedded path')
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(source_text,encoding='utf-8')
    print('Embedded code ready; source B remains read-only:',SOURCE)
    print('Independent output:',BASE)
    '''),md('''
    ## 环境与权限
    沿用固定diffusers/transformers/accelerate版本；不升级Colab的PyTorch。模型权重共享下载缓存。
    新生成缓存逐个加载三个文本编码器，直接流式加载到GPU；全部释放后才加载去噪器。未在本地执行真实GPU容量验证。
    R/W/C另用冻结去噪器；L训练进程只加载冻结VAE与小网络。
    '''),code(env),code('''
    STAGE_RESULTS={}
    def run_stage(stage):
        if not READY:
            STAGE_RESULTS[stage]='environment_unavailable'
            print('SKIPPED',stage,'because environment is unavailable')
            return
        env=os.environ.copy()
        env.update({'PYTHONUNBUFFERED':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','TOKENIZERS_PARALLELISM':'false','HF_HUB_DISABLE_TELEMETRY':'1'})
        command=[PYTHON,ROOT/'run.py',stage,'--source',SOURCE,'--base',BASE]
        if VALIDATION_ONLY:command.append('--synthetic')
        try:
            run_command(command,BASE/(stage+'.log'),env)
            current=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
            summary=json.loads((current/'summary.json').read_text())
            if stage=='public':
                ok=(current/'public/empty.pt').exists()
            elif stage=='prepare':
                ok=summary['completed_source_caches']==summary['planned_generated_source_caches']
            elif stage=='report':
                ok=True
            else:
                route_names={'R':('R_original','R'),'CW':('CW_original','C','W'),'L':('L_fixed','L')}[stage]
                ok=all(r['status']=='completed' for r in summary['routes'] if r['route'] in route_names)
            STAGE_RESULTS[stage]='report_written' if stage=='report' else ('completed' if ok else 'incomplete_check_failures')
            print('Stage status:',stage,STAGE_RESULTS[stage])
        except Exception as error:
            STAGE_RESULTS[stage]='failed'
            print('Stage failed:',stage,safe_text(error),'Other independent stages will continue. See saved failure records.')
        # KeyboardInterrupt is deliberately not swallowed: manual stop terminates the child process.
    '''),md('''
    ## R：已有图像的固定预算反演读取
    先准备唯一公共空条件，不生成图片。FlowMatchEuler的实际sigma由B调度器配置恢复，固定两次显式中点步（4次模型评估）。
    不使用原提示词、真攻击角、原latent；不是原条件轨迹的精确逆。
    R与同一运行时下的R_original配对。旧B分数复现误差另报，不放宽旧容差。
    '''),code("run_stage('public')\nrun_stage('R')"),md('''
    ## 准备共享来源缓存
    固定52来源各生成一次：32训练、4新开发、12留出、4旧开发。
    训练/开发/留出的提示场景和seed分开；都来自同一生成器，不声称跨生成器泛化。
    L训练只读32训练来源；生成测试缓存不会把它用于训练。旧B的RGB不改写。
    '''),code("run_stage('prepare')"),md('''
    ## W 与 C：采样内写入对照
    共享新缓存的同一step18状态和干净解码。CW_original复用原HF写入。
    W用8个独立训练错误密钥，不将最终32个错误密钥用于优化；每身份固定16次更新，没有测试后重试。
    优化中旋转采用可微bicubic及量化直通近似，最终评价一律保存PNG后使用原PIL旋转。两者差异保留为现实检验。
    C直接计算旋转载波坐标，不再对原载波做bicubic预旋转。C使用自己的匹配频带相关读出。
    '''),code("run_stage('CW')"),md('''
    ## L：共享一次写入与RGB读取
    两臂使用相同训练来源、更新次数、随机身份/方向序列和读取器结构。
    身份独立于图像和预旋转角；训练包含正向身份、错误方向和未写入背景，避免把旋转不变身份读取误当方向恢复。
    同身份的正向/预旋转在测试时共用一次生成的规范方向，测试中无适配。
    旧4图只作开发对照，12张留出图单独报告。400步是快速预算，失败不能直接证明充分训练也不可行。
    '''),code("run_stage('L')"),md('''
    ## 汇总四线结果
    主比较指标为三个候选身份中的峰位置、身份第一及联合结果。R/W/C另报35身份排名和未写入超过32错误密钥次数。
    L必须同时查看背景类：身份只在3类中排第一但输给背景，不算有效读取；另报未写入被分成身份的条件数。
    这些未写入统计均不等于已校准FPR，R/W/C与L的分数不能直接比较大小。
    R使用历史B图像；W/C/L使用新缓存，跨路线只作开发对照，方法增益必须对照各自匹配基线。

    输出：`summary.json`、`comparison.csv`、`curves.json`、`readout.csv`、每图PNG/画质/读取记录、W/L检查点与损失、阶段耗时/显存。
    所有缺失和失败保留在原分母。没有自动赢家、自动调参、自动后续阶段。
    '''),code('''
    run_stage('report')
    from IPython.display import display,Image as DisplayImage
    print('Stage execution:',STAGE_RESULTS)
    if (BASE/'latest_run.json').exists():
        RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
        print('四线结果目录：',RUN)
        if (RUN/'comparison.csv').exists():
            import csv
            rows=list(csv.DictReader((RUN/'comparison.csv').open()))
            for row in rows:
                print({k:row.get(k) for k in ['route','split','status','completed_conditions','planned_nonzero_curves','peak_correct','joint_peak_rank3','joint_peak_rank35','L_joint_peak_rank3_beats_background','unmarked_beats_32wrong','L_unmarked_argmax_not_background']})
        if (RUN/'comparison.png').exists():display(DisplayImage(filename=str(RUN/'comparison.png')))
        print('完整汇总：',RUN/'summary.json')
        print('到此结束：四线分开报告；没有叠加三通道、回正或九区扩展。')
    ''')]
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12'},'accelerator':'GPU','colab':{'name':NAME},'payload_sha256':hashlib.sha256(raw).hexdigest()})
    for i,cell in enumerate(nb.cells):
        cell.id=f'four-{i:02d}'
        if cell.cell_type=='code':compile(cell.source,f'cell_{i}','exec')
    nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME);print(REPO/'notebooks'/NAME)
if __name__=='__main__':build()
