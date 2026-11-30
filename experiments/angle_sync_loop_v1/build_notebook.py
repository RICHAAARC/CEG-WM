"""Independent, self-contained C0/C1 notebook; original four-route assets frozen verbatim."""
import ast,base64,hashlib,json,textwrap,zlib
from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_AngleSync_C0_C1_LimitedLoop_Colab.ipynb'
BASE='/content/drive/MyDrive/CEG-WM/angle-sync-limited-loop-v1'
ROOT='/content/angle_sync_loop_v1'
SOURCE='/content/drive/MyDrive/CEG-WM/angle-sync-w-confirm-v1/runs/5ca70e5954cbfb467115'
def md(x):return nbf.v4.new_markdown_cell(textwrap.dedent(x).strip())
def code(x):return nbf.v4.new_code_cell(textwrap.dedent(x).strip()+'\n')

def build():
    old=nbf.read(REPO/'notebooks/CEG_WM_AngleSync_FourRoutes_RLWC_MemoryFix_Colab.ipynb',as_version=4)
    packed=next(c.source for c in old.cells if c.cell_type=='code' and c.source.startswith('raw=zlib.decompress'))
    encoded=next(n.value for n in ast.walk(ast.parse(packed)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>1000)
    frozen_raw=zlib.decompress(base64.b64decode(encoded));frozen=json.loads(frozen_raw)
    files={'frozen/'+name:text for name,text in frozen.items()}
    files.update({name:(HERE/name).read_text(encoding='utf-8') for name in ('run_loop.py','config.json')})
    raw=json.dumps(files,ensure_ascii=False).encode();payload=base64.b64encode(zlib.compress(raw,9)).decode()
    setup=next(c.source for c in old.cells if c.cell_type=='code' and 'def run_command(' in c.source)
    setup='\n'.join(line for line in setup.splitlines() if not line.startswith('SOURCE='))
    setup=setup.replace('/content/angle_sync_four_v1',ROOT).replace('/content/drive/MyDrive/CEG-WM/angle-sync-four-routes-v1',BASE)
    setup+='\nSOURCE=Path('+repr(SOURCE)+')\n'
    env=next(c.source for c in old.cells if c.cell_type=='code' and 'packages = [' in c.source)
    cells=[md('''
    # C0/C1：单位置、有限候选的「读取→回正→内容读取」

    **选择GPU，Run all，授权Drive并使用已有HF_TOKEN即可。代码全部内置，无需上传代码。**
    已配置读取W复核 `5ca70e5954cbfb467115` 的前4个来源（new01–new04），不按结果选图。
    需要该目录中的step18缓存和+10°的16步W检查点完整保留；旧目录只读。
    输出独立保存至 `MyDrive/CEG-WM/angle-sync-limited-loop-v1/runs/`。

    先做C0共存与真值回正诊断；四来源全部通过后才做C1盲候选闭环。
    **C0失败会自动跳过C1并输出原因，这是预定停止条件。不会自动加预算、优化步数或改方案。**
    '''),code("from google.colab import drive\ndrive.mount('/content/drive')"),md('''
    ## 固定配置与本轮问题

    - 复用既有W的+10°规范方向，预旋转−10°；加入原0°参考和独立密钥的局部HF内容载波。
    - 每个方向先单位化，以1:1:1相加，再共同投影到**一份总局部相对L2≤0.012**；不是每部分各用0.012。
    - 五臂：同步单独、零参考单独、内容单独、三者共存、未写入。单独臂使用共存时相同的分量系数。
    - 原512×512图、中心latent24×24窗口、step18写入、余下1步采样、VAE重编码相关读取器不变。
    - 不执行新20步生成、不追加逐图优化、不训练共享模型。只从缓存重放最后1步并解码，产出20张对照图。
    - 固定攻击0°、+10°、+9°、+11°，PIL bicubic、固定画布、灰填充不变。C0共80条件，C1至多80条件。

    本轮的三部分是「一个非零同步通道＋零参考＋内容」，并未叠加全部三角度通道，也没有九区或xy定位。
    零参考是方向性载波，不是已经解码出的坐标比特。内容采用独立密钥HF相关统计，
    只验证归属统计恢复，不宣称任意消息比特恢复；正式LF/HF内容链及历史阈值保持原样。
    共存后各分量强度降低，本轮不能继承原W单独写入的成功结果。
    '''),code(setup),code(f'''
    raw=zlib.decompress(base64.b64decode({payload!r}))
    for name,text in json.loads(raw).items():
        path=ROOT/name
        if not path.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Unsafe embedded path')
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8')
    print('Independent loop worker ready; source is read-only:',SOURCE)
    '''),md('''
    ## 环境与执行
    保留固定依赖和Colab PyTorch；使用原SD3.5权重。写入进程只加载生成器与VAE，不加载文本编码器。
    C0/C1进程仅加载VAE。阶段日志记录退出码、耗时和峰值分配显存；容量不足记录失败，不自动降规格。
    完整输出可续接。已落盘的失败读取保留，不隐式重试至成功。
    '''),code(env),code('''
    STAGE_RESULTS={}
    def run_stage(stage):
        if not READY:
            STAGE_RESULTS[stage]='environment_unavailable';return
        if stage!='report' and any(STAGE_RESULTS.get(s) in ('failed','incomplete') for s in STAGE_RESULTS):
            STAGE_RESULTS[stage]='skipped_after_engineering_failure';return
        env=os.environ.copy()
        env.update({'PYTHONUNBUFFERED':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','TOKENIZERS_PARALLELISM':'false','HF_HUB_DISABLE_TELEMETRY':'1'})
        command=[PYTHON,ROOT/'run_loop.py',stage,'--base',BASE,'--source',SOURCE]
        if VALIDATION_ONLY:command.append('--synthetic')
        try:
            run_command(command,BASE/(stage+'.log'),env)
            current=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
            s=json.loads((current/'summary.json').read_text())
            if stage=='inspect':ok=all(x['status']=='ready' for x in json.loads((current/'inputs.json').read_text())['sources'])
            elif stage=='write':ok=s['completed_output_images']==20
            elif stage=='precheck':ok=s['precheck']['completed_cases']==80
            elif stage=='blind':ok=s['blind']['status'] in ('completed','skipped_by_precheck')
            else:ok=s['source_integrity'].get('unchanged',False)
            STAGE_RESULTS[stage]='completed' if ok else 'incomplete'
            if stage=='precheck' and ok and not s['precheck']['gate_pass']:STAGE_RESULTS[stage]='completed_C0_stop'
            if stage=='blind' and ok:STAGE_RESULTS[stage]=s['blind']['status']
        except Exception as error:
            STAGE_RESULTS[stage]='failed';print('Stage failed:',stage,safe_text(error))
        print('Stage status:',stage,STAGE_RESULTS[stage])
    '''),md('''
    ## 1. 检查旧输入，只读
    固定前4来源，检查16步记录、张量可读性和方法配置，记录输入一致性。
    不补生成缺失来源，不从后面的成功来源替换。
    '''),code("run_stage('inspect')"),md('''
    ## 2. 固定预算下的五臂
    复用已优化方向；全部补偿和三部分载波都计入同一预算。
    输出每个来源的实际预算、三个单位方向的相关矩阵、共同缩放系数及画质。
    '''),code("run_stage('write')"),md('''
    ## 3. C0：分量、共存与真值回正上限
    先检验分量在分配强度下能读，再检验共存后0°参考/内容可读、+10°同步在固定top2候选内，
    以及真角度回正后的参考/内容可读。4/4来源均须满足，16/16画质对照须过原筛查（全图PSNR≥38、局部≥32）。
    同步只承担候选提出，不要求战胜全部错误密钥；零参考要求在原35密钥中严格第一，内容要求在独立33密钥中严格第一。
    并列不通过。所有原始分数保留；这些排名仅为未校准的开发诊断。
    真角度仅用于oracle对照，不进入盲读接口。±1°单独报告，不用它们调参或挑来源。
    '''),code("run_stage('precheck')"),md('''
    ## 4. C1：最多两个盲候选
    第一次读取仅以3个实际几何身份分数提出top2角度（−10/0/+10，固定排序和并列规则）。
    每个候选从同一张原始受攻击图独立逆转，零参考筛选；恰好一个候选通过才选角，两个通过保留歧义，零个通过拒绝。
    **内容只在选角结束后读取，不能参与选择或反复试到过检。**
    比较不回正、盲回正、真值回正三条路径；内容密钥、读取器、预处理及诊断判定相同。
    '''),code("run_stage('blind')"),md('''
    ## 5. 固定比较与停止
    名义闭环支持条件：共存臂0°和+10°各4/4正确选角且内容可读；+10°至少1例比直接读取新增恢复；
    同步单独/参考单独/未写入负对照没有新增内容排名通过，错误密钥top1诊断总数不增加。
    +9/+11°另外报告角度残差与内容收益，不把离散通道正确等同于精确回正。

    未校准的排名不是FPR；两次读取统计相关，不将通过概率相乘。只有4个开发来源，不代表泛化完成。
    错误密钥top1只是竞争诊断，不能代替独立错误归属校准；拒绝/歧义计入固定分母。
    输出 `summary.json`、`comparison.csv`、`paired_readout.csv`、`quality.csv`、逐条件JSON、原图/攻击图/回正图、阶段成本日志。
    视觉质量仍待人工审查。运行结束不自动改W目标、不扩展三通道或九区。
    '''),code('''
    run_stage('report')
    print('Stage execution:',STAGE_RESULTS)
    if (BASE/'latest_run.json').exists():
        RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
        summary=json.loads((RUN/'summary.json').read_text())
        print('有限闭环结果目录：',RUN)
        print(json.dumps({k:v for k,v in summary.items() if k!='comparison'},ensure_ascii=False,indent=2))
        print('逐臂对照：')
        for row in summary['comparison']:print(row)
        print('到此结束。C0失败时C1自动跳过；旧W输入只读，没有追加优化或扩展实验。')
    ''')]
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python','version':'3.12'},'accelerator':'GPU','colab':{'name':NAME},
        'payload_sha256':hashlib.sha256(raw).hexdigest(),'frozen_four_route_payload_sha256':hashlib.sha256(frozen_raw).hexdigest()})
    for i,c in enumerate(nb.cells):
        c.id=f'loop-{i:02d}'
        if c.cell_type=='code':compile(c.source,f'cell_{i}','exec')
    nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME);print(REPO/'notebooks'/NAME)
if __name__=='__main__':build()
