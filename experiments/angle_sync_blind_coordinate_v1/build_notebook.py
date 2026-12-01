"""Build a self-contained, user-run Colab; no remote execution."""
import ast,base64,hashlib,json,textwrap,zlib
from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_BlindCoordinate_ABC_vs_ABReference_Colab.ipynb'
ROOT='/content/angle_sync_blind_coordinate_v1'
BASE='/content/drive/MyDrive/CEG-WM/angle-sync-blind-coordinate-v1'
def md(s):return nbf.v4.new_markdown_cell(textwrap.dedent(s).strip())
def code(s):return nbf.v4.new_code_cell(textwrap.dedent(s).strip()+'\n')

def build():
    old=nbf.read(REPO/'notebooks/CEG_WM_AngleSync_Direction_Tolerance_Colab.ipynb',4)
    encoded=next(n.value for n in ast.walk(ast.parse(old.cells[4].source)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>1000)
    files=json.loads(zlib.decompress(base64.b64decode(encoded)))
    # Reuse exact archived generation/readback assets, not the fixed-center ablation implementation.
    for name in ('run_fine.py','config.json','source_method.json','frozen_manifest.json'):
        (HERE/name).write_text(files[name])
    for name in ('common.py','geometry.py','assets.py','blind.py','run_coordinate.py','source_runtime.py','coordinate_config.json','gallery.py'):
        files[name]=(HERE/name).read_text()
    # The inherited reader modules need the frozen_strength tree, which is already embedded.
    raw=json.dumps(files,ensure_ascii=False).encode();payload=base64.b64encode(zlib.compress(raw,9)).decode()
    settings=old.cells[3].source.replace('/content/angle_sync_direction_tolerance_v1',ROOT).replace('/content/drive/MyDrive/CEG-WM/angle-sync-direction-tolerance-v1',BASE)
    review=old.cells[-1].source.replace("SOURCE/'blinded_review","RUN/'blinded_review").replace('==60','==40')
    cells=[md('''
    # 盲坐标同步：ABC方向标记 vs AB位置参考
    选择GPU → Run all，授权Drive和HF_TOKEN；全部代码内置，无需上传代码。
    新目录：`MyDrive/CEG-WM/angle-sync-blind-coordinate-v1/runs/`，旧结果只读。
    复用原12来源运行中的confirm01–04采样缓存；两路都重新从固定公开初始化优化。
    **本轮不是固定中心消融**：图像经旋转和偏心裁剪，检测器不知道真实位置、角度、实际写入身份。
    写入仍在CEG采样第18步后、剩余第19步前；冻结模型逐图优化，不是共享网络一次前向写入。
    '''),old.cells[1],md('''
    ## 固定比较、预算和盲读接口
    A：一个非中心标记携带原坐标身份AB和角度身份C，整组标记预旋转−C；另有零参考和内容。
    B：同一非中心位置写AB参考，不写额外C；同样保留零参考和内容。AB能力没有删除。
    **两路均为三个参数分量、两个空间窗口**；B的“参考链”含局部位置参考与原零点参考。
    原零点=(256,256)，两个公开候选位置=(128,128)/(384,128)；相对原零点身份为(−128,−128)/(128,−128)。
    A的公开字典含两位置×C=−10/+10；每张图只写一个标记。B的字典含两位置×C=0。
    实际位置和通道仅写入器/评价程序知道。读端可知道公开字典和512×512原坐标系，不能读取来源分配表。

    两路每来源16次更新、每次4写入分支/10读取视图；合计128次更新，不接续旧参数。
    两个24×24潜变量窗口的并集为1088个空间单元，重叠仅计一次；全部分量合成改动的L2
    除以该并集原潜变量L2≤0.048，并核对实际存储精度。单独臂沿用同一缩放系数。
    这是新布局的明确预算口径，不能把它与旧单窗0.048视作相同绝对扰动。
    圆形渐消支持用于避免首轮旋转切掉局部信号，A/B和所有密钥一致；不是继承旧画质/成功结论。
    MSE权重为0；PSNR仅作描述，不设相似度硬门槛。

    检测API只有RGB；实例绑定密钥及公共资产。全图8像素步长扫描候选。
    A扫描视角−20/−10/0/+10/+20，B扫描−10/0/+10，恢复角度范围统一为±12°。
    每路只保留两个几何候选；用零参考±2°/0.5°和局部平移搜索精调，再读取一次内容。
    不用内容选角、不用真值补候选；拒绝和歧义保留。每次回正从原受攻击RGB重新采样。
    A也要搜索位置和角度，**本轮不预设方向身份节省计算**；报告实际编码次数与耗时。
    每个主密钥条件再以一个独立错误主密钥重跑完整搜索；各读取bank另有32个未参与优化的错误码。
    排名不等于校准检测，搜索后的未写入/错误主密钥响应不能称为正式FPR。

    4来源×2路×5臂=40个输出文件；未写入图在两路重复，共4个独立宿主。
    5臂：局部标记、零参考、内容、全部共存、未写入；3种旋转+裁剪姿态×主/错误主密钥=240完整检测。
    攻击0°裁[16,0,512,480]；+10°裁[0,16,480,512]；−10°裁[24,8,512,488]；不缩放。
    三种姿态均保留零参考，但它不在观测中心；仅验证这三个姿态，不声称任意裁剪/连续角度覆盖。
    真值回正仅在盲读结束后诊断；分别报告身份、定位误差、角度、零参考位置、内容。
    不以真值诊断预先跳过困难盲读。工程失败/缺失保留分母。无九区、无自动扩展。
    '''),code(settings),code(f'''
    raw=zlib.decompress(base64.b64decode({payload!r}))
    assert hashlib.sha256(raw).hexdigest()=={hashlib.sha256(raw).hexdigest()!r}
    for name,text in json.loads(raw).items():
        path=ROOT/name
        if not path.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Unsafe embedded path')
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8')
    print('Read-only source:',SOURCE,'New output:',BASE)
    '''),md('''
    ## 环境与恢复
    写入需要旧运行的`cache.pt`、`complete.json`、`run.json`，其中私有条件仅用于写入最后一步。
    检测阶段仅加载VAE编码器，禁止访问这些缓存。无需旧Colab运行时或手工上传文件。
    固定模型版本/依赖；写入精度跟随缓存。不同环境形成独立结果身份。
    完整提交的更新可续跑；中断在预留更新与保存之间时保留失败，不暗中补跑超过16步。
    '''),old.cells[6],code('''
    STAGE_RESULTS={}
    def run_stage(stage):
        if not READY:STAGE_RESULTS[stage]='environment_unavailable';return
        if stage!='report' and any(x in ('failed','incomplete') for x in STAGE_RESULTS.values()):
            STAGE_RESULTS[stage]='skipped_after_engineering_failure';return
        env=os.environ.copy();env.update({'PYTHONUNBUFFERED':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','HF_HUB_DISABLE_TELEMETRY':'1'})
        cmd=[PYTHON,ROOT/'run_coordinate.py',stage,'--base',BASE,'--source',SOURCE]
        if VALIDATION_ONLY:cmd.append('--synthetic')
        try:
            run_command(cmd,BASE/(stage+'.log'),env)
            current=Path(json.loads((BASE/'latest_run.json').read_text())['root']);s=json.loads((current/'summary.json').read_text())
            if stage=='inspect':ok=json.loads((current/'inputs.json').read_text())['ready']==4
            elif stage=='write':ok=s['completed_updates']==128 and s['completed_output_images']==40
            elif stage=='read':ok=s['completed_detector_runs']==240
            else:ok=s['status']=='completed'
            STAGE_RESULTS[stage]='completed' if ok else 'incomplete'
        except Exception as exc:STAGE_RESULTS[stage]='failed';print(stage,safe_text(exc))
        print('Stage:',stage,STAGE_RESULTS[stage])
    '''),md('## 1. 只读输入检查'),code("run_stage('inspect')"),md('## 2. 两路固定初始化、各16步联合写入'),code("run_stage('write')"),
    md('## 3. 未知位置与方向的完整盲搜索；随后独立真值诊断'),code("run_stage('read')"),
    md('''
    ## 4. 固定分母与失败定位
    看共存臂主密钥的完整链，而非仅相关峰：身份正确、标记/原点误差≤4px、角度误差≤0.5°、内容严格第一。
    这些是开发诊断阈值，不是已验证精度容限。内容是否实际恢复也单独报告。
    真值仍不可读→先处理共存写入；真值可读而盲读失败→查身份、定位和精调；两路都可用→比较成本、画质及控制响应。
    单个增益不自动胜出；不按图挑方案。结果完整不等于科学通过。
    '''),code('''
    run_stage('report')
    from IPython.display import display,Markdown,Image as DisplayImage
    print('Stage execution:',STAGE_RESULTS)
    if (BASE/'latest_run.json').exists():
        RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root']);summary=json.loads((RUN/'summary.json').read_text())
        print('盲坐标对照结果目录：',RUN)
        print(json.dumps({k:v for k,v in summary.items() if k not in ('comparison','missing_or_failed')},ensure_ascii=False,indent=2))
        table=['|方案|臂|密钥|完成/12|内容接受|完整链|位置身份正确|真值内容|平均VAE编码|平均秒|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for r in summary['comparison']:
            vals=[r[k] for k in ('variant','arm','detector_key','completed','content_accept','joint_chain_success','site_correct','oracle_content_pass','mean_encodes','mean_seconds')]
            table.append('|'+ '|'.join(str(round(x,3)) if isinstance(x,float) else str(x) for x in vals)+'|')
        display(Markdown('\\n'.join(table)))
        print('paired_readout.csv含逐图误差/排名/分差；readout/含全部候选、参考曲线及真值诊断。')
        print('comparison.csv、quality.csv、blinded_review.zip。两路未写入图为重复宿主，不合并为8独立来源。')
    '''),md('''
    ## 5. 全部40图匿名画质复核（10页）
    全图及两个候选位置、原点三个窗口均显示，避免只看中心漏掉局部伪影，也不通过裁图标签泄露实际写入位置。
    允许合理细节变化；检查自然性、提示词、网格、虚影、色块、接缝。预览文字不是已完成画质复核。
    `show_review_page(2)`翻页；`record_quality('Image_001','pass','具体观察')`记录人工判断。
    '''),code(review)]
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
       'language_info':{'name':'python','version':'3.12'},'accelerator':'GPU','colab':{'name':NAME},'payload_sha256':hashlib.sha256(raw).hexdigest()})
    for i,cell in enumerate(nb.cells):
        cell.id=f'blind-coordinate-{i:02d}'
        if cell.cell_type=='code':compile(cell.source,f'cell_{i}','exec')
    nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME);print(REPO/'notebooks'/NAME)

if __name__=='__main__':build()
