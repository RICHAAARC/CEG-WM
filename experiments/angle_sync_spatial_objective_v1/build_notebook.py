import ast,base64,hashlib,json,textwrap,zlib
from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_SpatialCompetition_2x2_Development_Colab.ipynb'
ROOT='/content/angle_sync_spatial_objective_v1';BASE='/content/drive/MyDrive/CEG-WM/angle-sync-spatial-objective-v1'
def md(s):return nbf.v4.new_markdown_cell(textwrap.dedent(s).strip())
def code(s):return nbf.v4.new_code_cell(textwrap.dedent(s).strip()+'\n')

def build():
    prior=nbf.read(REPO/'notebooks/CEG_WM_BlindCoordinate_OriginalView_Gated_Colab.ipynb',4)
    encoded=next(n.value for n in ast.walk(ast.parse(prior.cells[4].source)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>1000)
    frozen=zlib.decompress(base64.b64decode(encoded));files=json.loads(frozen)
    identity={'previous_payload_sha256':hashlib.sha256(frozen).hexdigest(),
        'frozen_writer_sha256':hashlib.sha256(files['run_coordinate.py'].encode()).hexdigest(),
        'frozen_refiner_sha256':hashlib.sha256(files['readers.py'].encode()).hexdigest(),
        'frozen_phase_reader_sha256':hashlib.sha256(files['phase_reader.py'].encode()).hexdigest(),
        'frozen_original_reader_sha256':hashlib.sha256(files['original_reader.py'].encode()).hexdigest()}
    (HERE/'spatial_frozen_identity.json').write_text(json.dumps(identity,indent=2)+'\n',encoding='utf-8')
    for n in ('spatial_bootstrap.py','spatial_config.json','spatial_writer.py','spatial_reader.py','run_spatial.py','spatial_gallery.py','spatial_frozen_identity.json'):
        files[n]=(HERE/n).read_text(encoding='utf-8')
    raw=json.dumps(files,ensure_ascii=False).encode();payload=base64.b64encode(zlib.compress(raw,9)).decode()
    old=nbf.read(REPO/'notebooks/CEG_WM_BlindCoordinate_ABC_vs_ABReference_Colab.ipynb',4)
    settings=old.cells[3].source.replace('/content/angle_sync_blind_coordinate_v1',ROOT).replace('/content/drive/MyDrive/CEG-WM/angle-sync-blind-coordinate-v1',BASE)
    review=old.cells[-1].source.replace('==40','==80')
    cells=[md('''
    # 空间竞争目标：AB与预旋转路线的2×2开发对照
    GPU → Run all，授权Drive和HF_TOKEN，无需上传代码。旧缓存和旧结果只读。
    输入：`angle-sync-strength-confirm-v1/runs/e83a4c494a1696d0831a`中的confirm01–04采样缓存。
    新结果：`MyDrive/CEG-WM/angle-sync-spatial-objective-v1/runs/`。
    本轮会优化并解码新图像，不重新采样宿主轨迹。写入仍在第18步后、剩余第19步前，模型冻结。
    这是固定算法的逐图优化，不是共享嵌入器一次前向。12个新来源复核不在本Notebook内自动启动。
    '''),old.cells[1],md('''
    ## 四个冻结配置
    `AB_local`、`AB_spatial`、`ABC_local`、`ABC_spatial`：每配置每来源从同一公开初始化优化16步。
    保留同样的三个参数块（标记、零参考、内容）和两个窗口；并集总相对L2≤0.048，MSE权重0。
    4配置×4来源×16步=256更新。主要比较仅标记和共存；零参考单独、内容单独、未写入作为对照。
    共80个输出文件，其中16个未写入文件仍只有4个独立宿主；主要比较图32张。

    **新目标的唯一新增项：**在原有标记编码视图上扫描全部24×24窗口（8px网格），
    使用与盲读相同的“第一名减第二名”分差，且第一名必须是合法身份。
    在距离真位置>16px的窗口中，取最大错误位置分差；要求真位置目标身份分差高于它0.015。
    新项权重固定1.0，旧局部身份/零参考/内容目标全部保留。真位置仅用于写入目标和事后评价。
    不指定历史假峰位置，不读EVAL密钥/分数；训练8个负码，评估另有32个独立负码和错误主密钥。
    此版不添加训练旋转/裁剪/相位增广：复用已有标记视图，仍每步4尾步/解码、10次编码、10次RGB叶反传和4次尾链反传。
    新目标每步另有2次全图窗口评分及其梯度；训练空间图不是部署全部16相位的穷举，不声称完全优化了部署搜索。
    实报逻辑调用数、耗时、GPU峰值显存；检查点重计算包含在耗时中，同16步不等于同算力。

    ## 读取协议与门槛
    ABC：仅原受攻击视图，全图16空间相位盲扫，C给粗角；AB：原−10/0/+10旋转视图，各16相位。
    两路均按原NMS保留前二，用原零参考精调器选几何，最后读取一次内容；不提前加几何筛选，不以内容挑角。
    4来源×5臂×3姿态×2密钥=每配置120条，合计480条定位。
    核心抵消姿态固定为confirm01/03的−10°、confirm02/04的+10°；AB也评价相同核心姿态，C不输入AB检测器。
    其余姿态仍完整报告；不能用单标记覆盖不了其他角度来裁决多通道机制。
    每配置120条完成，且核心仅标记和共存分别4/4正确身份及位置进入前二，才执行该配置的120条后端读取。
    闭环保持角误差≤0.5°、标记/零点误差≤4px、身份正确、内容严格第一；保留所有无内容和错误密钥响应。
    未过门槛记未执行，不改成0次内容成功或0误报。全部失败、缺失、未决更新保留；不补步、不换初始化、不筛图。
    各配置独立停止；本轮只交付开发结果，不自动选胜者或展开12新来源、多通道、九区。
    '''),code(settings),code(f'''
    raw=zlib.decompress(base64.b64decode({payload!r}))
    assert hashlib.sha256(raw).hexdigest()=={hashlib.sha256(raw).hexdigest()!r}
    for name,text in json.loads(raw).items():
        path=ROOT/name
        if not path.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Unsafe embedded path')
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8')
    print('Read-only writer cache:',SOURCE,'New output:',BASE)
    '''),md('## 环境：写入加载冻结生成器和VAE，检测阶段仅VAE编码'),old.cells[6],code('''
    STAGE_RESULTS={}
    def run_stage(stage):
        if not READY:STAGE_RESULTS[stage]='environment_unavailable';return
        if stage not in ('inspect','report') and STAGE_RESULTS.get('inspect')!='completed':
            STAGE_RESULTS[stage]='not_executed_input_failure';return
        env=os.environ.copy();env.update({'PYTHONUNBUFFERED':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','HF_HUB_DISABLE_TELEMETRY':'1'})
        cmd=[PYTHON,ROOT/'run_spatial.py',stage,'--base',BASE,'--source',SOURCE]
        if VALIDATION_ONLY:cmd.append('--synthetic')
        try:
            run_command(cmd,BASE/(stage+'.log'),env)
            current=Path(json.loads((BASE/'latest_run.json').read_text())['root']);s=json.loads((current/'summary.json').read_text())
            if stage=='inspect':ok=json.loads((current/'inputs.json').read_text())['ready']==4
            elif stage=='write':ok=s['completed_optimizer_updates']==256 and s['completed_output_images']==80
            elif stage=='acquire':ok=s['completed_acquisition_conditions']==480
            elif stage=='refine':
                if s['eligible_refinement_conditions']==0:
                    STAGE_RESULTS[stage]='not_executed_localization_gates';print('没有配置通过定位门槛，未执行后端。');return
                ok=s['completed_refinement_conditions']==s['eligible_refinement_conditions']
            else:ok=s['status']=='completed'
            STAGE_RESULTS[stage]='completed' if ok else 'incomplete'
        except Exception as exc:STAGE_RESULTS[stage]='failed';print(stage,safe_text(exc))
        print('Stage:',stage,STAGE_RESULTS[stage])
    '''),md('## 1. 核对四个旧来源的缓存与配置'),code("run_stage('inspect')"),
    md('## 2. 四配置从固定初始化各16步写入；旧目标也重新运行'),code("run_stage('write')"),
    md('## 3. 固定480条定位；两个路线保留各自原读取协议'),code("run_stage('acquire')"),
    md('## 4. 仅对定位门槛通过的配置执行零参考与内容读取'),code("run_stage('refine')"),
    md('''
    ## 5. 结果与停止点
    先看新旧目标的定位覆盖和全图名次，再看真位置响应与错误位置最高响应，最后看内容和控制。
    AB原目标可能已有较高覆盖；不把两路线不同扫描成本说成同算力。
    新目标无改善则停止候选扩展；旧图改善也只是开发证据。新来源复核需冻结本轮配置，并另作独立入口。
    '''),code('''
    run_stage('report')
    from IPython.display import display,Markdown,Image as DisplayImage
    print('Stage execution:',STAGE_RESULTS)
    if (BASE/'latest_run.json').exists():
        RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root']);s=json.loads((RUN/'summary.json').read_text())
        print('空间竞争2×2结果目录：',RUN)
        print(json.dumps({k:v for k,v in s.items() if k not in ('comparison','missing_or_failed')},ensure_ascii=False,indent=2))
        table=['|配置|核心臂|定位完成/4|top1|top2|后端完成|内容|完整链|','|---|---|---:|---:|---:|---:|---:|---:|']
        for r in s['comparison']:
            if r['scope']!='primary' or r['detector_key']!='main' or r['arm'] not in ('marker_only','combined'):continue
            vals=[r['config'],r['arm'],str(r['acquired'])+'/'+str(r['planned']),r['top1'],r['top2'],r['refined'],r['content_accept'],r['joint_pass']]
            table.append('|'+ '|'.join('未执行' if x is None else str(x) for x in vals)+'|')
        display(Markdown('\\n'.join(table)))
        control=['|配置|主密钥无内容：完成/36、接受|错误主密钥：完成/60、接受|','|---|---:|---:|']
        for cid in s['localization_gates']:
            null=[r for r in s['comparison'] if r['config']==cid and r['scope']=='all_poses' and r['detector_key']=='main' and r['arm'] in ('marker_only','reference_only','unmarked')]
            wrong=[r for r in s['comparison'] if r['config']==cid and r['scope']=='all_poses' and r['detector_key']=='wrong']
            def count(rr,total):
                n=sum(r['refined'] for r in rr)
                return str(n)+'/'+str(total)+', '+(str(sum(r['content_accept'] or 0 for r in rr)) if n else '未执行')
            control.append('|'+cid+'|'+count(null,36)+'|'+count(wrong,60)+'|')
        display(Markdown('\\n'.join(control)))
        print('paired_readout.csv：新旧目标的名次、真/假峰、误差与成本；writer_cost.json：逻辑调用/反传/时长/显存。')
        print('acquisition/保存完整候选与独立诊断；optimization/保存每步空间分差；全部画质待匿名复核。')
        print('本轮到此结束；没有自动执行12新来源、多通道或九区。')
    '''),md('''
    ## 6. 全部80张输出匿名画质复核（20页）
    每图显示整图及两个公共标记候选位置、原点三个窗口。检查自然度、提示词、虚影、网格、色块、接缝和主体破坏。
    允许合理细节变化，不以PSNR作门槛。预览文字不是画质通过。
    `show_review_page(2)`翻页；`record_quality('Image_001','pass','具体观察')`记录判断。
    '''),code(review)]
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python','version':'3.12'},'accelerator':'GPU','colab':{'name':NAME},'payload_sha256':hashlib.sha256(raw).hexdigest()})
    for i,cell in enumerate(nb.cells):
        cell.id=f'spatial-objective-{i:02d}'
        if cell.cell_type=='code':compile(cell.source,f'cell_{i}','exec')
    nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME);print(REPO/'notebooks'/NAME)
if __name__=='__main__':build()
