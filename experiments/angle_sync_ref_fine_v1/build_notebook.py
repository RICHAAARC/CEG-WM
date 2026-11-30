"""Self-contained VAE-only readback notebook; frozen source payload is bundled unchanged."""
import ast, base64, hashlib, json, textwrap, zlib
from pathlib import Path
import nbformat as nbf
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NAME = 'CEG_WM_AngleSync_048_ZeroRef_FineSearch_Colab.ipynb'
ROOT = '/content/angle_sync_ref_fine_v1'
BASE = '/content/drive/MyDrive/CEG-WM/angle-sync-ref-fine-v1'

def md(value): return nbf.v4.new_markdown_cell(textwrap.dedent(value).strip())
def code(value): return nbf.v4.new_code_cell(textwrap.dedent(value).strip() + '\n')

def build():
    old = nbf.read(REPO / 'notebooks/CEG_WM_AngleSync_Strength_NoMSE_Colab.ipynb', 4)
    packed = next(c.source for c in old.cells if c.cell_type == 'code' and c.source.startswith('raw=zlib.decompress'))
    encoded = next(n.value for n in ast.walk(ast.parse(packed)) if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) > 1000)
    original_raw = zlib.decompress(base64.b64decode(encoded))
    original = json.loads(original_raw)
    manifest = {'source_notebook': 'CEG_WM_AngleSync_Strength_NoMSE_Colab.ipynb',
                'payload_sha256': hashlib.sha256(original_raw).hexdigest(),
                'files': {name: hashlib.sha256(value.encode()).hexdigest() for name, value in original.items()}}
    (HERE / 'frozen_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    files = {'frozen_strength/' + name: value for name, value in original.items()}
    files.update({name: (HERE / name).read_text(encoding='utf-8') for name in ('run_fine.py', 'config.json', 'frozen_manifest.json')})
    raw = json.dumps(files, ensure_ascii=False).encode()
    payload = base64.b64encode(zlib.compress(raw, 9)).decode()
    setup = next(c.source for c in old.cells if c.cell_type == 'code' and 'def run_command(' in c.source)
    setup = '\n'.join(x for x in setup.splitlines() if not x.startswith(('SOURCE=', 'PREVIOUS=')))
    setup = setup.replace('/content/angle_sync_strength_v1', ROOT).replace('/content/drive/MyDrive/CEG-WM/angle-sync-strength-v1', BASE)
    setup += "\nSOURCE=Path(" + repr(json.loads((HERE / 'config.json').read_text())['source_run']) + ")\n"
    env = next(c.source for c in old.cells if c.cell_type == 'code' and 'packages = [' in c.source)
    env = env.replace("from diffusers import StableDiffusion3Pipeline,AutoencoderKL; from transformers import T5EncoderModel,CLIPTextModelWithProjection;", "from diffusers import AutoencoderKL;")
    cells = [md('''
    # 0.048保存图像：零参考局部细搜索

    选择GPU，**Run all**，授权Google Drive及已有SD3.5访问权的HF_TOKEN。代码全部内置，无需上传文件。
    输入固定为已完成运行 `a046a31ccf045d1c3505/no_mse_048`，与之前12新来源Notebook无依赖。
    只加载冻结VAE进行重编码；不加载生成器，不生成图像、不优化、不训练。
    新结果独立保存在 `MyDrive/CEG-WM/angle-sync-ref-fine-v1/runs/`，源目录只读。
    '''), code("from google.colab import drive\ndrive.mount('/content/drive')"), md('''
    ## 固定方法与分母

    4来源 × 5臂（同步、零参考、内容、共存、未写入）× 0/+10/+9/+11° = **80个条件**。
    使用旧版保存的受攻击RGB，保持中心24×24潜变量窗口、读取器、几何35身份/内容33身份及严格排名规则。
    写入强度仍是已有图像的0.048；没有新的写入预算或更新步数。

    1. 原top2粗候选及零参考唯一筛选原样保留。原拒绝/歧义不重新开放候选。
    2. 唯一粗角c周围搜索 `c + [-2,-1.5,-1,-0.5,0,0.5,1,1.5,2]`。
       只最大化零参考分数减其余34个几何分数最大值；内容分数不参与选角。
    3. 唯一内点峰且参考严格第一才接受；精确并列、边界峰、参考不过关均拒绝。没有扩大搜索或回退救分。
    4. 每个候选从原受攻击RGB独立回正，使用旧版bicubic/灰填充。最终角确定后读取一次内容。
       真值回正属于单独诊断，真值不进入盲选角接口。

    0.5°是探索网格，不保证实际角度精度。粗回正和细回正各自在选角后读内容；细搜索不会看粗路径内容。
    最大每条件增加8次参考VAE编码和1次最终内容编码；参考与内容统计不能当独立检验相乘。
    '''), code(setup), code(f'''
    raw=zlib.decompress(base64.b64decode({payload!r}))
    assert hashlib.sha256(raw).hexdigest()=={hashlib.sha256(raw).hexdigest()!r}
    for name,text in json.loads(raw).items():
        path=ROOT/name
        if not path.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Unsafe embedded path')
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8')
    print('Source (read-only):',SOURCE)
    print('New results:',BASE)
    '''), md('''
    ## 环境

    沿用之前固定依赖及VAE版本。无需旧Colab运行时、原提示词或私有潜变量缓存。
    记录GPU、依赖、输入哈希和耗时；不同环境形成独立结果身份。不要按逐图结果挑运行版本。
    完成和失败条件都会落盘，续跑跳过已有条件；缺失保留分母。阶段错误会显示，不把缺失记为拒绝或零误报。
    '''), code(env), code('''
    STAGE_RESULTS={}
    def run_stage(stage):
        if not READY:STAGE_RESULTS[stage]='environment_unavailable';return
        if stage=='read' and STAGE_RESULTS.get('inspect')!='completed':
            STAGE_RESULTS[stage]='skipped_after_input_error';return
        env=os.environ.copy();env.update({'PYTHONUNBUFFERED':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','TOKENIZERS_PARALLELISM':'false','HF_HUB_DISABLE_TELEMETRY':'1'})
        cmd=[PYTHON,ROOT/'run_fine.py',stage,'--base',BASE,'--source',SOURCE]
        if VALIDATION_ONLY:cmd.append('--synthetic')
        try:
            run_command(cmd,BASE/(stage+'.log'),env)
            current=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
            summary=json.loads((current/'summary.json').read_text())
            if stage=='inspect':
                inputs=json.loads((current/'inputs.json').read_text());print('输入就绪:',inputs['ready'],'/80')
                ok=inputs['ready']==80
            else:ok=summary['status']=='completed'
            STAGE_RESULTS[stage]='completed' if ok else 'incomplete'
        except Exception as exc:
            STAGE_RESULTS[stage]='failed';print(stage,safe_text(exc))
        print('Stage:',stage,STAGE_RESULTS[stage])
    '''), md('''
    ## 1. 检查保存图像与历史方法身份

    核对旧方法配置、逐条件身份、历史输入哈希和80个保存RGB。文件缺失时停止读取并完整报告，不能重生成补齐。
    '''), code("run_stage('inspect')"), md('''
    ## 2. 配对比较原粗回正、零参考细回正、真值回正

    旧粗流程在本运行环境重放，以同一VAE对比细搜索。另与历史分数及决策核对：绝对误差容限固定1e−5；
    分数重放不通过和决策改变分开报告，不放宽容限、不掩盖跨GPU差异。决策变化时不自动判定新方法有益。
    每个条件保存完整参考曲线、内容排名/分差、选角误差、拒绝原因及成本。最后内容读取仍是排名诊断，未校准FPR。
    '''), code("run_stage('read')"), md('''
    ## 3. 汇总、完整对照与停止

    重点查看共存图+9/+11°的内容净收益，以及0°/+10°是否新增损失。所有五臂逐角报告，未写入单独列出。
    新增未写入/仅同步/仅参考接受、名义角退化、没有偏角净收益或输入/重放决策不一致时，停止当前配置。
    不自动调网格、换参考分数、增加强度、重新优化或扩展九区。

    原始生成画质没有改变；`fine_selected.png`只是检测用重采样图，不是新生成图像。
    源图自然画质仍沿用此前待完成人工审查状态，不以本次排名通过替代画质判断。
    '''), code('''
    run_stage('report')
    print('Stage execution:',STAGE_RESULTS)
    if (BASE/'latest_run.json').exists():
        RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
        summary=json.loads((RUN/'summary.json').read_text())
        print('零参考细搜索结果目录：',RUN)
        print(json.dumps({k:v for k,v in summary.items() if k not in ('comparison','baseline_decision_mismatch_conditions')},ensure_ascii=False,indent=2))
        from IPython.display import display,Markdown
        table=['|臂|攻击角|完成/计划|直接内容|粗回正|细回正|真值回正|新增成功/损失|细拒绝/歧义|',
               '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for row in summary['comparison']:
            table.append('|'+ '|'.join(str(x) for x in [row['arm'],row['angle'],str(row['completed'])+'/4',
                row['direct_content_pass'],row['coarse_content_pass'],row['fine_content_pass'],row['oracle_content_pass'],
                str(row['gains'])+'/'+str(row['losses']),row['fine_reject_or_ambiguous']])+'|')
        display(Markdown('\\n'.join(table)))
        print('逐图内容排名/分差和误差：paired_readout.csv；参考曲线：reference_curves.csv；分组统计：comparison.csv。')
        print('本轮到此结束；未生成、优化或自动执行其他阶段。CPU工程验证不能替代真实VAE结果。')
    ''')]
    nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.12'}, 'accelerator': 'GPU', 'colab': {'name': NAME},
        'payload_sha256': hashlib.sha256(raw).hexdigest()})
    for index, cell in enumerate(nb.cells):
        cell.id = f'ref-fine-{index:02d}'
        if cell.cell_type == 'code': compile(cell.source, f'cell_{index}', 'exec')
    nbf.validate(nb); nbf.write(nb, REPO / 'notebooks' / NAME)
    print(REPO / 'notebooks' / NAME)

if __name__ == '__main__': build()
