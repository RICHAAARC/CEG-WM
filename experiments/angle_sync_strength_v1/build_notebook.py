"""Independent bounded strength study, original joint method embedded verbatim."""
import ast,base64,hashlib,json,textwrap,zlib
from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_AngleSync_Strength_NoMSE_Colab.ipynb'
ROOT='/content/angle_sync_strength_v1';BASE='/content/drive/MyDrive/CEG-WM/angle-sync-strength-v1'
SOURCE='/content/drive/MyDrive/CEG-WM/angle-sync-w-confirm-v1/runs/5ca70e5954cbfb467115'
PREVIOUS='/content/drive/MyDrive/CEG-WM/angle-sync-joint-loop-v1/runs/818e126b9acc45fc9183'
def md(s):return nbf.v4.new_markdown_cell(textwrap.dedent(s).strip())
def code(s):return nbf.v4.new_code_cell(textwrap.dedent(s).strip()+'\n')

def build():
    old=nbf.read(REPO/'notebooks/CEG_WM_AngleSync_Joint16_C0_C1_Colab.ipynb',as_version=4)
    packed=next(c.source for c in old.cells if c.cell_type=='code' and c.source.startswith('raw=zlib.decompress'))
    encoded=next(n.value for n in ast.walk(ast.parse(packed)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>1000)
    oldraw=zlib.decompress(base64.b64decode(encoded));original=json.loads(oldraw)
    files={'frozen_joint/'+name:text for name,text in original.items()}
    files.update({name:(HERE/name).read_text(encoding='utf-8') for name in ('run_strength.py','config.json')})
    raw=json.dumps(files,ensure_ascii=False).encode();payload=base64.b64encode(zlib.compress(raw,9)).decode()
    setup=next(c.source for c in old.cells if c.cell_type=='code' and 'def run_command(' in c.source)
    setup='\n'.join(line for line in setup.splitlines() if not line.startswith(('SOURCE=','PREVIOUS=')))
    setup=setup.replace('/content/angle_sync_joint_loop_v1',ROOT).replace('/content/drive/MyDrive/CEG-WM/angle-sync-joint-loop-v1',BASE)
    setup+='\nSOURCE=Path('+repr(SOURCE)+')\nPREVIOUS=Path('+repr(PREVIOUS)+')\n'
    env=next(c.source for c in old.cells if c.cell_type=='code' and 'packages = [' in c.source)
    cells=[md('''
    # 写入强度探索：允许自然细节变化，关闭像素MSE

    **选择GPU，Run all，授权Drive并使用已有HF_TOKEN。代码内置，无需上传代码。**
    固定前4个开发来源，比较旧联合版与3个新档位。新结果独立存于 `MyDrive/CEG-WM/angle-sync-strength-v1/runs/`。
    目标是最终图像自然、符合提示词且水印可读；允许云朵、纹理等细节变化，不要求与未写入图逐像素一致。
    PSNR仅记录，不再作为通过门槛；不换成LPIPS相似度门槛。
    '''),code("from google.colab import drive\ndrive.mount('/content/drive')"),md('''
    ## 四个固定比较配置

    | 配置 | 总局部相对L2上限 | 全图/局部像素MSE权重 | 新更新 |
    |---|---:|---:|---:|
    | 旧联合版 | 0.012 | 各100 | 0，复用已保存PNG |
    | 新档位A | 0.012 | 0 | 每图16 |
    | 新档位B | 0.024 | 0 | 每图16 |
    | 新档位C | 0.048 | 0 | 每图16 |

    旧版与A比较移除MSE的影响，A/B/C比较强度影响。这些强度只是预声明探索档位，不是最佳值或安全阈值。
    4来源×3新档位×16＝**192次新优化更新**，同一来源总共探索3次独立初始化；不是一张图连续优化48步。
    每次更新仍有4个写入分支、10次VAE读取，计算成本高于单身份W。阶段日志记录时间和峰值显存。

    固定窗口、采样边界、读取器、实际候选身份、原8+8优化错误key和评价错误key、Adam/损失其余项、初始化与最终检查点选择均不变。
    不同时扩大优化错误key集合；不使用评价结果按图选择强度，不从较弱档位热启动较强档位。
    三分量仍混合在同一24×24中心窗，这是本轮控制变量；不同位置放参考/内容/角度标记留待单独布局对照。
    '''),code(setup),code(f'''
    raw=zlib.decompress(base64.b64decode({payload!r}))
    for name,text in json.loads(raw).items():
        path=ROOT/name
        if not path.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Unsafe embedded path')
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8')
    print('Independent bounded strength worker ready:',BASE)
    '''),md('''
    ## 输入与执行环境
    复用W运行 `5ca70e5954cbfb467115` 的new01–new04 step18缓存，以及联合运行 `818e126b9acc45fc9183/joint` 的旧图。
    两个输入目录只读，不覆盖之前Notebook或结果。不生成新20步轨迹；沿用冻结SD3.5和VAE，无共享参数训练。
    每个档位的同步、零参考、内容及其补偿共用一份局部预算；单分量对照系数与共存图一致，同时记录整张latent相对改动。
    已完成检查点可续接，中断预留而未提交的更新保持失败，不追加补做至成功。
    '''),code(env),code('''
    STAGE_RESULTS={}
    def run_stage(stage):
        if not READY:STAGE_RESULTS[stage]='environment_unavailable';return
        if stage!='report' and any(v in ('failed','incomplete') for v in STAGE_RESULTS.values()):
            STAGE_RESULTS[stage]='skipped_after_engineering_failure';return
        env=os.environ.copy();env.update({'PYTHONUNBUFFERED':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','TOKENIZERS_PARALLELISM':'false','HF_HUB_DISABLE_TELEMETRY':'1'})
        cmd=[PYTHON,ROOT/'run_strength.py',stage,'--base',BASE,'--source',SOURCE,'--previous',PREVIOUS]
        if VALIDATION_ONLY:cmd.append('--synthetic')
        try:
            run_command(cmd,BASE/(stage+'.log'),env)
            current=Path(json.loads((BASE/'latest_run.json').read_text())['root']);s=json.loads((current/'summary.json').read_text())
            if stage=='inspect':ok=all(r['status']=='ready' for r in json.loads((current/'inputs.json').read_text())['sources'])
            elif stage=='write':ok=s['completed_new_updates']==192 and not s['update_gaps'] and all(r['completed_output_images']==20 for r in s['routes'])
            elif stage=='precheck':ok=all(r['precheck']['completed_cases']==80 for r in s['routes'])
            elif stage=='blind':ok=all(r['blind']['status'] in ('completed','skipped_by_precheck') for r in s['routes'])
            else:ok=s['source_integrity'].get('unchanged',False) and s['quality_review'].get('available')==80
            STAGE_RESULTS[stage]='completed' if ok else 'incomplete'
            if stage in ('precheck','blind'):
                for r in s['routes']:print(r['route'],'readability C0',r['precheck']['passed_sources'],'/4','C1',r['blind']['status'])
        except Exception as error:STAGE_RESULTS[stage]='failed';print(stage,safe_text(error))
        print('Stage status:',stage,STAGE_RESULTS[stage])
    '''),md('''
    ## 1. 输入检查
    固定来源不按分数替换；缺失保留原分母。读取原提示词仅用于写入及最终画质审查，不进入盲读。
    '''),code("run_stage('inspect')"),md('''
    ## 2. 三档独立优化
    新配置各产出20张PNG（五臂×四来源），另复制旧联合20张，总共80份输出。
    每档5臂仍为同步单独、零参考单独、内容单独、共存、未写入。只运行预声明三档，不自动追加强度。
    '''),code("run_stage('write')"),md('''
    ## 3. C0只判断可读性
    各档仍做0/+10/+9/+11°攻击，共4×80＝320条件。
    干净图与真值回正后的参考/内容可读性、同步top2覆盖、4/4来源要求与原严格排名不变。
    **删除PSNR质量门槛。C0通过仅表示允许检查盲回正，不表示最终画质已合格。**
    未写入及不含内容的负对照完整保留；优化错误key与评价错误key隔离。
    '''),code("run_stage('precheck')"),md('''
    ## 4. C1按每档C0决定
    未通过可读性C0的档位在加载C1模型前跳过。通过的档位沿用最多2候选、零参考唯一筛选、选角后才读内容的规则。
    候选各自从原受攻击图回正，真角度仅用于oracle和误差评价，不向盲读泄漏。±1°只报告，不用于按图挑强度。
    C1的数值支持项仅称readability_loop_supported，最终配置接受仍待匿名画质审查。
    '''),code("run_stage('blind')"),md('''
    ## 5. 结果与匿名画质包
    输出每档读取表现、PSNR描述值、实际局部与全图latent改动、阶段成本；PSNR不再判失败。
    `blinded_review.zip`包含全部80份输出的无标签整图/局部、提示词、HTML浏览页和空白ratings.csv。
    解压后打开index.html，逐图检查自然性、提示词一致性、虚影、网格/固定纹理、色块、接缝及主体损伤。
    允许自然细节不同。整图和局部PNG可单独打开；局部展示2倍最近邻放大，避免平滑掩盖伪影。
    私有配置映射保存在ZIP外，评分前不要打开。缺失输出保留占位；重跑不会覆盖已经填写的ratings.csv。

    在这些开发来源上选统一档位后，才能冻结配置验证新来源。本Notebook不自动选择强度，不把可读但难看的图算成功。
    若范围内不能兼顾可读性与自然画质，到此停止并重新判断机制，不无限增强或增加步数；不扩展九区。
    '''),code('''
    run_stage('report')
    print('Stage execution:',STAGE_RESULTS)
    if (BASE/'latest_run.json').exists():
        RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root']);s=json.loads((RUN/'summary.json').read_text())
        print('强度探索结果目录：',RUN)
        print(json.dumps({k:v for k,v in s.items() if k!='routes'},ensure_ascii=False,indent=2))
        for r in s['routes']:
            print(json.dumps({'route':r['route'],'strength':r['strength'],'MSE':r['pixel_mse_weight'],'C0':r['precheck'],
                'C1':{k:v for k,v in r['blind'].items() if k!='missing_or_skipped_cases'},'quality_review':r['quality_gate']},ensure_ascii=False,indent=2))
        print('匿名审查包：',RUN/'blinded_review.zip')
        print('到此结束。仅完成有限档位探索；尚未认定画质合格或选择最终强度。')
    '''),md('''
    ## 匿名预览（不显示配置标签）
    下方仅预览第一页，不代表全部图已经检查。修改最后一行的页码可查看其余页；完整审查用ZIP内HTML和原始PNG。
    '''),code('''
    from IPython.display import display,Image as DisplayImage
    def show_review_page(page=1):
        if 'RUN' not in globals() or not (RUN/'blinded_review/items.json').exists():return
        items=json.loads((RUN/'blinded_review/items.json').read_text());pages=(len(items)+3)//4
        if not 1<=page<=pages:raise ValueError(f'Page must be 1..{pages}')
        print(f'Anonymous page {page}/{pages}; quality review pending')
        for row in items[(page-1)*4:page*4]:
            print(row['review_id'],row['prompt'])
            if row['available']:display(DisplayImage(filename=str(RUN/'blinded_review'/(row['review_id']+'_panel.png'))))
            else:print('Missing output retained')
    show_review_page(1)
    ''')]
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python','version':'3.12'},'accelerator':'GPU','colab':{'name':NAME},
        'payload_sha256':hashlib.sha256(raw).hexdigest(),'frozen_joint_payload_sha256':hashlib.sha256(oldraw).hexdigest()})
    for i,c in enumerate(nb.cells):
        c.id=f'strength-{i:02d}'
        if c.cell_type=='code':compile(c.source,f'cell_{i}','exec')
    nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME);print(REPO/'notebooks'/NAME)
if __name__=='__main__':build()
