"""Independent 12-source saved-RGB readback, frozen fine-angle selector."""
import ast,base64,hashlib,json,textwrap,zlib
from pathlib import Path
import nbformat as nbf
from derive_worker import build as build_worker
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_AngleSync_048_FineSearch_Confirm12_Colab.ipynb'
ROOT='/content/angle_sync_ref_fine_confirm_v1'
BASE='/content/drive/MyDrive/CEG-WM/angle-sync-ref-fine-confirm-v1'
def md(s):return nbf.v4.new_markdown_cell(textwrap.dedent(s).strip())
def code(s):return nbf.v4.new_code_cell(textwrap.dedent(s).strip()+'\n')

def build():
    build_worker()
    old=nbf.read(REPO/'notebooks/CEG_WM_AngleSync_048_ZeroRef_FineSearch_Colab.ipynb',4)
    packed=old.cells[4].source
    encoded=next(n.value for n in ast.walk(ast.parse(packed)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>1000)
    files=json.loads(zlib.decompress(base64.b64decode(encoded)))
    (HERE/'frozen_manifest.json').write_text(files['frozen_manifest.json'],encoding='utf-8')
    for name in ('run_fine.py','config.json','source_method.json'):files[name]=(HERE/name).read_text(encoding='utf-8')
    raw=json.dumps(files,ensure_ascii=False).encode();payload=base64.b64encode(zlib.compress(raw,9)).decode()
    cells=old.cells
    cells[0]=md('''
    # 12来源：冻结零参考细搜索与匿名画质复核
    选择GPU，Run all，授权Drive及已有模型访问权的HF_TOKEN。全部代码内置。
    默认复用已完成的 `e83a4c494a1696d0831a`，不用旧Colab运行时，不生成新来源、不写入、不优化。
    只加载冻结VAE并重编码。新结果独立位于 `MyDrive/CEG-WM/angle-sync-ref-fine-confirm-v1/runs/`。
    原始W写入位置仍是采样索引18之后、最后一步之前；此Notebook只是读取复核。
    ''')
    cells[2]=md('''
    ## 固定选择规则，新增来源与非网格评价
    12来源 × 5臂 × 8角度 = **480条件**，不挑选图像。
    旧0/+10/+9/+11°共240条件直接复用保存的attacked.png，并核对历史重放。
    新8.7°/9.3°/10.7°/11.3°共240条件，从保存的原始输出图独立旋转；只生成攻击视图，输出到新目录。
    新旧角度分层报告；非网格角最接近0.5°网格时仍可能留0.2°残差，不要求不可能的精确格点相等。

    保留原top2粗候选与零参考唯一筛选。仅对唯一粗角c搜索c±2°、间隔0.5°。
    只最大化零参考对其余34几何分数的分差；唯一内点峰且参考严格第一才接受。
    原拒绝/歧义不重开；精确并列、边界峰、参考不过关均拒绝，不扩大范围，不回退救分。
    每个候选从原受攻击图独立回正；最终选角后读一次内容。内容和真值角不参与选角。
    读取器、密钥、预算和搜索参数不变；原严格名义角检查不放宽。本轮不执行方向通道消融或身份定位。
    ''')
    cells[3].source=cells[3].source.replace('/content/angle_sync_ref_fine_v1',ROOT).replace('/content/drive/MyDrive/CEG-WM/angle-sync-ref-fine-v1',BASE)
    cells[3].source=cells[3].source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-strength-v1/runs/a046a31ccf045d1c3505',json.loads((HERE/'config.json').read_text())['source_run'])
    cells[4]=code(f'''
    raw=zlib.decompress(base64.b64decode({payload!r}))
    assert hashlib.sha256(raw).hexdigest()=={hashlib.sha256(raw).hexdigest()!r}
    for name,text in json.loads(raw).items():
        path=ROOT/name
        if not path.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Unsafe embedded path')
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8')
    print('12-source input (read-only):',SOURCE)
    print('Independent output:',BASE)
    ''')
    cells[7].source=cells[7].source.replace("'/80'","'/480'").replace("==80","==480")
    cells[8]=md('''
    ## 1. 检查输入
    验证确认运行的冻结配置、密钥、C0完成状态与保存RGB，保留全部缺失/失败分母。
    不读取原提示词或私有latent进行检测；来源元数据只做配置和文件完整性检查。
    ''')
    cells[10]=md('''
    ## 2. 粗回正 / 细回正 / 真值回正
    240个原条件核对历史分数与决策，原容差1e−5保持；240个新增偏角没有历史分数，明确标记为不适用。
    保存逐条件参考曲线、内容排名/分差、选角误差、拒绝原因及成本。
    粗回正成功率已接近上限，因此同时检查角度误差和配对内容分差；不以没有二值成功增益判定无效。
    全部角度均不反馈给盲选择接口，真值回正仅作单独诊断。
    ''')
    cells[12]=md('''
    ## 3. 分层汇总
    保留旧名义0°/+10°的严格角度和内容检查；另报告全部偏角的内容损失、角误差与内容分差变化。
    检查未写入96条件，以及仅同步、仅参考各96条件，不把排名响应当作校准FPR。
    完成不等于方法通过。失败/退化后不自动调网格或执行后续阶段。
    原60张生成图未改变；检测回正视图不是新生成图。画质由最后的匿名页另行复核。
    ''')
    cells[13].source=cells[13].source.replace("str(row['completed'])+'/4'","str(row['completed'])+'/12'")
    cells[13].source=cells[13].source.replace('零参考细搜索结果目录：','12来源细搜索结果目录：')
    cells.extend([md('''
    ## 4. 原60张图的匿名画质复核（15页）
    此处直接显示源目录的匿名panel，不读取配置映射、不覆盖原ratings.csv。
    先检查全部页面的整图及局部：可见固定纹理、网格、虚影、色块、接缝、主体破坏与提示词偏离。
    允许自然细节差异，不用PSNR作通过门槛。
    `show_review_page(2)`等可翻页；通过下方函数显式提交每张评价，写入本次新目录。
    例如 `record_quality('Image_001','pass','无明显局部水印痕迹')`；仅预览不会自动评分。
    AI初筛不替代人工评分。所有60项完成前保持pending；reject或uncertain均不视作画质通过。
    '''),code('''
    from IPython.display import display,Image as DisplayImage
    def show_review_page(page=1):
        items_path=SOURCE/'blinded_review/items.json'
        if not items_path.exists():print('匿名材料缺失，画质复核待完成。');return
        items=json.loads(items_path.read_text());pages=(len(items)+3)//4
        if not 1<=page<=pages:raise ValueError(f'Page must be 1..{pages}')
        print(f'Anonymous page {page}/{pages}; quality review pending')
        for row in items[(page-1)*4:page*4]:
            print(row['review_id'],row['prompt'])
            p=SOURCE/'blinded_review'/(row['review_id']+'_panel.png')
            if row['available'] and p.exists():display(DisplayImage(filename=str(p)))
            else:print('Missing output retained')
    def record_quality(review_id,verdict,notes):
        if 'RUN' not in globals():raise RuntimeError('Run directory unavailable')
        items=json.loads((SOURCE/'blinded_review/items.json').read_text())
        valid={x['review_id'] for x in items}
        if review_id not in valid or verdict not in ('pass','reject','uncertain'):raise ValueError('Invalid ID or verdict')
        if not notes.strip():raise ValueError('Provide a short visual observation')
        p=RUN/'human_quality_review.json'
        data=json.loads(p.read_text()) if p.exists() else {'ratings':{},'scope':'manual review of existing anonymous images'}
        data['ratings'][review_id]={'verdict':verdict,'notes':notes}
        data['completed']=len(valid&set(data['ratings']));data['planned']=len(items)
        data['status']='completed' if data['completed']==len(items)==60 else 'pending'
        data['all_pass']=data['status']=='completed' and all(v['verdict']=='pass' for v in data['ratings'].values())
        temp=p.with_suffix('.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2));temp.replace(p)
        print('Human quality:',data['completed'],'/',data['planned'],'all_pass:',data['all_pass'])
    show_review_page(1)
    ''')])
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python','version':'3.12'},'accelerator':'GPU','colab':{'name':NAME},'payload_sha256':hashlib.sha256(raw).hexdigest()})
    for i,c in enumerate(nb.cells):
        c.id=f'fine-confirm12-{i:02d}'
        if c.cell_type=='code':compile(c.source,f'cell_{i}','exec')
    nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME);print(REPO/'notebooks'/NAME)

if __name__=='__main__':build()
