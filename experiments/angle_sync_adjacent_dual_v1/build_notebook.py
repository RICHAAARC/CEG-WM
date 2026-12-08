from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_Adjacent45_47_DualMarker_Quick_V1_Colab.ipynb'

def build():
 old=nbf.read(REPO/'notebooks/CEG_WM_MatchedSpatial_Calibrated12_Resume_V1_Colab.ipynb',4);cells=old.cells[:8]
 cells[0].source='''# ABC邻近双通道：45°/47°共享预算共存快速验证
GPU → 全部运行，挂载原Drive并提供HF_TOKEN，无需上传代码。
固定复用test03、test04缓存；分别生成单45、单47、双通道三个臂，共**6张新图、96次更新、56条读取**。
所有图在43°—49°逐度评价。2°只是本次待检验间隔，46°用于检查衔接，不能当作已确认部署步长。
不跑AB、零参考、内容、CAL、90°或九区；不自动执行后续阶段。
独立输出：`MyDrive/CEG-WM/angle-sync-adjacent-dual-v1/runs/`。
'''
 cells[2].source='''## 本次布局、预算和对照
- test03：45°在(128,128)，47°在(384,128)；test04交换二者。两个24×24潜变量窗口互不重叠。两来源已用于开发，包含捕获较弱的test03及天空纹理需关注的test04，不称独立TEST。
- 整组坐标/方向身份分别预旋转−45°、−47°，仍在原CEG z18采样轨迹注入并继续原采样尾部和VAE解码。
- **所有臂统一使用两个非中心窗口并集的宿主范数作为0.048分母。** 这不同于旧“标记窗∪原点窗”，因此旧单45图不是本轮匹配基线；单45也重新写入。
- 单通道可用全额总预算；共存臂均分平方范数预算，每通道名义幅度为总幅度的1/√2；最终叠加后按存储dtype核验总预算。报告每区域实际能量及全图改变量。
- 每图每配置仅一个优化器，共16步，lr0.08、固定载波初始化×96。双通道每步评估两个中心视图并平均损失，不是各16步后相加。它比单通道每步多一次编码/反传，成本实报。
- 空间竞争沿用原统计，但排除所有已写入标记位置：另一枚真标记不当假峰。单通道臂的未写入位置仍是背景。训练8个错误模板，评价32个独立错误模板。
- 所有臂使用同一4身份码本：2位置×{45,47}。复用原4个不同基础载波，旧+10种子映射45、旧−10种子映射47。原−45身份不属于此新码本，因此不与旧结果直接比较方向分类成绩。
- 读取器仅接收RGB与冻结公共资产：原视图、16空间相位、top2。两个正确标记同时进入top2记为双捕获，不当歧义；不进行几何/内容最终接受。
- 攻击仍是统一补128px灰边至768×768后旋转，无裁剪/缩放；两支持区完整保留。不按真位置、角度或写入记录筛选候选。
- 输出每通道和任一活动通道的捕获、真假峰及同量纲gap、定位误差、未写入竞争、单通道与共存的新增/损失。两张单通道图的覆盖并集仅为诊断，不能当同等单图成本对照。
- 不设PSNR门槛；六张新图及两个窗口均需画质复核，尤其灯塔平坦天空。失败不换图、不加步数或候选。
'''
 cells[3].source=cells[3].source.replace('/content/angle_sync_confirm_resume_v1','/content/angle_sync_adjacent_dual_frozen').replace('/content/drive/MyDrive/CEG-WM/angle-sync-confirm-resume-v1','/content/drive/MyDrive/CEG-WM/angle-sync-adjacent-dual-v1')
 cells[3].source=cells[3].source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-calibrated-confirm-v1/runs/36525b7a5b461ec1a827','/content/drive/MyDrive/CEG-WM/angle-sync-confirm-resume-v1/runs/11d258d9f4175b307e9f')
 cells[3].source+="\nDRIVER_ROOT=Path('/content/angle_sync_adjacent_dual_v1');DRIVER_ROOT.mkdir(parents=True,exist_ok=True)\n"
 cells[4].source=cells[4].source.replace("print('原运行只读:',SOURCE,'续跑输出:',BASE)","print('旧来源只读:',SOURCE,'独立双通道输出:',BASE)")
 for name in ('coexist.py','run_coexist.py'):cells[4].source+='\n(DRIVER_ROOT/'+repr(name)+').write_text('+repr((HERE/name).read_text())+",encoding='utf-8')\n"
 cells[5].source='## 环境：加载一次冻结模型，不训练共享网络'
 cells[7].source='''STAGE_RESULTS={}
def run_stage(stage):
    if not READY:raise RuntimeError('Environment unavailable')
    env=os.environ.copy();env.update({'PYTHONUNBUFFERED':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','HF_HUB_DISABLE_TELEMETRY':'1'})
    cmd=[PYTHON,DRIVER_ROOT/'run_coexist.py',stage,'--worker',ROOT,'--base',BASE,'--source',SOURCE]
    if VALIDATION_ONLY:cmd.append('--synthetic')
    run_command(cmd,BASE/(stage+'.log'),env)
    STAGE_RESULTS[stage]='completed'
    print('Stage:',stage,'completed')
'''
 for title,stage in [('核对两来源缓存、码本布局与支持区','inspect'),('六张新图、56条盲读：复用完成记录','run'),('逐通道和联合捕获比较','report')]:
  cells.extend([nbf.v4.new_markdown_cell('## '+title),nbf.v4.new_code_cell(f"run_stage('{stage}')")])
 cells.append(nbf.v4.new_code_cell('''from IPython.display import display,Image as DisplayImage
RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
print('结果目录：',RUN)
print(json.dumps(json.loads((RUN/'summary.json').read_text()),ensure_ascii=False,indent=2))
display(DisplayImage(filename=str(RUN/'capture_curves.png')))
print('capture_conditions.csv：56条；capture_channels.csv：112个通道诊断行，不是112个独立条件。')
print('writer_cost.json与phase_costs.json保存分项成本；本轮不自动扩展。')
'''))
 cells.append(nbf.v4.new_markdown_cell('## 六张新图整体与局部复核\n每组左边是原未写入图，右边是对应新图。后续两张图是两个窗口的原始像素裁切放大，无差异增强。允许自然细节变化，关注结构性纹理、色块、接缝和主体破坏。缺失/失败保留；读阶段断线可Run all跳过完成项。写入若预留但未提交则停止该单元，不自动多算一步。'))
 cells.append(nbf.v4.new_code_cell('''from PIL import Image
for sid in ('test03','test04'):
    with Image.open(SOURCE/'ABC_spatial/images'/sid/'unmarked/image.png') as im:clean=im.convert('RGB')
    for arm in ('single45','single47','dual'):
        p=RUN/'images'/sid/arm/'image.png'
        if not p.exists():print(sid,arm,'missing retained');continue
        with Image.open(p) as im:marked=im.convert('RGB')
        panel=Image.new('RGB',(1024,512));panel.paste(clean,(0,0));panel.paste(marked,(512,0))
        print(sid,arm,'quality review pending');display(panel)
        for site,box in enumerate(((32,32,224,224),(288,32,480,224))):
            crop=Image.new('RGB',(768,384));crop.paste(clean.crop(box).resize((384,384),Image.Resampling.NEAREST),(0,0));crop.paste(marked.crop(box).resize((384,384),Image.Resampling.NEAREST),(384,0))
            print('Window',site,'original / marked, 2x crop');display(crop)
'''))
 nb=nbf.v4.new_notebook(cells=cells,metadata=old.metadata);nb.metadata['colab']['name']=NAME
 for i,c in enumerate(cells):
  c.id=f'adjacent-dual-{i:02d}'
  if c.cell_type=='code':c.outputs=[];c.execution_count=None;compile(c.source,f'cell{i}','exec')
 nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME);print(REPO/'notebooks'/NAME)
if __name__=='__main__':build()
