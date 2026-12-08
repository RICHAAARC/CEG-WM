from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_TwoCopy_Content_Crop_Closure_V1_Colab.ipynb'
def build():
 old=nbf.read(REPO/'notebooks/CEG_WM_Dual45_47_Reference_Content_Loop_V1_Colab.ipynb',4);cells=old.cells[:8]
 cells[0].source='''# 单份／双份内容：46°旋转与分别裁去一份的最小闭环
选择GPU → 全部运行，挂载原Drive并提供HF_TOKEN；无需上传代码。
复用test03、test04缓存，独立新布局：**6张新图、96次总更新**，不生成新来源。
32物理条件×主/错误密钥×公开单份/双份模式＝**128条件、384条直接/盲/真值路径**。
输出：`MyDrive/CEG-WM/angle-sync-two-copy-crop-v1/runs/`。旧结果和45.5°失败保留。
'''
 cells[2].source='''## 预先冻结的布局、预算与判定
- 原采样轨迹z18写入并继续采样；冻结生成器与VAE。复用test03/test04，各写single、dual、no_content，另复用未写入图。每图固定初始化，总共16步，不在旧检查点追加。
- 45°/47°坐标标记仍在原两位置(128,128)/(384,128)，来源间交换方向身份；正向零参考单独留在(256,256)。两份正向内容放在(96,416)、(416,416)，均为24×24latent窗口。这里是新布局，不与旧同窗内容混作同一写入。
- **绝对扰动上限=0.048×旧三个窗口并集的宿主范数**，并非新五窗口并集。记录所有新旧支持区上的总扰动范数；新增窗口不扩大允许改动。
- 相对于同一绝对上限，能量份额：标记45占25%、标记47占25%、零参考25%、内容合计25%。单份内容1占25%；双份各12.5%；无内容臂省去最后25%，不重新分配，因此其总范数上限为原上限×sqrt(0.75)。存储精度下逐分量和总范数都检查。
- 两份内容共用内容身份`master:content`，位置派生模板分别为`:copy:1`和`:copy:2`；各位置必须通过对应模板核验。复用相同相关统计、TRAIN8/EVAL32隔离方式及原阈值。它是**同一内容身份的重复位置核验，不是任意消息比特解码、位相等检验或ECC**。
- 写入仍每步5个视图：两个方向中心的空间竞争，及干净图/45°/47°真值往返中的参考和内容目标。双份的内容loss取平均，参考和内容各占原点任务一半；无内容省去内容目标，不增大参考权重。46°及裁剪不参与优化。
- 四个条件均先灰补边128px：0°完整；46°完整；46°后裁剪[left,top,right,bottom]=[16,16,752,524]去内容1；[16,16,524,752]去内容2。无缩放。几何检查先于模型执行，保留两标记、参考和另一份完整192px读取窗。
- 被移除副本的名义半径84px载波支持区完全在接收边界外，但其192px外接读取窗部分残留；VAE传递不保证RGB扰动严格紧支撑，不能宣称所有RGB水印影响均已删除。几何边界余量较小，预测错误与失败如实保留。
- 检测只见接收RGB、key和公开资产，不知道真实攻击、裁剪、位置或写入臂。原视图16相位、固定top2不变。编码尺寸仅右/下补齐至8的倍数；可见性使用补齐前实际边界。
- 两个合法不同坐标/方向候选按已验证规则共同拟合刚体变换，再由零参考在双锚点约束内细调；不能配对则按原独立候选零参考细调、几何去重。内容不参与选位置/选角，不能不断加候选直到通过。
- 对每个参考选定姿态，**先固定两份读取窗是否完整落入接收边界，再读取内容**。单份公开模式只要求可见的内容1；双份模式要求每一份预测完整可见副本都通过。两份可见须两份都通过；一份可见标记单副本接受；零份可见拒绝。不从哪份读成功决定可见集合。
- 所有图都分别跑两种公开模式，绝不择优汇成一个接受结果。主比较为single图的single模式与dual图的dual模式，交叉模式保留诊断。无内容/未写入/错误密钥均走完整流程，共96个负例密钥模式条件；另保留单份内容被裁掉等结构性缺失对照。
- 三条路径同密钥、同内容统计、同严格rank1且margin>0.027525536715984344；新布局和完整规则未校准，不继承任何FPR保证。多个不一致姿态同时通过仍歧义。真值路径最后运行，不参与盲候选选择。
- 严格完整链单独检查身份、角误差≤0.5°、原点/标记误差≤4px，及预测可见集合是否正确。0°直接/真值检查可读性，不暗加0°方向覆盖。
- 所有新图检查自然度，尤其test04天空；允许细节变化，无PSNR硬门槛。失败不追加步骤、不调预算、不换图，不自动补45.5°、扩来源或九区。
'''
 cells[3].source=cells[3].source.replace('/content/angle_sync_dual_closure_frozen','/content/angle_sync_two_copy_frozen_worker')
 cells[3].source=cells[3].source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-dual-closure-v1','/content/drive/MyDrive/CEG-WM/angle-sync-two-copy-crop-v1')
 cells[3].source=cells[3].source.replace("DRIVER_ROOT=Path('/content/angle_sync_dual_closure_v1');DRIVER_ROOT.mkdir(parents=True,exist_ok=True)","FROZEN_DRIVER=Path('/content/angle_sync_two_copy_frozen');FROZEN_DRIVER.mkdir(parents=True,exist_ok=True)\nDRIVER_ROOT=Path('/content/angle_sync_two_copy_v1');DRIVER_ROOT.mkdir(parents=True,exist_ok=True)")
 cells[4].source=cells[4].source.replace('DRIVER_ROOT','FROZEN_DRIVER')
 cells[4].source+="\n(FROZEN_DRIVER/'joint_reader.py').write_text("+repr((HERE.parent/'angle_sync_joint_geometry_v1/joint_reader.py').read_text())+",encoding='utf-8')\n"
 for name in ('copy_method.py','copy_reader.py','run_copies.py'):cells[4].source+='\n(DRIVER_ROOT/'+repr(name)+').write_text('+repr((HERE/name).read_text())+",encoding='utf-8')\n"
 cells[5].source='## 固定环境与一次模型加载'
 cells[7].source='''STAGE_RESULTS={}
def run_stage(stage):
    if not READY:raise RuntimeError('Environment unavailable')
    env=os.environ.copy();env.update({'PYTHONUNBUFFERED':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','HF_HUB_DISABLE_TELEMETRY':'1'})
    cmd=[PYTHON,DRIVER_ROOT/'run_copies.py',stage,'--worker',ROOT,'--frozen',FROZEN_DRIVER,'--base',BASE,'--source',SOURCE]
    if VALIDATION_ONLY:cmd.append('--synthetic')
    run_command(cmd,BASE/(stage+'.log'),env)
    STAGE_RESULTS[stage]='completed';print('Stage:',stage,'completed')
'''
 for title,stage in [('先检查布局裁剪可行性与来源','inspect'),('六张新图联合写入与三路径读取','run'),('固定分母结果汇总','report')]:cells.extend([nbf.v4.new_markdown_cell('## '+title),nbf.v4.new_code_cell(f"run_stage('{stage}')")])
 cells.append(nbf.v4.new_code_cell('''from IPython.display import display,Image as DisplayImage
import pandas as pd
RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
print('结果目录：',RUN)
print(json.dumps(json.loads((RUN/'summary.json').read_text()),ensure_ascii=False,indent=2))
display(pd.read_csv(RUN/'comparison.csv'))
display(DisplayImage(filename=str(RUN/'comparison.png')))
print('paired_readout.csv:128条件；content_paths.csv:384路径；copy_readout.csv:每候选/位置的可见性、内容排名与分差。')
print('readout/保留全扫描、几何/参考曲线、预测与真值可见集合、内容及成本；writer_cost.json记录96次更新。')
print('真值也失败→写入/分配；真值可读而盲读失败→几何/可见区域定位；双份救回单份被删→冗余机制收益。')
print('无内容/错误密钥接受须保留。本轮停止，不补45.5°或自动扩展。')
'''))
 cells.append(nbf.v4.new_markdown_cell('## 六张新图：原图与新图及五个局部窗口\n允许自然细节变化；检查固定纹理、边缘色块、接缝与主体破坏。断线Run all跳过完成项，未提交写入次数保留并停止该图，不隐式追加第17步。'))
 cells.append(nbf.v4.new_code_cell('''from PIL import Image
for sid in ('test03','test04'):
    with Image.open(SOURCE/'ABC_spatial/images'/sid/'unmarked/image.png') as im:clean=im.convert('RGB')
    for arm in ('single','dual','no_content'):
        p=RUN/'images'/sid/arm/'image.png'
        if not p.exists():print(sid,arm,'missing retained');continue
        with Image.open(p) as im:marked=im.convert('RGB')
        panel=Image.new('RGB',(1024,512));panel.paste(clean,(0,0));panel.paste(marked,(512,0))
        print(sid,arm,'quality review pending');display(panel)
        for name,(x,y) in [('marker0',(128,128)),('marker1',(384,128)),('reference',(256,256)),('copy1',(96,416)),('copy2',(416,416))]:
            box=(x-96,y-96,x+96,y+96);panel=Image.new('RGB',(768,384))
            panel.paste(clean.crop(box).resize((384,384),Image.Resampling.NEAREST),(0,0));panel.paste(marked.crop(box).resize((384,384),Image.Resampling.NEAREST),(384,0))
            print(name,'original / marked, 2x, no contrast enhancement');display(panel)
'''))
 nb=nbf.v4.new_notebook(cells=cells,metadata=old.metadata);nb.metadata['colab']['name']=NAME
 for i,cell in enumerate(nb.cells):
  cell.id=f'two-copy-crop-{i:02d}'
  if cell.cell_type=='code':cell.outputs=[];cell.execution_count=None;compile(cell.source,f'cell{i}','exec')
 nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME);print(REPO/'notebooks'/NAME)
if __name__=='__main__':build()
