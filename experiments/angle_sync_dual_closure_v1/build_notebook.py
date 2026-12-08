from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_Dual45_47_Reference_Content_Loop_V1_Colab.ipynb'

def build():
 old=nbf.read(REPO/'notebooks/CEG_WM_MatchedSpatial_Calibrated12_Resume_V1_Colab.ipynb',4);cells=old.cells[:8]
 cells[0].source='''# 双方向坐标标记＋零参考＋内容：最小闭环
选择GPU → 全部运行，挂载原Drive并提供HF_TOKEN；无需上传代码。
复用test03、test04来源缓存，新写完整臂与无内容臂各2张，共**4张新图、64次联合更新**。
五个角度0°/45°/45.5°/46°/47°；含未写入对照及主/错误密钥：**30个图像条件、60个密钥条件、180条直接/盲回正/真值回正读出记录**。
这是开发闭环诊断，不跑新来源、密集细网格、额外校准或九区。
独立输出：`MyDrive/CEG-WM/angle-sync-dual-closure-v1/runs/`。旧图与结果只读。
'''
 cells[2].source='''## 固定写入与读取规则
- 原CEG采样轨迹z18写入，继续剩余采样与VAE解码；生成器与VAE冻结。每张新图从固定载波初始化联合优化16步，不训练共享嵌入器，不追加旧检查点。
- 两个方向标记整体预旋转−45°/−47°。test03在(128,128)/(384,128)写45°/47°，test04交换。原点(256,256)同时放正向零参考与内容，均用24×24latent窗。
- **0.048的分母是三个窗口并集的宿主范数，重叠像素只计一次。** 这不同于上一轮两窗口配置，不能混称严格等预算比较。径向载波支持互不重叠。
- 能量分配：两个方向各25%，中心组50%；中心参考/内容先各自单位化、等幅相加再单位化。无内容臂中心50%只给参考；它独立优化16步，不使用内容目标或内容抑制。
- 每步5个读取视图：两个方向中心用于空间竞争；干净图及45°、47°真值往返图用于参考/内容可读性。训练负模板8个；评价模板32个，严格隔离。45.5°不参与优化。无像素MSE或PSNR门槛。
- 每个观测图只编码一遍16空间相位，主/错误密钥及直接参考定位共享这些编码；方向只在原视图盲扫，固定top2，所有臂共享4个合法身份与竞争码本。
- 每候选用读出原坐标、观测位置及方向建立含平移的几何关系；零参考细调为粗角±2°、步长0.5°，每角按原坐标方向平移{-2,0,2}px×{-2,0,2}px，至多81个视图。联合最大参考分差选姿态，稳定顺序处理并列；**不以参考rank、搜索边界或真实几何精度拒绝内容读取**。所有视图从原始受攻击RGB独立采样。
- 几何去重在内容评分前完成：角差≤0.5°且映射原点及两标记位置的最大差≤4px为同一类；代表取参考分差最高者，平分取原候选次序。每候选内容路径都保存，但只用每类预定代表作最终接受。一个类通过则接受，零类通过拒绝，不同类同时通过保留歧义。
- 内容判据保持rank1且margin>0.027525536715984344（既有fixed-top2标量），三条路径同密钥、模板、预处理与阈值。此处仅作固定诊断判据，**新写入与接受规则未重新校准，不继承旧FPR保证**。内容是模板归属统计，不是任意比特消息解码。
- “直接读取”也不借真位置：在原视图盲找零参考最高分差位置，再做9个±2px参考位置微调，只平移不旋转。它是独立对照，不向方向标记闭环提供额外候选。
- 0°用于直接/真值路径检查共存后的基本可读性；方向标记仅45°/47°，不要求它们覆盖0°。盲路径照常记录，不按已知攻击角切换策略。
- 真值回正仅在两密钥盲路径全部冻结后运行，不能参与选位置、选角或候选。严格几何仍单独报告：身份正确、角误差≤0.5°、标记/原点误差≤4px；不把内容成功等同精确几何成功。
- 攻击为统一128px灰补边至768后旋转，保持三个支持区，不混入裁剪/缩放。每图、每候选、参考曲线、内容分数、失败及成本完整保留。
- 对照包括重新优化的无内容图、原未写入图和独立错误主密钥。无内容被接受须保留，不能用真位置错误替检测器拒绝。
'''
 cells[3].source=cells[3].source.replace('/content/angle_sync_confirm_resume_v1','/content/angle_sync_dual_closure_frozen').replace('/content/drive/MyDrive/CEG-WM/angle-sync-confirm-resume-v1','/content/drive/MyDrive/CEG-WM/angle-sync-dual-closure-v1')
 cells[3].source=cells[3].source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-calibrated-confirm-v1/runs/36525b7a5b461ec1a827','/content/drive/MyDrive/CEG-WM/angle-sync-confirm-resume-v1/runs/11d258d9f4175b307e9f')
 cells[3].source+="\nDRIVER_ROOT=Path('/content/angle_sync_dual_closure_v1');DRIVER_ROOT.mkdir(parents=True,exist_ok=True)\n"
 cells[4].source=cells[4].source.replace("print('原运行只读:',SOURCE,'续跑输出:',BASE)","print('来源只读:',SOURCE,'新闭环输出:',BASE)")
 for name in ('coexist.py','joint_closure.py','closure_reader.py','run_closure.py'):cells[4].source+='\n(DRIVER_ROOT/'+repr(name)+').write_text('+repr((HERE/name).read_text())+",encoding='utf-8')\n"
 cells[5].source='## 环境与模型：一次加载，断线复用完成记录'
 cells[7].source='''STAGE_RESULTS={}
def run_stage(stage):
    if not READY:raise RuntimeError('Environment unavailable')
    env=os.environ.copy();env.update({'PYTHONUNBUFFERED':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','HF_HUB_DISABLE_TELEMETRY':'1'})
    cmd=[PYTHON,DRIVER_ROOT/'run_closure.py',stage,'--worker',ROOT,'--base',BASE,'--source',SOURCE]
    if VALIDATION_ONLY:cmd.append('--synthetic')
    run_command(cmd,BASE/(stage+'.log'),env)
    STAGE_RESULTS[stage]='completed';print('Stage:',stage,'completed')
'''
 for title,stage in [('检查缓存、冻结规则与三个支持区','inspect'),('联合写入与三路径读取','run'),('汇总成功、失败与误接受','report')]:
  cells.extend([nbf.v4.new_markdown_cell('## '+title),nbf.v4.new_code_cell(f"run_stage('{stage}')")])
 cells.append(nbf.v4.new_code_cell('''from IPython.display import display,Image as DisplayImage
import pandas as pd
RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
print('结果目录：',RUN)
print(json.dumps(json.loads((RUN/'summary.json').read_text()),ensure_ascii=False,indent=2))
display(pd.read_csv(RUN/'comparison.csv'))
display(DisplayImage(filename=str(RUN/'closure_comparison.png')))
print('paired_readout.csv:60密钥条件；content_paths.csv:180路径；candidate_paths.csv:120候选槽位（含空位/失败），并非120个独立样本。')
print('readout/保存全部盲扫描、参考曲线与内容分数；writer_cost.json、phase_costs.json记录成本。')
print('真值也失败→联合写入诊断；真值成功而盲读失败→几何/候选诊断；无内容接受→完整接受规则未成立。')
print('本轮结束，不自动改阈值、加预算/步数、生成新来源或扩展九区。')
'''))
 cells.append(nbf.v4.new_markdown_cell('## 四张新图：整体与三个窗口复核\n左原图、右新图；局部按原像素2倍显示，无差异增强。允许自然细节改变，重点看天空固定纹理、色块、接缝和主体破坏。Run all跳过完成项；已提交更新从检查点继续，预留未提交更新明确失败，不隐式多算一步。'))
 cells.append(nbf.v4.new_code_cell('''from PIL import Image
for sid in ('test03','test04'):
    with Image.open(SOURCE/'ABC_spatial/images'/sid/'unmarked/image.png') as im:clean=im.convert('RGB')
    for arm in ('combined','no_content'):
        p=RUN/'images'/sid/arm/'image.png'
        if not p.exists():print(sid,arm,'missing retained');continue
        with Image.open(p) as im:marked=im.convert('RGB')
        panel=Image.new('RGB',(1024,512));panel.paste(clean,(0,0));panel.paste(marked,(512,0))
        print(sid,arm,'quality review pending');display(panel)
        for site,box in enumerate(((32,32,224,224),(288,32,480,224),(160,160,352,352))):
            crop=Image.new('RGB',(768,384));crop.paste(clean.crop(box).resize((384,384),Image.Resampling.NEAREST),(0,0));crop.paste(marked.crop(box).resize((384,384),Image.Resampling.NEAREST),(384,0))
            print('Window',site,'original / marked, 2x');display(crop)
'''))
 nb=nbf.v4.new_notebook(cells=cells,metadata=old.metadata);nb.metadata['colab']['name']=NAME
 for i,cell in enumerate(cells):
  cell.id=f'dual-closure-{i:02d}'
  if cell.cell_type=='code':cell.outputs=[];cell.execution_count=None;compile(cell.source,f'cell{i}','exec')
 nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME);print(REPO/'notebooks'/NAME)
if __name__=='__main__':build()
