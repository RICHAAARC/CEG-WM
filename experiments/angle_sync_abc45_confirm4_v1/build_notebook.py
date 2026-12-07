from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_ABC45_CaptureCurve_Confirm4_V1_Colab.ipynb'
def build():
 old=nbf.read(REPO/'notebooks/CEG_WM_MatchedSpatial_Calibrated12_Resume_V1_Colab.ipynb',4);cells=old.cells[:8]
 cells[0].source='''# ABC45快速复核：四个新来源的邻近偏角捕获曲线
GPU → 全部运行，挂载原Drive，提供HF_TOKEN；无需上传代码。
固定使用旧12来源缓存中的test03—test06，各写一张仅标记图；不重新生成来源。它们未参加此前两来源45°筛查，但曾用于旧小角度研究，不称完全未接触的最终TEST。
**4张新标记图、64次有效更新、88个读取条件。** 不跑AB、零参考精修、内容、完整CAL或九区。
输出独立放在 `MyDrive/CEG-WM/angle-sync-abc45-confirm4-v1/runs/`。
模型在run阶段尽量只加载一次；写完四张后释放Transformer，保留VAE读全部条件。首张写完报告剩余写入估计，首条读取后报告读取估计，不承诺固定分钟数。
'''
 cells[2].source='''## 冻结配置与解释边界
本轮只替换来源与交叉位置安排，写入算法和盲扫描规则不变。预先固定test03—test06；若缓存缺失或元数据冲突则明确停止，不换来源。

- test03/test05写原位置(128,128)，test04/test06写(384,128)，都是目标攻击+45°、实际预旋转−45°。整组位置/方向身份载波旋转，采样写入点仍是原z18，保留原剩余采样与VAE解码。
- 使用原四个不同基础载波，将旧码种子标签±10公开映射成方向身份±45；保留2位置×2方向合法竞争身份，训练8个错误模板，评价32个独立错误模板。读取器不知道本图实际身份。
- 原24×24潜变量标记窗，固定初始化和Adam lr0.08，16步。仅优化中心45°的身份排名＋全图空间竞争，删去零参考/内容/多臂目标，不使用40—50°评价曲线调整写入。
- **0.048仍以原“标记窗∪原点窗”的宿主范数为分母；只有标记窗实际改动。** 全部预算可用于标记，强度分配不同于旧三分量配置；同时记录实际标记窗与全图相对L2，不声称同等标记能量。无像素MSE/PSNR门槛。
- 所有图统一四边补128像素灰色到768×768，再绕扩展画布中心旋转；40°—50°内原画幅和标记支持区均保留，无缩放、无裁剪。读取器对整个接收图盲扫，不使用真值位置/角度。
- 仅原视图、16空间相位、固定top2，一份VAE编码匹配完整模板银行。捕获要求身份正确且位置误差≤16px；不额外要求粗角误差≤2°或内容±0.5°，避免人为截窄捕获带。
- 未写入的名义目标命中只是配对诊断，不是水印存在证据/FPR。报告逐来源曲线、全图/NMS名次、真/假峰及分差；真值近邻统计仅用于事后解释。
- 1°采样格上的连续区间不是区间内所有角度保证；四来源只是固定逐图算法的小规模复核，不是一次前向泛化证明。后续通道间隔需重叠并在共享预算共存后复核，不能直接把观测半宽×2当推荐步长。
'''
 cells[3].source=cells[3].source.replace('/content/angle_sync_confirm_resume_v1','/content/angle_sync_abc45_confirm4_frozen').replace('/content/drive/MyDrive/CEG-WM/angle-sync-confirm-resume-v1','/content/drive/MyDrive/CEG-WM/angle-sync-abc45-confirm4-v1')
 cells[3].source=cells[3].source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-calibrated-confirm-v1/runs/36525b7a5b461ec1a827','/content/drive/MyDrive/CEG-WM/angle-sync-confirm-resume-v1/runs/11d258d9f4175b307e9f')
 cells[3].source+="\nDRIVER_ROOT=Path('/content/angle_sync_abc45_confirm4_v1');DRIVER_ROOT.mkdir(parents=True,exist_ok=True)\n"
 cells[4].source=cells[4].source.replace("print('原运行只读:',SOURCE,'续跑输出:',BASE)","print('原缓存/RGB只读:',SOURCE,'独立快速筛查:',BASE)")
 for name in ('capture.py','run_capture.py'):cells[4].source+='\n(DRIVER_ROOT/'+repr(name)+').write_text('+repr((HERE/name).read_text())+",encoding='utf-8')\n"
 cells[5].source='## 环境：一次加载冻结采样尾部和VAE；只训练每图扰动'
 cells[7].source='''STAGE_RESULTS={}
def run_stage(stage):
    if not READY:raise RuntimeError('Environment unavailable')
    env=os.environ.copy();env.update({'PYTHONUNBUFFERED':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','HF_HUB_DISABLE_TELEMETRY':'1'})
    cmd=[PYTHON,DRIVER_ROOT/'run_capture.py',stage,'--worker',ROOT,'--base',BASE,'--source',SOURCE]
    if VALIDATION_ONLY:cmd.append('--synthetic')
    run_command(cmd,BASE/(stage+'.log'),env)
    STAGE_RESULTS[stage]='completed'
    print('Stage:',stage,'completed')
'''
 for title,stage in [('检查固定四来源、身份种子提示词分离与支持区','inspect'),('只写四张，然后同一VAE完成88次盲读','run'),('汇总每来源捕获曲线与成本','report')]:cells.extend([nbf.v4.new_markdown_cell('## '+title),nbf.v4.new_code_cell(f"run_stage('{stage}')")])
 cells.append(nbf.v4.new_code_cell('''from IPython.display import display,Image as DisplayImage
RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
print('结果目录：',RUN)
print(json.dumps(json.loads((RUN/'summary.json').read_text()),ensure_ascii=False,indent=2))
display(DisplayImage(filename=str(RUN/'capture_curves.png')))
print('capture_curves.csv：逐条件排名、真假峰、gap及成本；readout/：候选与16相位真值近邻诊断。')
print('模型/写入/读取耗时分别保存；本轮到此结束，不自动扩展通道、角度、区域或步数。')
'''))
 cells.append(nbf.v4.new_markdown_cell('## 四张新标记图自然度复核（允许细节变化，仍需检查可见伪影）\n左：已有未写入图；右：本轮仅标记图。非盲人工辅助，不是自动质量通过。若只在读取时断线，可再次全部运行跳过完成结果；若写入更新中断且已预留但未提交，将保留账目并停止该写入单元，不自动突破16次预算。'))
 cells.append(nbf.v4.new_code_cell('''from PIL import Image
for sid in ('test03','test04','test05','test06'):
    target=RUN/'images'/sid/'marked.png'
    if not target.exists():print(sid,'marked output missing, retained');continue
    with Image.open(SOURCE/'ABC_spatial/images'/sid/'unmarked/image.png') as im:clean=im.convert('RGB')
    with Image.open(target) as im:marked=im.convert('RGB')
    panel=Image.new('RGB',(1024,512));panel.paste(clean,(0,0));panel.paste(marked,(512,0))
    print(sid,'quality review pending');display(panel)
'''))
 nb=nbf.v4.new_notebook(cells=cells,metadata=old.metadata);nb.metadata['colab']['name']=NAME
 for i,c in enumerate(cells):
  c.id=f'abc45-confirm4-{i:02d}'
  if c.cell_type=='code':c.outputs=[];c.execution_count=None;compile(c.source,f'cell{i}','exec')
 nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME);print(REPO/'notebooks'/NAME)
if __name__=='__main__':build()
