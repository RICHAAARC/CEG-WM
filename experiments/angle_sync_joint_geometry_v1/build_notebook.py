from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
NAME='CEG_WM_SavedRGB_TwoAnchor_JointGeometry_V1_Colab.ipynb'

def build():
    old=nbf.read(REPO/'notebooks/CEG_WM_Dual45_47_Reference_Content_Loop_V1_Colab.ipynb',4)
    cells=old.cells[:8]
    cells[0].source='''# 保存RGB：双坐标共同约束几何 → 零参考细调 → 内容核验
选择GPU，全部运行，挂载原Drive并提供HF_TOKEN；无需上传代码。
只读既有 `bee93951310360e03cd7` 的4张标记图、2张未写入图和30份完整读出记录。
**不生成、不优化、不加载Transformer，不改写入、top2、内容统计或阈值。**
固定30个图像条件、60个密钥条件，包括50个负例密钥条件；新旧流程配对。
独立输出：`MyDrive/CEG-WM/angle-sync-joint-geometry-v1/runs/`。
'''
    cells[2].source='''## 冻结规则与本轮改变
- 复用原视图16相位的已保存盲扫描top2；不重新选候选、不查看top3或真位置。所有臂和主/错误密钥保留，包括0°、45°、45.5°、46°、47°。test03/45.5°的定位失败保留在分母，不用真值补候选。
- 两候选必须是**不同原坐标且不同方向身份**。用两个公开原坐标与观测位置作固定尺度刚体最小二乘：两点连线确定旋转，质心确定平移，不拟合缩放。两锚点各自重投影残差≤4px，角度同时落在各自方向身份±2°内才启用联合路径。
- 4px沿用已有定位诊断尺度，±2°沿用原细调范围；这是新算法的固定兼容窗口，**不是校准置信区间**，也不保证每个两点匹配是真标记。两点不能独立排除所有伪对应，正水印证据仍只能来自内容。
- 联合角附近仍取±2°、0.5°步长，每角以两锚点质心重算平移，再试{-2,0,2}px×{-2,0,2}px。每个试探都必须同时满足两锚点4px及两个方向±2°约束。至多81个视图；从原始受攻击RGB独立采样。只用零参考分差选姿态，固定顺序处理并列，随后只读一次内容。
- 不增设参考rank、搜索边界或真值几何硬门槛。参考位置需在接收图内。合法联合对有且只有一个共同几何假设；内容失败就拒绝，不因失败再退回独立候选重试。不能组成合法对时，直接复用原独立候选流程的已存决定，保留原歧义规则。
- 两点联合替代原本各自回正后再判“是否同一个几何类”；**不是把原0.5°等价容差改成1°**。严格完整链仍单独评价：两个身份正确、角误差≤0.5°、两标记和原点误差≤4px。
- 内容判据完全不变：原密钥/模板/预处理，rank1且margin>0.027525536715984344。新完整接受流程未重新校准，此处不作FPR保证。
- 直接读取、旧盲回正、真值回正复用原保存记录；它们是历史对照，不宣称跨硬件新鲜重放一致。新增联合路径只加载VAE。检测函数不接收来源身份、真实攻击角、实际写入身份、私有缓存或原图；保存记录只能提供从接收RGB得到的候选和旧决定。
- 0°仍是直接/真值基本可读性检查，不暗加0°方向通道或用直接内容结果覆盖盲路径拒绝。
- 源文件先后校验SHA256，输出目录独立。断线后重新Run all跳过已完成或已记录失败项，未完成读取归档后按同一规则重算；没有写入步骤。
- 画质继承原4张图的复核状态，test04天空纹理疑点保留，不新增“画质通过”结论。本轮只作2来源机制诊断，不自动扩展来源、载荷或九区。
'''
    cells[3].source=cells[3].source.replace('/content/angle_sync_dual_closure_frozen','/content/angle_sync_joint_geometry_frozen_worker')
    cells[3].source=cells[3].source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-dual-closure-v1','/content/drive/MyDrive/CEG-WM/angle-sync-joint-geometry-v1')
    cells[3].source=cells[3].source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-confirm-resume-v1/runs/11d258d9f4175b307e9f','/content/drive/MyDrive/CEG-WM/angle-sync-dual-closure-v1/runs/bee93951310360e03cd7')
    cells[3].source=cells[3].source.replace("DRIVER_ROOT=Path('/content/angle_sync_dual_closure_v1');DRIVER_ROOT.mkdir(parents=True,exist_ok=True)","FROZEN_DRIVER=Path('/content/angle_sync_joint_geometry_frozen_closure');FROZEN_DRIVER.mkdir(parents=True,exist_ok=True)\nDRIVER_ROOT=Path('/content/angle_sync_joint_geometry_v1');DRIVER_ROOT.mkdir(parents=True,exist_ok=True)")
    cells[4].source=cells[4].source.replace('DRIVER_ROOT','FROZEN_DRIVER')
    for name in ('joint_reader.py','run_joint.py'):
        cells[4].source+='\n(DRIVER_ROOT/'+repr(name)+').write_text('+repr((HERE/name).read_text())+",encoding='utf-8')\n"
    cells[5].source='## 一次安装，按需加载VAE；不加载扩散Transformer'
    cells[7].source='''STAGE_RESULTS={}
def run_stage(stage):
    if not READY:raise RuntimeError('Environment unavailable')
    env=os.environ.copy();env.update({'PYTHONUNBUFFERED':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','HF_HUB_DISABLE_TELEMETRY':'1'})
    cmd=[PYTHON,DRIVER_ROOT/'run_joint.py',stage,'--worker',ROOT,'--frozen',FROZEN_DRIVER,'--base',BASE,'--source',SOURCE]
    if VALIDATION_ONLY:cmd.append('--synthetic')
    run_command(cmd,BASE/(stage+'.log'),env)
    STAGE_RESULTS[stage]='completed';print('Stage:',stage,'completed')
'''
    for title,stage in [('检查已保存RGB、top2和冻结代码','inspect'),('只计算双锚点联合回正','read'),('汇总全部正例、负例与失败','report')]:
        cells.extend([nbf.v4.new_markdown_cell('## '+title),nbf.v4.new_code_cell(f"run_stage('{stage}')")])
    cells.append(nbf.v4.new_code_cell('''from IPython.display import display,Image as DisplayImage
import pandas as pd
RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
print('结果目录：',RUN)
print(json.dumps(json.loads((RUN/'summary.json').read_text()),ensure_ascii=False,indent=2))
display(pd.read_csv(RUN/'comparison.csv'))
display(DisplayImage(filename=str(RUN/'comparison.png')))
print('paired_readout.csv：60密钥条件；content_paths.csv：240条新旧/直接/真值路径；joint_pairs.csv：联合配对原因。')
print('readout/保留两锚点拟合、约束内外参考曲线、内容分数、原决定和成本。')
print('新增内容接受与严格完整链分别报告；负例新增接受必须保留。test03/45.5°仍检查原top2定位失败。')
print('本轮结束：无新生成、无优化；未校准新规则FPR，不自动运行下一阶段。')
'''))
    nb=nbf.v4.new_notebook(cells=cells,metadata=old.metadata);nb.metadata['colab']['name']=NAME
    for i,cell in enumerate(nb.cells):
        cell.id=f'joint-geometry-{i:02d}'
        if cell.cell_type=='code':cell.outputs=[];cell.execution_count=None;compile(cell.source,f'cell{i}','exec')
    nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME);print(REPO/'notebooks'/NAME)
if __name__=='__main__':build()
