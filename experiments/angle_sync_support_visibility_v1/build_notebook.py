from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
NAME='CEG_WM_NineRegion_SupportVisibility_V1_Colab.ipynb'

METHODS='''## 唯一变化：载波支持判定可读区域
- 只读取九区实验`ed8e5de512aea702b3ab`保存RGB和32份读出。2来源、4臂、4条件、2密钥、2公开模式，共128密钥模式条件、384条直接/盲/真值路径；全部96个负例在每条路径完整保留。
- 原规则：128像素读取方窗的最小边界余量≥−8px。新规则：公开内容掩模中**每个非零latent单元的四角**经已保存姿态映射后，全部在接收边界内，仅使用1e−9数值容差。检查所有九区，不特判slot6，不把旧−8改成−8.2。
- 这是名义latent载波支持，不是VAE在RGB中的严格紧支持。模型上下文可能越过支持边界；是否恢复必须看真实补读，不能由几何判断代替。
- top2、零参考已选姿态、几何类别及代表、内容模板/阈值、两份支持和可信冲突规则全部冻结。不重跑定位或参考细搜索，不用内容或真值选择姿态/可见集合。
- 新可读集合在评分前固定。已有分数逐字保留；只给新增且原来没有分数的区域补读。每个精确相同的保存姿态只编码一次，多个区域/密钥共享。移出可读集合的旧分数仍保存为诊断，不参与新聚合。
- 编码从原受攻击RGB独立回正，沿用同一量化、灰填充、VAE及内容统计。只调用VAE编码器，不调用生成器、VAE解码器、写入器或优化器，不读取私有来源latent/cache.pt。测试攻击只由外层重建，盲规则不接收攻击参数或真值。
- nine仍为至少2份支持预定内容身份且所有实际读取区域无可信冲突；仅1个可读区通过仍单列single_copy，不能算多副本通过。single固定slot7。多个姿态类通过仍为歧义，不在模式间择优。
- 内容阈值仍为0.027525536715984344，是未经新窗口/聚合独立校准的开发标量。新增搜索/聚合不能继承FPR保证。保留原0.5°/4px严格几何和原方窗可见集合诊断，另报载波支持可见集合。
- 原决定在模型加载前重放并要求完全一致；补读视图上的已有区域另作数值漂移检查，不替换旧分数。报告跨设备差异和排名/通过变化；若出现漂移，不能把增益全部归因于可读区域规则。
- 不生成、不优化、不改变0.048/16步写入结果。断线Run all复用完成条件和精确视图分数缓存；失败显式保留，不根据失败自动重新算。模型只加载一次，需要补读才加载。
- 新目录`MyDrive/CEG-WM/angle-sync-support-visibility-v1/runs/`。原图与结果哈希前后核对。旧画质结论仍待人工复核，本轮不新增画质通过声明、不自动扩展。
'''


def build():
    old=nbf.read(REPO/'notebooks/CEG_WM_NineRegion_Redundancy_Closure_V1_Colab.ipynb',4)
    cells=old.cells[:8]
    cells[0].source='''# 九区保存RGB：窗口边界与载波支持可读性对照
选择GPU → 全部运行；挂载原Drive、提供HF_TOKEN，无需上传代码。
**不生成图像、不优化、不重选姿态**。只为新增可读区域补充VAE编码。
复用`ed8e5de512aea702b3ab`，输出独立`angle-sync-support-visibility-v1`目录。
'''
    cells[2].source=METHODS
    cells[3].source=cells[3].source.replace('angle_sync_nine_region_worker','angle_sync_support_visibility_worker').replace('angle_sync_nine_region_frozen','angle_sync_support_visibility_frozen').replace('angle_sync_nine_region_v1','angle_sync_support_visibility_v1').replace('CEG-WM/angle-sync-nine-region-v1','CEG-WM/angle-sync-support-visibility-v1').replace('CEG-WM/angle-sync-confirm-resume-v1/runs/11d258d9f4175b307e9f','CEG-WM/angle-sync-nine-region-v1/runs/ed8e5de512aea702b3ab')
    for name in ('nine_method.py','nine_reader.py','run_nine.py'):
        cells[4].source=cells[4].source.replace("(DRIVER_ROOT/"+repr(name)+")","(FROZEN_DRIVER/"+repr(name)+")")
    for name in ('support_reader.py','run_support.py'):
        cells[4].source+='\n(DRIVER_ROOT/'+repr(name)+').write_text('+repr((HERE/name).read_text(encoding='utf-8-sig'))+",encoding='utf-8')\n"
    cells[5].source='## 安装冻结依赖（运行阶段仅调用VAE编码器）'
    cells[7].source=cells[7].source.replace('run_nine.py','run_support.py')
    for title,stage in [('只读核验旧结果并计算全部新旧可读集合','inspect'),('补读新增区域：冻结候选与姿态','read'),('固定分母、负例及区域变化汇总','report')]:
        cells.extend([nbf.v4.new_markdown_cell('## '+title),nbf.v4.new_code_cell(f"run_stage('{stage}')")])
    cells.append(nbf.v4.new_code_cell('''from IPython.display import display
import pandas as pd
RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
print('结果目录：',RUN)
print(json.dumps(json.loads((RUN/'summary.json').read_text()),ensure_ascii=False,indent=2))
table=pd.read_csv(RUN/'comparison.csv')
display(table[(table['arm']==table['mode']) & table['route'].isin(['direct','blind','oracle'])])
print('paired_readout.csv：128条件×3路径的新旧决定、严格完整链及收益/损失。')
print('region_comparison.csv：每个候选、每区方窗/支持边界余量、可读集合、分数来源和内容排名。')
print('candidate_paths.csv：全部候选支持/冲突；overlap_replay.csv：已有区域重新编码的漂移诊断。')
print('inspection.json：模型前冻结的可读集合和编码计划；readout/、view_scores/：可续跑完整路径。')
print('旧RGB及结果未覆盖。本轮停止，不自动重新生成、优化或扩展。')
'''))
    nb=nbf.v4.new_notebook(cells=cells,metadata=old.metadata);nb.metadata['colab']['name']=NAME
    for i,cell in enumerate(nb.cells):
        cell.id=f'support-visibility-{i:02d}'
        if cell.cell_type=='code':cell.outputs=[];cell.execution_count=None;compile(cell.source,f'cell{i}','exec')
    nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME)
    print(REPO/'notebooks'/NAME)


if __name__=='__main__':build()
