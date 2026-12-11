from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
NAME='CEG_WM_21Channel_Objective_3Arm_V1_Colab.ipynb'
METHODS='''## 三组目标与固定停止点
- 原D：只读复用 `957dc03e84795f2fbd49` 的D、D_no_content和大模板未写入结果。启动先核验完整run身份、来源、冻结运行资产、读取器和配置；不匹配即停止，不自动重新写入基线。基线是历史结果，不声称同硬件新回放。旧目录不写入。
- `score`：保留原中心身份rank损失，将空间竞争从身份margin改为实际winner_score。错误位置仍指距离全部真实标记位置超过16px的合法正margin赢家。
- `direction`：在score上增加方向竞争。同一训练视图中，C与模拟攻击角相差≤2°为相容；相容标记在其真位置的最大自身相关分数须超过不相容真实标记在附近16px内形成的合法赢家分数。不将全部其他标记压零，相邻相容通道不互相排斥。已知角度/位置仅用于写入目标及事后评价，检测不消费。
- 冻结损失：`Lscore = Lidentity + relu(0.015 + max_false_score - target_score)`；`Ldirection = Lscore + relu(0.015 + max_off_direction_score - max_compatible_score)`。两个竞争项权重均1，每视图仍乘0.4/21；参考/内容目标及0.6总权重不变。空负例集合沿用0基线。相容集合、权重和判据不随结果调整。
- 三组同用原21中心训练视图和3个参考/内容视图；每图16步、原Adam/固定初始化，不增加训练角度/空间相位。方向竞争复用编码与全图评分，仍增加张量计算，成本实报。TRAIN8错误模板与EVAL32分离。
- 保持两来源test03/test04、D主体优先布局、40身份公共字典、半径4.5/12×12窗、21个−20至+20方向。检测只接收RGB、key和同一公开资产，不按来源切换字典。无发现前旋转枚举。
- **D预算不是总0.048**：以旧1600格宿主并集范数N为分母，B=0.048N；同步/参考/内容平方范数上限分别2B²/0.25B²/0.25B²，总相对L2上限0.048√2.5≈0.075895。无内容省去0.25B²，不重分配。参考和内容绝对上限保持原D，所有真实stored-dtype分量及全场范数落盘。
- 每个新目标都有nine/no_content，两来源共8张新图、128次有效更新、3072个训练编码视图。复用4张D/D_no_content及两张未写入图，历史64次更新不混算本轮更新。所有新图从固定初始化开始，不追加旧检查点。
- 前端保持45角：21中心+20中点+原固定4小数角。总630物理/1260密钥条件，其中270物理/540密钥复用、360物理/720密钥新读取，新增5760次前端VAE编码。仅大模板，主/错密钥共享编码；16相位、winner_score、NMS/top2不变。
- 后端保持[-20,-9,0,9,20]，共140密钥条件（60复用、80新读取），30内容正例/110负例。每组无内容、错误密钥与未写入对照完整保留。所有预定后端条件执行，不按前端真值成功筛选。原零参考细调、载波支持可见性、两份支持/无可信冲突、内容阈值及0.5°/4px严格诊断不变。
- 真位置可读、错误位置竞争、不相容真实标记竞争分别报告；score和margin各自比较，不跨量纲。通道中心/交界/小数角、非零角盲内容与真值回正分别统计。未写入有候选不等于误接受，旧阈值仅开发诊断，无新FPR保证。
- 自动保留失败、完成项跳过、断线从参数/Adam检查点恢复；终止前未提交步单独记录，不暗增有效步数。一个结果目录不要同时开两个运行进程。
- 全部8张新图复核自然度及局部纹理，尤其test04天空；允许细节变化，不设PSNR门槛。仅此一次三组目标对照，完成即停，不扩来源、预算、步数、载波或角度范围。工程检查不代表SD3.5科学结果。
'''

def build():
    old=nbf.read(REPO/'notebooks/CEG_WM_SubjectPriority_21Channel_SizeBudget_2x2_V1_Colab.ipynb',4)
    cells=old.cells[:8]
    cells[0].source='''# 21通道：原D／排序对齐／排序对齐＋方向竞争
选择GPU → 全部运行；原Drive与HF_TOKEN Secret沿用，**无需上传代码**。
8张新图、128次有效更新；原D及完整对照只读复用。断线后重新全部运行即可续跑。
独立结果目录：`MyDrive/CEG-WM/angle-sync-objective-ablation-v1/runs/`。
'''
    cells[2].source=METHODS
    cells[3].source=cells[3].source.replace('angle_sync_subject_priority_factorial','angle_sync_objective_ablation').replace('angle-sync-subject-priority-factorial-v1','angle-sync-objective-ablation-v1')
    cells[3].source+="\nBASELINE=Path('/content/drive/MyDrive/CEG-WM/angle-sync-subject-priority-factorial-v1/runs/957dc03e84795f2fbd49')\n"
    cells[4].source=cells[4].source.split("\n(DRIVER_ROOT/'method21.py').write_text(")[0]
    for name in ('method21.py','reader21.py','run21.py','factorial_report.py','objective_report.py','baseline_reuse.py','public_layout.json','baseline_expected.json'):
        cells[4].source+='\n(DRIVER_ROOT/'+repr(name)+').write_text('+repr((HERE/name).read_text())+",encoding='utf-8')\n"
    cells[7].source=cells[7].source.replace("'--source',SOURCE]","'--source',SOURCE,'--baseline',BASELINE]")
    for title,stage in [('核验并复用原D、无内容及未写入记录','inspect'),('新目标写入与冻结前后端评价，可续跑','run'),('三组配对与完整失败汇总','report')]:
        cells.extend([nbf.v4.new_markdown_cell('## '+title),nbf.v4.new_code_cell(f"run_stage('{stage}')")])
    cells.append(nbf.v4.new_code_cell('''import pandas as pd
from IPython.display import display
RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
summary=json.loads((RUN/'summary.json').read_text())
print('结果目录：',RUN);print(json.dumps(summary,ensure_ascii=False,indent=2))
display(pd.DataFrame(summary['route_comparison']).T)
display(pd.read_csv(RUN/'factorial_closure_pairs.csv'))
print('competition_readout: 同量纲真假峰/方向gap；channel_curves: 每通道/相位；candidate_paths及region_readout: 完整后端路径。')
'''))
    cells.append(nbf.v4.new_code_cell('''import matplotlib.pyplot as plt
capture=pd.read_csv(RUN/'capture_curves.csv')
fig,axes=plt.subplots(2,1,figsize=(12,6),sharex=True)
for ax,sid in zip(axes,('test03','test04')):
    for level,arm in enumerate(('D','score','direction')):
        rows=capture[(capture.source==sid)&(capture.arm==arm)&(capture.key=='main')].sort_values('angle')
        for mask,mark,color,label in [(rows.pose_compatible_top2.eq(True)&rows.status.eq('completed'),'o','#168052','captured'),(rows.pose_compatible_top2.eq(False)&rows.status.eq('completed'),'x','#c65b39','miss'),(~rows.status.eq('completed'),'s','#333333','failed/missing')]:
            ax.scatter(rows.loc[mask,'angle'],[level]*int(mask.sum()),marker=mark,color=color,label=label if level==0 else None,s=35)
    ax.set_title(sid+' original-view compatible top2');ax.set_yticks([0,1,2],['D','score','direction']);ax.set_ylim(-.5,3);ax.legend(loc='upper right',ncol=3);ax.grid(alpha=.2)
axes[-1].set_xlabel('Attack angle (degrees); points are sampled, not continuous guarantee')
fig.tight_layout();fig.savefig(RUN/'capture_comparison.png',dpi=140)
from IPython.display import Image as DisplayImage
display(DisplayImage(filename=str(RUN/'capture_comparison.png')));plt.close(fig)
'''))
    cells.extend(old.cells[-2:])
    cells[-2].source='## 全部8张新图及原D对照的画质复核\n左无水印、右相应输出；完整图与每个支持区均展示。自然度需另行确认。'
    cells[-1].source=cells[-1].source.replace("('A','B','C','D','D_no_content')","('D','score','direction','D_no_content','score_no_content','direction_no_content')")
    nb=nbf.v4.new_notebook(cells=cells,metadata=old.metadata);nb.metadata['colab']['name']=NAME
    for i,cell in enumerate(nb.cells):
        cell.id=f'objective-ablation-{i:02d}'
        if cell.cell_type=='code':
            cell.outputs=[];cell.execution_count=None;compile(cell.source,f'cell{i}','exec')
    nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME)
    print(REPO/'notebooks'/NAME)
if __name__=='__main__':build()
