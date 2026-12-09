from pathlib import Path
import json
import nbformat as nbf
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
NAME='CEG_WM_NineRegion_ScoreRank_Closure_V1_Colab.ipynb'

METHODS='''## 固定闭环对照
- 读取`angle-sync-nine-capture-v1/runs/adb2289e639c3f4b631a`保存的78份候选包及原九区RGB。2来源、3臂、13角、main/wrong：**156密钥条件，原/新排序共312后端路径**。所有条件执行，不按真位置或捕获成功筛选。
- 原排序：合法候选按marker_margin；新排序：同一候选池按winner_score降序、同分保持原归档顺序。两路均保持原NMS、top2、16相位。启动前校验156个源文件哈希、复现原top2，并校验全量离线分析的新top2指纹。不重新扫描，不重新生成或优化，不读取私有latent。
- 复用冻结的两标记联合几何/单标记回退、零参考粗细搜索、载波实际支持可见性、九份内容统计及阈值。参考单独选择姿态，读取内容前固定各区可见性；不能用内容挑角度/位置。前端没有旋转枚举；后端保留既有有限细调。
- 后端接口仅接收RGB、key、公共资产与盲候选。攻击参数只产生测试图；身份/位置真值只在检测完成后审计。新排序改变初始候选，因此允许零参考按同一规则选到不同姿态，不能锁死旧候选的姿态。
- 原/new共享完全相同视图的参考分数；不同密钥共用一次编码。内容只在姿态选择和可见副本确定后计算；完全相同候选序列可复用整条后端结果。缓存为读出标量，不保存嵌入latent。
- 每64个新视图、每个路径完成及正常异常退出保存缓存。断线重跑“全部运行”会跳过完成/已失败路径，复用缓存；中断状态单独归档。硬断线可能丢失最后未提交的至多63个视图评分，续跑仅补读，不产生写入更新。显式失败保留，不自动改参数重试。
- **预声明数值内容闭环门槛**：312路径完整；有匹配标记的52条件全部捕获；nine/main的26条件全部多副本接受；无旧内容/严格成功损失；130内容负例零接受；test03/45.5与45.75均恢复内容。**严格完整链26/26单独设门槛**：身份正确、角误差≤0.5°、原点及标记误差≤4px，并保留原可见集合核验。支持区域判断另报，不放宽几何标准。
- 内容接受、严格几何、负例变化分别输出。若内容闭环通过但严格几何未过，明确保留这种差异，不宣称精确几何成功；供下一步布局设计判断，不偷偷把它变成检测前提。no_content/main是定位正对照、内容负例；wrong/unmarked出现候选不等于内容误接受。
- 内容阈值仍为0.027525536715984344，九份要求至少2份支持且全部实际读取区域无可信冲突；仅一份可读的结果单列，不能满足本轮多副本门槛。不继承旧FPR保证；新排序是本批开发图选择的配置，不是独立泛化确认。
- 只加载冻结VAE，允许后端必要编码。inspect先报唯一候选路径及保守编码上界；第一物理条件完成后才报实测剩余时长。对照负例仍可能需要较多细调，不能沿用前端12分钟估计。安装、模型加载、读出、缓存复用与显存分别保存。
- 输出独立目录`MyDrive/CEG-WM/angle-sync-score-rank-closure-v1/runs/`。原RGB、候选和结果只读，无新增画质结论。**本Notebook到此结束，不自动执行21通道。** 数值闭环和独立画质复核通过后，才设计−20°至+20°、2°间隔的21通道布局及共享预算。
'''

def build():
    old=nbf.read(REPO/'notebooks/CEG_WM_NineRegion_FractionalCapture_V1_Colab.ipynb',4)
    cells=old.cells[:8]
    cells[0].source='''# 保存九区RGB与候选：新旧排序的完整后端对照
GPU → 全部运行；挂载原Drive并提供HF_TOKEN，无需上传代码或候选。
**不重新生成、不优化、不重新扫描；允许零参考细调和内容核验所需的VAE编码。**
78物理条件、156密钥条件、312后端路径；断线后重新全部运行可续跑。
'''
    cells[2].source=METHODS
    cells[3].source=cells[3].source.replace('angle_sync_nine_capture','angle_sync_rerank_closure').replace('CEG-WM/angle-sync-nine-capture-v1','CEG-WM/angle-sync-score-rank-closure-v1').replace('CEG-WM/angle-sync-nine-region-v1/runs/ed8e5de512aea702b3ab','CEG-WM/angle-sync-nine-capture-v1/runs/adb2289e639c3f4b631a')
    for name in ('capture.py','run_capture.py'):
        cells[4].source=cells[4].source.replace('(DRIVER_ROOT/'+repr(name)+')','(FROZEN_DRIVER/'+repr(name)+')')
    for name in ('backend.py','run_rerank.py','expected_inputs.json'):
        cells[4].source+='\n(DRIVER_ROOT/'+repr(name)+').write_text('+repr((HERE/name).read_text(encoding='utf-8-sig'))+",encoding='utf-8')\n"
    cells[7].source=cells[7].source.replace('run_capture.py','run_rerank.py')
    for title,stage in [('检查RGB、候选指纹、原top2与离线新top2','inspect'),('全部条件：共享缓存执行零参考细调及九份核验','read'),('配对结果、严格几何与全部负例','report')]:
        cells.extend([nbf.v4.new_markdown_cell('## '+title),nbf.v4.new_code_cell(f"run_stage('{stage}')")])
    cells.append(nbf.v4.new_code_cell('''from IPython.display import display
import pandas as pd
RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
summary=json.loads((RUN/'summary.json').read_text())
print('结果目录：',RUN)
print(json.dumps(summary,ensure_ascii=False,indent=2))
display(pd.read_csv(RUN/'comparison.csv'))
paired=pd.read_csv(RUN/'paired_readout.csv')
display(paired[(paired['arm']=='nine') & (paired['key']=='main')][['source','angle','margin_captured','score_captured','margin_accepted','score_accepted','margin_strict_full_chain','score_strict_full_chain','content_gain','content_loss']])
import matplotlib.pyplot as plt
fig,axes=plt.subplots(2,2,figsize=(11,6),sharex=True)
for i,sid in enumerate(('test03','test04')):
    q=paired[(paired['source']==sid)&(paired['arm']=='nine')&(paired['key']=='main')].sort_values('angle')
    for j,metric in enumerate(('accepted','strict_full_chain')):
        for order,label,marker in (('margin','Margin order','o'),('score','Score order','x')):
            values=q[order+'_'+metric].map({True:1,False:0}).where(q[order+'_status']=='completed')
            axes[i,j].plot(q['angle'],values,marker+'-',label=label)
        axes[i,j].set_title(sid+' / '+metric);axes[i,j].set_yticks([0,1]);axes[i,j].legend();axes[i,j].grid(alpha=.2)
for ax in axes[-1]:ax.set_xlabel('Attack angle, degrees; sampled points only')
fig.tight_layout();fig.savefig(RUN/'closure_comparison.png',dpi=140);display(fig);plt.close(fig)
print('paired_readout.csv：全部156条配对；candidate_paths.csv：所有候选姿态、误差、支持及冲突。')
print('region_readout.csv：各区真值/预测可见性、是否读取及身份分数；view_cache/：可续跑的标量评分。')
print('readout/：完整参考曲线及判决路径；cost_history.jsonl、model_load_history.jsonl与setup.log记录成本。')
print('本轮到此结束，不自动启动21通道；CPU检查不能替代本轮真实VAE结果。')
'''))
    nb=nbf.v4.new_notebook(cells=cells,metadata=old.metadata);nb.metadata['colab']['name']=NAME
    for i,cell in enumerate(nb.cells):
        cell.id=f'rerank-closure-{i:02d}'
        if cell.cell_type=='code':cell.outputs=[];cell.execution_count=None;compile(cell.source,f'cell{i}','exec')
    nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME);print(REPO/'notebooks'/NAME)

if __name__=='__main__':build()
