from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
NAME='CEG_WM_21Channel_ReadPath_PaddingPhase_V1_Colab.ipynb'

METHODS='''## 固定核验范围
复用目标对照 `5a3e84a207681d29a358` 的全部两来源、D/score/direction、各自无内容、未写入与主/错密钥。**630物理条件、1260密钥条件**，原45攻击角不变。不生成、不优化、不运行零参考/内容后端，不改变预算、模板、排序、NMS/top2；发现前不枚举旋转。

### 路径与归因
1. `writer_common`：保存RGB按原攻击操作处理后直接VAE编码，不再补32px边，固定相位0。重建的是写入评分的输入路径；统一使用EVAL32竞争集合及保存的8bit RGB，不冒充原TRAIN8/可微写入损失数值回放。
2. `padded_single_common/deployment`：同一运行时按部署补32px灰边、零角变换、相位0编码。与1构成同运行时补边对照。
3. `padded16_common/deployment`：复用历史完整16相位候选与逐相位局部诊断，不重新扫描。另拆出 `archived_single_common/deployment`；用**同一历史编码的相位0与16相位**比较相位汇总，排除新旧硬件混淆。

主对照固定公共窗口中心范围 `[48,W−48]×[48,H−48]`，对应不补边12×12 latent窗可用范围；相位0点位严格配对。另报部署完整范围，不能把新增搜索机会解释成纯信号变化。16相位的点位更多，明确报告候选数；相位0与16相位之差含采样改善和搜索竞争，不能解释为16次独立样本。

全部路径使用原winner_score、稳定margin并列顺序、原NMS、top2。先生成盲候选，再用真位置/角度作独立评价。逐通道报告原始/NMS名次、身份排名、正确位置响应、最高错误位置峰、最高不相容真实标记及同量纲gap。最佳相位仅事后诊断，同时保存每相位成绩，绝不用于盲选。
原写入端取窗采用真坐标除8后round的格点切片；相位0真位置诊断沿用同一位置换算，不将已知位置读出当盲定位成功。

### 成本、输出与停止点
每物理条件新增2次编码，共**最多1260次新增VAE编码**，主/错密钥共享编码。VAE仅加载一次，不加载扩散生成器；复用历史16相位、无内容后端。保存630个独立记录及新单相位候选，完成项跳过；断线未完成项可重读，已终止失败不自动重试，失败/缺失保留全分母。

新旧补边相位0另报分数差、合法候选增减、赢家变化和top2回放一致性；即使有漂移，也不自动调阈值或重新扫16相位。源候选压缩文件逐项核验SHA，图像及控制记录收尾再验。新产物独立保存于 `angle-sync-read-path-v1/runs/`，旧文件只读。

无内容图仍有标记；未写入与错密钥只报告候选竞争，不当作内容误接受/FPR。画质结论沿用原图待复核状态。诊断只决定下一步优先考虑路径对齐还是载波结构，**不会自动修改任何写入或启动新实验**。
'''

def build():
    old=nbf.read(REPO/'notebooks/CEG_WM_21Channel_Objective_3Arm_V1_Colab.ipynb',4)
    cells=old.cells[:8]
    cells[0].source='''# 21通道：补边与空间相位读取路径核验
选择GPU → 全部运行；沿用Drive与HF_TOKEN，无需上传代码。
只读取已保存RGB，最多1260次VAE编码；断线后重新全部运行可续跑。
'''
    cells[2].source=METHODS
    cells[3].source=cells[3].source.replace('angle_sync_objective_ablation','angle_sync_read_path').replace('angle-sync-objective-ablation-v1','angle-sync-read-path-v1')
    cells[3].source+="\nINPUT=Path('/content/drive/MyDrive/CEG-WM/angle-sync-objective-ablation-v1/runs/5a3e84a207681d29a358')\n"
    cells[4].source=cells[4].source.replace("print('来源只读:',SOURCE,'新闭环输出:',BASE)","print('保存RGB与历史读出只读；新读取路径诊断输出:',BASE)")
    for name in ('run_path.py','path_reader.py','path_report.py','input_expected.json'):
        cells[4].source+='\n(DRIVER_ROOT/'+repr(name)+').write_text('+repr((HERE/name).read_text())+",encoding='utf-8')\n"
    cells[7].source=cells[7].source.replace("DRIVER_ROOT/'run21.py'","DRIVER_ROOT/'run_path.py'")
    cells[7].source=cells[7].source.replace("'--source',SOURCE,'--baseline',BASELINE","'--input',INPUT")
    for title,stage in [('核验源图与历史记录，冻结全部条件','inspect'),('成对编码及历史候选重排，可断点续跑','run'),('输出全量配对、相位回放和失败记录','report')]:
        cells.extend([nbf.v4.new_markdown_cell('## '+title),nbf.v4.new_code_cell(f"run_stage('{stage}')")])
    cells.append(nbf.v4.new_code_cell('''import pandas as pd
from IPython.display import display
RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
print('结果目录：',RUN)
print(json.dumps(json.loads((RUN/'summary.json').read_text()),ensure_ascii=False,indent=2))
comparison=pd.read_csv(RUN/'comparison.csv')
display(comparison[comparison.key.eq('main')][['arm','variant','completed','planned','compatible_captured']])
display(pd.read_csv(RUN/'paired_summary.csv').query("key == 'main'")[['arm','comparison','planned','completed','gains','losses']])
print('path_comparison / channel_comparison / local_phase_diagnostics / paired_path_changes / phase0_replay：完整分母与同量纲变化。')
'''))
    cells.append(nbf.v4.new_code_cell('''import matplotlib.pyplot as plt
rows=pd.read_csv(RUN/'path_comparison.csv')
variants=['writer_common','padded_single_common','archived_single_common','padded16_common','padded16_deployment']
fig,axes=plt.subplots(2,3,figsize=(16,7),sharex=True,sharey=True)
for i,sid in enumerate(['test03','test04']):
    for j,arm in enumerate(['D','score','direction']):
        ax=axes[i,j]
        for level,path in enumerate(variants):
            q=rows[rows.source.eq(sid)&rows.arm.eq(arm)&rows.key.eq('main')&rows.variant.eq(path)].sort_values('angle')
            for mask,mark,color in [(q.status.eq('completed')&q.pose_compatible_top2.eq(True),'o','#168052'),(q.status.eq('completed')&q.pose_compatible_top2.eq(False),'x','#c65b39'),(~q.status.eq('completed'),'s','#333333')]:
                ax.scatter(q.loc[mask,'angle'],[level]*int(mask.sum()),marker=mark,color=color,s=20)
        ax.set_title(sid+' / '+arm);ax.set_yticks(range(len(variants)),variants);ax.grid(alpha=.2)
        ax.set_xlabel('Attack angle (degrees)')
fig.suptitle('Original-view compatible top2: green captured, orange missed, black missing/failed')
fig.tight_layout();fig.savefig(RUN/'path_capture_comparison.png',dpi=140)
from IPython.display import Image as DisplayImage
display(DisplayImage(filename=str(RUN/'path_capture_comparison.png')));plt.close(fig)
print('本轮到此结束：未生成、未优化、未执行内容后端；原图画质结论不更新。')
'''))
    nb=nbf.v4.new_notebook(cells=cells,metadata=old.metadata);nb.metadata['colab']['name']=NAME
    for i,cell in enumerate(nb.cells):
        cell.id=f'read-path-{i:02d}'
        if cell.cell_type=='code':cell.outputs=[];cell.execution_count=None;compile(cell.source,f'cell{i}','exec')
    nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME);print(REPO/'notebooks'/NAME)

if __name__=='__main__':build()
