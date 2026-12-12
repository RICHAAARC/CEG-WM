from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
NAME='CEG_WM_FixedTop2_CoordinatePair_Backend_V1_Colab.ipynb'

METHODS='''## 保存RGB双坐标后端对照
输入固定为三组目标对照 `5a3e84a207681d29a358`：两来源 × 七类图像 × 五角度，共 **70物理条件、140主/错密钥条件（30正例、110负例）**。全部运行，不只选择此前5个有希望的条件。原读出、原图只读；不生成、不优化，不重新扫描/排序，不增加top2，不增加发现前旋转搜索。

原流程完整复用保存记录，并用冻结判决函数重放核对。新增至多一条双坐标分支：两候选须不同公开坐标和方向身份、坐标非退化、固定尺度长度差≤32px；拟合角在公开 `[-20°,20°]` 内。该分支入口及细调内部均不再用方向标签C±2°拒绝；C误差仍记录。原单候选分支保持原范围。

### 固定细调和接受
双点拟合中心附近：粗角偏移−2°至2°/0.5°，每角九个xy偏移 `{−2,0,2}px`；随后原细角偏移−0.75°至0.75°/0.25°及25个xy偏移 `{−1,−0.5,0,0.5,1}px`。每分支最多81+175个参考测试点；仅此新分支所有角度也限公开范围，边缘测试点不外推。每个视图从原受攻击RGB独立采样。参考可见性保留，参考margin选择唯一姿态；不要求参考rank1、不以搜索边界拒绝、不用内容选角。

旧候选先、新候选后；沿用原等价判定（角差≤0.5°且公共锚点/原点最大映射差≤4px）分组，组内按参考margin选代表，同分优先旧记录。该步骤只看几何/参考；不凭内容挑组内结果。唯一姿态类通过内容则接受，多个不等价类通过则歧义，无通过则拒绝。

内容模板、密钥、统计/阈值、实际载波支持可见性、至少两份支持且无可信冲突均不改。冻结实现另含“仅一份可读且通过”的单副本类别，仍单独记录，不冒称多副本成功。最终内容接受为主；0.5°/4px严格几何独立报告。原图/真角只在攻击与事后审计使用，检测函数不接收这些信息；旧真值回正与直接读取数值复用，不增加真值读取。

### 成本、续跑与停止
仅加载VAE编码器一次，主/错密钥共享新增姿态编码；保存标量参考/内容缓存，复用原分支已有标量读出，不读私有嵌入latent。检查阶段打印满足双点条件的分支数及257次/分支的最坏编码上限；实际因边界、重复和缓存减少，不能据此承诺运行时间。每条件结束给出耗时估计、编码次数、显存。断线后重新全部运行即可续跑；已完成或明确失败项不自动重做，突然中断的部分缓存可复用，未记录的中断耗时不伪报。

独立输出 `angle-sync-pair-backend-v1/runs/`；全部140条保留失败/缺失分母。报告内容新增/损失、严格几何、负例、歧义、每分支是否真正读取、每副本分数与支持/冲突。开发改善检查要求有内容新增、无旧成功损失、无新增负例接受；不以严格几何作内容通过门槛，不继承旧阈值的FPR保证。完成后停止，不自动开展新写入或校准。保存图未变，不新增画质通过声明。
'''

def build():
    old=nbf.read(REPO/'notebooks/CEG_WM_21Channel_Objective_3Arm_V1_Colab.ipynb',4)
    cells=old.cells[:8]
    cells[0].source='# 固定top2：增加不受方向标签截断的双坐标后端\n选择GPU → 全部运行。Drive/HF_TOKEN沿用已有设置，无需上传代码。可断线续跑。'
    cells[2].source=METHODS
    cells[3].source=cells[3].source.replace('angle_sync_objective_ablation','angle_sync_pair_backend').replace('angle-sync-objective-ablation-v1','angle-sync-pair-backend-v1')
    cells[3].source+="\nINPUT=Path('/content/drive/MyDrive/CEG-WM/angle-sync-objective-ablation-v1/runs/5a3e84a207681d29a358')\n"
    cells[4].source=cells[4].source.replace("print('来源只读:',SOURCE,'新闭环输出:',BASE)","print('旧RGB/候选/读出只读；新双坐标后端输出:',BASE)")
    for name in ('run_pair.py','pair_backend.py','pair_report.py','input_expected.json'):
        cells[4].source+='\n(DRIVER_ROOT/'+repr(name)+').write_text('+repr((HERE/name).read_text(encoding='utf-8'))+",encoding='utf-8')\n"
    cells[7].source=cells[7].source.replace("DRIVER_ROOT/'run21.py'","DRIVER_ROOT/'run_pair.py'").replace("'--source',SOURCE,'--baseline',BASELINE","'--input',INPUT")
    for title,stage in [('核验旧文件、固定候选和几何分支规模','inspect'),('有限双坐标细调与内容核验，可续跑','run'),('全量新旧配对、负例、成本与完整性报告','report')]:
        cells.extend([nbf.v4.new_markdown_cell('## '+title),nbf.v4.new_code_cell(f"run_stage('{stage}')")])
    cells.append(nbf.v4.new_code_cell('''import pandas as pd
from IPython.display import display
RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
print('结果目录：',RUN)
print(json.dumps(json.loads((RUN/'summary.json').read_text()),ensure_ascii=False,indent=2))
display(pd.read_csv(RUN/'comparison.csv'))
print('paired_readout.csv:内容新增/损失与独立严格几何；candidate_paths.csv:执行/未执行、支持/冲突；region_readout.csv:各副本；readout/:参考全曲线及候选。')
print('本轮到此结束：未生成、未优化、未重新扫描；CPU工程检查不是模型结果。')
'''))
    nb=nbf.v4.new_notebook(cells=cells,metadata=old.metadata);nb.metadata['colab']['name']=NAME
    for i,cell in enumerate(nb.cells):
        cell.id=f'pair-backend-{i:02d}'
        if cell.cell_type=='code':cell.outputs=[];cell.execution_count=None;compile(cell.source,f'cell{i}','exec')
    nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME);print(REPO/'notebooks'/NAME)

if __name__=='__main__':build()
