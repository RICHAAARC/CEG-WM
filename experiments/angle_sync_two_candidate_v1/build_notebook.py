import hashlib,json
from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_FixedTop2_ReferenceContent_SavedRGB_V1_Colab.ipynb'
def build():
    old=nbf.read(REPO/'notebooks/CEG_WM_MatchedSpatial_Calibrated12_Resume_V1_Colab.ipynb',4)
    cells=old.cells[:8]
    cells[0].source='''# 固定双候选：零参考细调＋内容核验（保存RGB）
GPU → 全部运行，挂载同一Drive并提供HF_TOKEN；无需上传代码。建议沿用T4。

仅加载VAE，复用24来源CAL与已完成12来源的RGB，**不生成、不优化、不改变写入**。
先读取720条CAL负例并冻结新阈值，再读取720条旧TEST条件；旧TEST本轮称为诊断集，不能再宣称新规则独立确认。
这不是快速汇总单元：需要重新执行1440条盲检测，可能跨多次Colab运行时。每条完成立即落盘；再次断线后重开此Notebook全部运行。
独立输出 `MyDrive/CEG-WM/angle-sync-fixed-top2-v1/runs/`，旧结果只读。不要并发运行两个副本。
'''
    cells[2].source='''## 固定方法与停止点
- 复用原16相位、NMS前两个候选。每个候选都从同一原始受攻击RGB独立回正，使用原零参考搜索网格；内容不参与选角或移动窗口。
- 每候选参考须通过原唯一性、排名和搜索边界规则，然后读取内容。唯一候选通过新内容阈值则接受，零个拒绝，两个歧义。保持上游NMS，不另合并收敛到相近姿态的候选。
- 单候选对照按原“参考分差最高”规则从同样的细调结果选出，用旧冻结阈值；另报单候选在新阈值下结果，区分选择与阈值影响。
- CAL阈值为全部预声明负例的两个合格候选内容分差最大值（至少0），严格大于才通过。CAL零接受由构造保证，不是独立测试或固定FPR。
- 保留角误差≤0.5°、标记/原点误差≤4像素、身份正确和内容接受的严格完整链；分别报告内容成功、几何误差与歧义。正确候选在top2不自动算闭环成功。
- 初次细搜索保持不变，因此这一步不会专门解决已有1°—1.5°残差。先判别两候选核验的实际收益，不同时改多个因素。
- 不自动执行新来源生成、角度/保留区域估计、冗余或九区。保存RGB未变，不新增画质通过声明。
'''
    cells[3].source=cells[3].source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-confirm-resume-v1','/content/drive/MyDrive/CEG-WM/angle-sync-fixed-top2-v1')
    cells[3].source+="\nDIAGNOSTIC=Path('/content/drive/MyDrive/CEG-WM/angle-sync-confirm-resume-v1/runs/11d258d9f4175b307e9f')\nDRIVER_ROOT=Path('/content/angle_sync_two_candidate_v1');DRIVER_ROOT.mkdir(parents=True,exist_ok=True)\n"
    cells[4].source=cells[4].source.replace("print('原运行只读:',SOURCE,'续跑输出:',BASE)","print('CAL只读:',CALIBRATION,'诊断RGB只读:',DIAGNOSTIC,'独立输出:',BASE)")
    for name in ('run_two.py','two_candidate.py'):
        cells[4].source+='\n(DRIVER_ROOT/'+repr(name)+').write_text('+repr((HERE/name).read_text())+",encoding='utf-8')\n"
    cells[5].source='## 环境：仅VAE编码读取'
    cells[7].source='''STAGE_RESULTS={}
def run_stage(stage):
    if not READY:raise RuntimeError('Environment unavailable')
    env=os.environ.copy();env.update({'PYTHONUNBUFFERED':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','HF_HUB_DISABLE_TELEMETRY':'1'})
    cmd=[PYTHON,DRIVER_ROOT/'run_two.py',stage,'--worker',ROOT,'--base',BASE,'--cal',CALIBRATION,'--diag',DIAGNOSTIC]
    if VALIDATION_ONLY:cmd.append('--synthetic')
    run_command(cmd,BASE/(stage+'.log'),env)
    STAGE_RESULTS[stage]='completed'
    print('Stage:',stage,'completed')
'''
    for title,stage in [('核对CAL来源隔离、冻结代码及全部保存RGB','inspect'),('执行CAL双候选负例读取（可续跑）','cal_read'),('冻结完整双候选接受规则；CAL不全则停止','freeze'),('冻结后读取12来源诊断集（可续跑）','diagnostic_read'),('核对分项结果、失败、歧义与实际成本','report')]:
        cells.extend([nbf.v4.new_markdown_cell('## '+title),nbf.v4.new_code_cell(f"run_stage('{stage}')")])
    cells.append(nbf.v4.new_code_cell('''from IPython.display import display,Markdown
RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
s=json.loads((RUN/'summary.json').read_text())
print('结果目录：',RUN)
print(json.dumps({k:v for k,v in s.items() if k not in ('stage','missing_or_failed')},ensure_ascii=False,indent=2))
import csv
rows=list(csv.DictReader((RUN/'comparison.csv').open()))
table=['|路线|核心完成/计划|原/新内容接受|原/新严格完整链|内容新增/损失|歧义|','|---|---:|---:|---:|---:|---:|']
for r in rows:
    if r['arm']=='combined' and r['key']=='main' and r['scope']=='core':
        table.append('|'+ '|'.join([r['route'],r['completed']+'/'+r['planned'],r['baseline_accept']+'/'+r['dual_accept'],r['baseline_joint']+'/'+r['dual_joint'],r['gains']+'/'+r['losses'],r['ambiguous']])+'|')
display(Markdown('\\n'.join(table)))
print('paired_readout.csv、comparison.csv；cal/和diagnostic/保留每个候选参考曲线、内容响应和成本。')
print('旧结果未改，不重新写入；新规则仅完成诊断，不自动开展下一阶段。')
'''))
    nb=nbf.v4.new_notebook(cells=cells,metadata=old.metadata);nb.metadata['colab']['name']=NAME
    for i,c in enumerate(cells):
        c.id=f'top2-saved-{i:02d}'
        if c.cell_type=='code':c.outputs=[];c.execution_count=None;compile(c.source,f'cell{i}','exec')
    nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME);print(REPO/'notebooks'/NAME)
if __name__=='__main__':build()
