from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_MatchedSpatial_Calibrated12_ReadResume_V2_Colab.ipynb'
def build():
    old=nbf.read(REPO/'notebooks/CEG_WM_MatchedSpatial_Calibrated12_Resume_V1_Colab.ipynb',4)
    cells=old.cells[:8]
    cells[0].source='''# 12来源：仅续跑检测（V2）
选择GPU（建议沿用T4）→ 全部运行，挂载同一Google Drive，提供HF_TOKEN。
固定接回已有运行 `11d258d9f4175b307e9f`。无需上传代码。

跳过所有已完成检测；先留档中断占位，再按原规则重试；保留明确failed记录，不按失败结果挑选或重试。
最近核验为248/720完成、1条中断、471条缺失；实际以Drive当前文件为准。
**只加载VAE读取，禁止生成、写入及优化。** 0.048预算、16次已提交更新、阈值和检测规则完全沿用。
在同一运行目录补齐检测，保留原结果身份；中断额外计算仍单独记录。
再次断线时重新打开本Notebook并全部运行即可。不要同时开启两个续跑运行时。'''
    cells[2].source='## 固定原方法与输出目录；仅修复中断恢复'
    cells[3].source+="\nRUN=BASE/'runs/11d258d9f4175b307e9f'\nDRIVER=Path('/content/angle_sync_read_resume_v2.py')\n"
    cells[4].source+='\nDRIVER.write_text('+repr((HERE/'run_read_resume.py').read_text())+",encoding='utf-8')\n"
    cells[5].source='## 环境：仅加载冻结VAE进行读取'
    cells[7].source='''STAGE_RESULTS={}
def run_stage(stage):
    if not READY:raise RuntimeError('Environment unavailable')
    if stage!='inspect' and STAGE_RESULTS.get('inspect')!='completed':
        raise RuntimeError('Inspection must complete first')
    env=os.environ.copy();env.update({'PYTHONUNBUFFERED':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','HF_HUB_DISABLE_TELEMETRY':'1'})
    run_command([PYTHON,DRIVER,stage,'--worker',ROOT,'--run',RUN],BASE/('read_resume_v2_'+stage+'.log'),env)
    status='completed'
    if stage=='read' and json.loads((RUN/'summary.json').read_text())['completed_conditions']!=720:status='incomplete'
    STAGE_RESULTS[stage]=status
    print('Stage:',stage,status)
'''
    cells += [nbf.v4.new_markdown_cell('## 核对已有写入与冻结方法'),nbf.v4.new_code_cell("run_stage('inspect')"),
        nbf.v4.new_markdown_cell('## 跳过完成记录，恢复未完成检测'),nbf.v4.new_code_cell("run_stage('read')"),
        nbf.v4.new_markdown_cell('## 更新汇总并生成画质复核材料'),old.cells[17],old.cells[18],old.cells[19]]
    cells[13].source=cells[13].source.replace("if (BASE/'latest_run.json').exists():", "if (RUN/'summary.json').exists():").replace("RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root']);s=", "s=")
    nb=nbf.v4.new_notebook(cells=cells,metadata=old.metadata)
    nb.metadata['colab']['name']=NAME
    for i,c in enumerate(nb.cells):
        c.id=f'read-resume-v2-{i:02d}'
        if c.cell_type=='code':
            c.outputs=[];c.execution_count=None;compile(c.source,f'cell{i}','exec')
    nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME)
    print(REPO/'notebooks'/NAME)
if __name__=='__main__':build()
