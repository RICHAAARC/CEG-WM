from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_ABC45_Confirm4_ReportRepair_V1_Colab.ipynb'

def build():
 cells=[nbf.v4.new_markdown_cell('''# ABC45四来源：仅修复报告导出
**CPU运行时 → 全部运行。无需GPU或HF_TOKEN，不重新写入、不重新读取模型。**
已完成的4张图、64次更新、88份读取JSON全部复用。
原错误是CSV列名取第一行，而空的`correct_candidate`在后续行变成额外列；不是优化或VAE失败。
本版按字段含义排除嵌套诊断，统一所有行的列集合；缺失分数仍为空，不变成0，不更改捕获判据。
结果另存到本轮原目录下`report_repair_v1/`，保留原部分CSV与日志。输入不完整就明确报告，不运行任何补算。
'''),nbf.v4.new_code_cell("from google.colab import drive\ndrive.mount('/content/drive')"),
 nbf.v4.new_markdown_cell('## 1. 固定已有运行，只安装报告代码'),
 nbf.v4.new_code_cell('''import sys,json,subprocess
from pathlib import Path
RUN=Path('/content/drive/MyDrive/CEG-WM/angle-sync-abc45-confirm4-v1/runs/ffd7bfbe2b6e5ab82142')
LOCAL=Path('/content/angle_sync_abc45_confirm4_report_repair_v1');LOCAL.mkdir(parents=True,exist_ok=True)
if not (RUN/'run.json').exists():raise FileNotFoundError('请挂载保存本轮结果的同一Drive：'+str(RUN))
'''+"(LOCAL/'repair_report.py').write_text("+repr((HERE/'repair_report.py').read_text())+",encoding='utf-8')\n"),
 nbf.v4.new_markdown_cell('## 2. 从88份已有结果重建CSV、汇总和曲线\n只做文件读取、哈希检查和绘图。不会调用原Notebook的run阶段。'),
 nbf.v4.new_code_cell("subprocess.run([sys.executable,'-u',str(LOCAL/'repair_report.py'),'--run',str(RUN)],check=True)"),
 nbf.v4.new_code_cell('''from IPython.display import display,Image as DisplayImage
REPORT=RUN/'report_repair_v1'
summary=json.loads((REPORT/'summary.json').read_text())
print('修复结果目录：',REPORT)
print(json.dumps(summary,ensure_ascii=False,indent=2))
display(DisplayImage(filename=str(REPORT/'capture_curves.png')))
print('只修复报告，未调用模型；本轮到此结束。')
'''),
 nbf.v4.new_markdown_cell('## 3. 查看已生成的四张图\n左：原未写入图，右：本轮标记图。只读取PNG；自然度仍需检查，不自动授予画质通过。'),
 nbf.v4.new_code_cell('''from PIL import Image
source=Path(json.loads((RUN/'run.json').read_text())['source_run'])
for sid in ('test03','test04','test05','test06'):
    original=source/'ABC_spatial/images'/sid/'unmarked/image.png'
    marked=RUN/'images'/sid/'marked.png'
    if not original.exists() or not marked.exists():print(sid,'missing image retained');continue
    with Image.open(original) as im:clean=im.convert('RGB')
    with Image.open(marked) as im:watermarked=im.convert('RGB')
    panel=Image.new('RGB',(1024,512));panel.paste(clean,(0,0));panel.paste(watermarked,(512,0))
    print(sid,'quality review pending');display(panel)
''')]
 nb=nbf.v4.new_notebook(cells=cells,metadata={'colab':{'name':NAME},'kernelspec':{'name':'python3','display_name':'Python 3'}})
 for i,c in enumerate(cells):
  c.id=f'abc45-report-repair-{i:02d}'
  if c.cell_type=='code':compile(c.source,f'cell{i}','exec')
 nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME)
 print(REPO/'notebooks'/NAME)
if __name__=='__main__':build()
