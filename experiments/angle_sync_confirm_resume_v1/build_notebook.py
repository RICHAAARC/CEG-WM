import ast,base64,hashlib,json,zlib
from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_MatchedSpatial_Calibrated12_Resume_V1_Colab.ipynb'
def build():
    nb=nbf.read(REPO/'notebooks/CEG_WM_MatchedSpatial_Calibrated12_Confirmation_Colab.ipynb',4)
    encoded=next(n.value for n in ast.walk(ast.parse(nb.cells[4].source)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>1000)
    files=json.loads(zlib.decompress(base64.b64decode(encoded)))
    files['run_resume.py']=(HERE/'run_resume.py').read_text()
    raw=json.dumps(files,ensure_ascii=False).encode();sha=hashlib.sha256(raw).hexdigest();payload=base64.b64encode(zlib.compress(raw,9)).decode()
    for c in nb.cells:
        c.source=c.source.replace('/content/angle_sync_calibrated_confirm_v1','/content/angle_sync_confirm_resume_v1')
        c.source=c.source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-calibrated-confirm-v1','/content/drive/MyDrive/CEG-WM/angle-sync-confirm-resume-v1')
    nb.cells[0].source='''# 12来源断点续跑：复用75张已有输出
GPU → Run all，挂载原Drive并提供HF_TOKEN，无需上传代码。建议继续使用T4；其他设备环境单独记录。

原运行36525b7a5b461ec1a827只读；新结果写入`MyDrive/CEG-WM/angle-sync-confirm-resume-v1/runs/`。
先校验并复制原来源缓存、已完成图像及优化检查点；不重新生成来源、不重新写入已完成单元。
恢复未完成单元的参数及Adam状态；写入目标、0.048预算、读取器、冻结阈值不变。

**中断那次计算不丢账。ABC_spatial/test04从已提交的3步恢复，重做未提交第4步，最终完成16次有效更新。
该单元总尝试预计17次（含1次中断），损失耗时未知；不称为原16次总计算预算的严格复核。**
数值表现仍完整报告；恢复成本单独报告。其余已完成单元不动，剩余来源按原规则执行。
不按读取失败补优化，不调阈值，不扩多通道/九区。'''
    nb.cells[2].source+='\n\n本续跑保留16次已提交更新，但中断重算使受影响单元超过原总尝试数。`frozen_budget_confirmation_pass`不会因恢复后数值成功自动通过。原目录及全部失败保留。'
    nb.cells[3].source+="\nSOURCE=Path('/content/drive/MyDrive/CEG-WM/angle-sync-calibrated-confirm-v1/runs/36525b7a5b461ec1a827')\n"
    nb.cells[4].source=f'''raw=zlib.decompress(base64.b64decode({payload!r}));assert hashlib.sha256(raw).hexdigest()=={sha!r}
for name,text in json.loads(raw).items():
    path=ROOT/name
    if not path.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Unsafe embedded path')
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8')
print('原运行只读:',SOURCE,'续跑输出:',BASE)
'''
    s=nb.cells[7].source.replace("ROOT/'run_confirmation.py'","ROOT/'run_resume.py'").replace("'--calibration',CALIBRATION","'--calibration',CALIBRATION,'--source',SOURCE")
    s=s.replace("if stage=='prepare':ok=s['completed_sources']==12","if stage=='restore':ok=(RUN/'restore_complete.json').exists()")
    s=s.replace("env=os.environ.copy();", "if stage=='read' and STAGE_RESULTS.get('write')!='completed':\n        STAGE_RESULTS[stage]='not_executed_incomplete_write';return\n    env=os.environ.copy();")
    nb.cells[7].source=s
    nb.cells[8].source='## 1. 检查CAL、原运行和12个来源缓存（不生成）'
    nb.cells[10].source='## 2. 复制并验证已有缓存、75张输出和检查点；旧目录只读'
    nb.cells[11].source="run_stage('restore')\n"
    nb.cells[12].source='## 3. 跳过已完成单元；恢复参数与Adam，执行尚未完成的更新'
    nb.cells[17].source=nb.cells[17].source.replace("print('12来源复核结果目录：',RUN)","print('12来源续跑结果目录：',RUN)")
    nb.cells[17].source+="\nif 's' in globals():print('中断额外尝试:',s.get('abandoned_attempts'),'恢复单元:',s.get('interrupted_units'),'原目录未变:',s.get('source_unchanged'))\n"
    nb.metadata['colab']['name']=NAME;nb.metadata['payload_sha256']=sha
    for i,c in enumerate(nb.cells):
        c.id=f'confirm-resume-{i:02d}'
        if c.cell_type=='code':compile(c.source,f'cell_{i}','exec')
    nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME)
    (HERE/'delivery_identity.json').write_text(json.dumps({'payload_sha256':sha,'parent_notebook':'CEG_WM_MatchedSpatial_Calibrated12_Confirmation_Colab.ipynb'},indent=2))
    print(REPO/'notebooks'/NAME)
if __name__=='__main__':build()
