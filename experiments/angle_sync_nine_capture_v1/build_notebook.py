from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
NAME='CEG_WM_NineRegion_FractionalCapture_V1_Colab.ipynb'

METHODS='''## 固定范围：九区共存后的原视图捕获
- 来源为九区`ed8e5de512aea702b3ab`的test03/test04，读取nine、no_content及对应unmarked三臂，共6张已有RGB。不读private latent/cache.pt，不改原采样写入、0.048预算及16步产物。不使用仅标记旧图代替九区共存图。
- 攻击角固定13点：**44、44.5、45、45.25、45.5、45.75、46、46.25、46.5、46.75、47、47.5、48°**。通道间用0.25°采样，保留45.5°；两侧取必要外点。首次运行前固定，不根据失败加点或换图，不将离散成功称连续覆盖。
- 2来源×3臂×13角=**78物理条件**，各读main/wrong两密钥=**156密钥条件、312通道记录**。每条件16相位，两个密钥共享编码，计划**1248次VAE编码**。不扩展裁剪笛卡尔积，不跑零参考精调、内容后端或新的CAL。
- 攻击端沿用512图灰填充128至768再旋转，不缩放、不裁剪，模型前确认整幅原图和两个标记支持都保留。旋转测试图是评价操作，不是检测端旋转搜索。
- **检测只看接收RGB、key和冻结公共码本**，原视图空间盲扫，保持16相位、top2、4个合法身份及32个EVAL负模板。检测不获得本图实际身份、位置、角度、嵌入臂或来源。零角重采样保留原实现；发现前只用view=0，没有旋转角枚举。
- 逐通道捕获要求原坐标/方向身份正确且位置误差≤16px，属于原前端捕获判据，不等于最终几何0.5°/4px或内容可读。两标记同在top2允许同时正确，不视为歧义。
- top2确定后才做真值审计。保存完整合法候选、真峰、最强错误位置峰、同量纲score_gap/margin_gap、原始/NMS名次、定位误差、16相位真值近邻诊断。未进合法表的真候选保持null，近邻最优相位只解释失败，不代替盲捕获。
- `no_content/main`仍含两个坐标标记，是“没有内容的标记正对照”。wrong/unmarked报告候选数量、最高竞争响应及名义坐标偶合；不能把未命中名义坐标当零误报。本轮不输出内容接受率或FPR。
- 刚验证有效的载波支持可读区域规则、内容阈值0.027525536715984344、两份支持/冲突规则全部冻结嵌入，**本轮不调用后端**。因此不宣称这轮已验证偏角下完整闭环，也不声称整个方法完全没有候选后的参考旋转细调。
- 相比旧扫描仅省去未使用的参考模板匹配，坐标模板算术、候选排序和NMS不变；工程检查对比冻结扫描器。无额外VAE编码；模型单次加载，只调用VAE编码器。整条件落盘，完成项续跑复用；中断读取记账后原协议重放，失败保留不自动重试。
- 单独记录安装、模型加载、扫描、事后审计、落盘和显存；第一条件完成才按实测给剩余时长估计。运行总时间不能用纯编码时间代替。
- 读出来源各自/共同的捕获点与缺口后，再决定下一次多通道配置。±20°宽40°，10个间隔2°中心只跨18°；本轮不自动给部署通道数，更不假定增加通道共享预算后仍有相同捕获带。
- 新输出`MyDrive/CEG-WM/angle-sync-nine-capture-v1/runs/`。旧图/结果只读，新图0、优化0、无4新来源复核。画质沿用旧待复核状态，无新增自然度结论。
'''


def build():
    old=nbf.read(REPO/'notebooks/CEG_WM_NineRegion_SupportVisibility_V1_Colab.ipynb',4)
    cells=old.cells[:8]
    cells[0].source='''# 保存九区RGB：45°/47°原视图盲发现与小数偏角捕获
GPU → 全部运行；挂载原Drive并提供HF_TOKEN，无需上传代码。
78物理条件、156密钥条件；**不生成、不优化、不运行后端**。
暂停新来源复核，先回答两通道之间是否存在盲发现缺口。
'''
    cells[2].source=METHODS
    cells[3].source=cells[3].source.replace('angle_sync_support_visibility_worker','angle_sync_nine_capture_worker').replace('angle_sync_support_visibility_frozen','angle_sync_nine_capture_frozen').replace('angle_sync_support_visibility_v1','angle_sync_nine_capture_v1').replace('CEG-WM/angle-sync-support-visibility-v1','CEG-WM/angle-sync-nine-capture-v1')
    for name in ('support_reader.py','run_support.py'):
        cells[4].source=cells[4].source.replace('(DRIVER_ROOT/'+repr(name)+')','(FROZEN_DRIVER/'+repr(name)+')')
    for name in ('capture.py','run_capture.py'):
        cells[4].source+='\n(DRIVER_ROOT/'+repr(name)+').write_text('+repr((HERE/name).read_text(encoding='utf-8-sig'))+",encoding='utf-8')\n"
    cells[7].source=cells[7].source.replace('run_support.py','run_capture.py')
    for title,stage in [('只读检查6张RGB、冻结资产与旋转支持区','inspect'),('13角度原视图盲扫：固定16相位与top2','read'),('捕获范围、通道交接缺口及对照响应','report')]:
        cells.extend([nbf.v4.new_markdown_cell('## '+title),nbf.v4.new_code_cell(f"run_stage('{stage}')")])
    cells.append(nbf.v4.new_code_cell('''from IPython.display import display, Image as DisplayImage
import pandas as pd
RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
summary=json.loads((RUN/'summary.json').read_text())
print('结果目录：',RUN)
print(json.dumps(summary,ensure_ascii=False,indent=2))
table=pd.read_csv(RUN/'capture_curves.csv')
display(table[(table['arm']=='nine') & (table['key']=='main')])
display(pd.read_csv(RUN/'controls.csv'))
display(DisplayImage(filename=str(RUN/'capture_curves.png')))
print('capture_curves.csv：各来源/臂/角度/密钥的任一和双通道捕获、候选响应。')
print('channel_curves.csv：每通道身份/定位、原始和NMS名次、真/假峰及同量纲gap。')
print('readout/：全部候选压缩包及16相位真值近邻诊断；后者不进入盲检测。')
print('共同捕获区间仅代表所测网格，不是连续覆盖或下一轮通道间隔保证。')
print('本轮到此停止，无后端、无新写入、无自动增加角度/通道/来源。')
'''))
    nb=nbf.v4.new_notebook(cells=cells,metadata=old.metadata);nb.metadata['colab']['name']=NAME
    for i,cell in enumerate(nb.cells):
        cell.id=f'nine-capture-{i:02d}'
        if cell.cell_type=='code':cell.outputs=[];cell.execution_count=None;compile(cell.source,f'cell{i}','exec')
    nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME);print(REPO/'notebooks'/NAME)


if __name__=='__main__':build()
