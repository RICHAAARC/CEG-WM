from pathlib import Path
import json,nbformat as nbf
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
NAME='CEG_WM_SubjectPriority_21Channel_SizeBudget_2x2_V1_Colab.ipynb'
METHODS='''## 四组配置与固定停止点
- 主体优先、全图合法范围，不再设128px硬上限。CPU整数规划已为两个来源各找到21个半径4.5支持，旧零参考与九份内容位置/掩模保持不动，无需启用宫格内移位。目标为主体内部位置数量优先、再最小化支持区最大距离的平方和；不是最小最大距离。最远支持距离约148/199px，不声称全部标记靠近主体或主体保留就能保留全部标记。
- 两个来源test03/test04复用旧缓存，不生成来源。每来源A/B/C/D及D_no_content，共10张新图、160次有效更新。每图固定初始化16步；中断恢复完整参数/Adam检查点，失败不增加预算重试。
- A半径3.5/原同步预算，B半径4.5/原同步预算，C半径3.5/同步平方幅度×4，D半径4.5/同步平方幅度×4。均12×12读取窗；渐消外/内半径分别3.5/2.5与4.5/3.5。基础身份密钥和24×24载波中心裁片一致，支持、渐消和读取模板一起变更；四组每来源共用位置及通道分配。
- 21个C=-20,-18,…,20；整个(A,B,C)按-C预旋转，旋转后再次乘同一支持。真实支持不重叠，读窗可重叠。两套布局合并为同一公共坐标/方向字典，所有来源、配置、主/错密钥均使用该字典；检测无当前来源、mask、实际布局或嵌入记录输入。原坐标身份给出后端几何；参考/内容位置两来源相同，无需按来源切换。
- 主体mask来自保存的无水印RGB。本轮是冻结有限公开布局，不声称实现采样时注入前预览选址，也不做裁剪模拟。旧128px失败及旧21通道结果不覆盖。
- 预算分母为旧三个24×24窗并集1600 latent格，绝不按新布局扩大。设旧总范数上限B=0.048×旧宿主并集范数：A/B的同步、参考、内容平方范数配额为0.5/0.25/0.25×B²；C/D为2/0.25/0.25×B²。增强总相对L2上限0.048√2.5≈0.075895。D_no_content省略内容配额，不重分配。写入后记录真实stored dtype的全场和每分量范数。
- 同一身份rank+空间margin竞争目标、训练负例、Adam.lr=0.08、固定模板×96初始化；参考/内容目标与旧版一致。21中心编码视图+3参考内容视图/更新；160步共3840训练编码视图和4000反传调用，16步不等于旧耗时。冻结SD3.5/VAE；这是逐图优化，不是共享嵌入器训练。
- 前端45角=21中心+20中点+旧种子20261210固定4小数角。10新标记图及2旧未写入图共540物理条件；每新图主/错密钥，未写入共享一次编码评估小/大载波主/错四字典，共1260密钥/模板条件。原视图16相位、winner_score排序、原NMS/top2；前端计划8640次VAE编码，模板数不增加编码数。
- 后端只取旧固定[-20,-9,0,9,20]：60物理条件、140密钥/模板条件。40正例和100内容负例，包括D无内容、全部配置错密钥和未写入两种读取模板。所有计划路径均运行，不按定位成败筛选。未进后端的其他角明确不计闭环成功。
- 后端原零参考细调、实际载波支持可见性、九份内容阈值和两份支持/无可信冲突规则不变。直接/盲/真值回正分别报告，真值仅后置诊断；原≤0.5°/≤4px严格几何标准保留。发现前不枚举旋转图像；候选后已有细调保留。扩展码本未完整校准FPR，0/N不作FPR保证。
- 每来源逐通道报告16相位真位置score/margin（仅事后诊断）、最高假位置峰、同量纲gap、raw/NMS排名、top2、方向相容性；真实标记但未转正占据top2单列，不能算方向成功。均不删除失败。
- 完成路径跳过，显式失败保留，后端标量缓存每64个新视图落盘；一个结果目录只运行一个进程。首次完成图/条件后提供实测外推，不承诺未经测量的时间。模型加载、写入、编码、反传、显存和安装分别记录。
- 全部10张新图整体和局部检查自然度、提示词与固定纹理，特别test04天空。允许细节变化，不设PSNR门槛。只做这四组，不自动增加强度/步数、来源、裁剪或通道；本Notebook到此结束。
'''

def build():
 old=nbf.read(REPO/'notebooks/CEG_WM_21Channel_NineRegion_Coexistence_V1_Colab.ipynb',4)
 closure=nbf.read(REPO/'notebooks/CEG_WM_NineRegion_ScoreRank_Closure_V1_Colab.ipynb',4)
 cells=old.cells[:8]
 cells[0].source='''# 主体优先21方向标记：载波大小×同步预算四组
选择GPU → 全部运行。挂载原Drive、沿用HF_TOKEN Secret，**无需上传代码**。
10张新图 /160次联合更新 /540前端物理条件 /140后端密钥条件。
独立目录：`MyDrive/CEG-WM/angle-sync-subject-priority-factorial-v1/runs/`。真实模型结果需运行后判断。
'''
 cells[2].source=METHODS
 cells[3].source=cells[3].source.replace('angle_sync_21channel','angle_sync_subject_priority_factorial').replace('angle-sync-21channel-v1','angle-sync-subject-priority-factorial-v1')
 cells[4].source=closure.cells[4].source
 for name in ('run_rerank.py','expected_inputs.json'):
  cells[4].source=cells[4].source.replace('(DRIVER_ROOT/'+repr(name)+')','(FROZEN_DRIVER/'+repr(name)+')')
 for name in ('method21.py','reader21.py','run21.py','factorial_report.py'):
  cells[4].source+='\n(DRIVER_ROOT/'+repr(name)+').write_text('+repr((HERE/name).read_text())+",encoding='utf-8')\n"
 cells[4].source+='\n(DRIVER_ROOT/"public_layout.json").write_text('+repr((HERE/'assets/public_layout.json').read_text())+",encoding='utf-8')\n"
 for title,stage in [('检查来源、预算及两套公开布局','inspect'),('10张图写入与固定前后端评价，可断线续跑','run'),('四组配对、全部失败及负例汇总','report')]:
  cells.extend([nbf.v4.new_markdown_cell('## '+title),nbf.v4.new_code_cell(f"run_stage('{stage}')")])
 cells.append(nbf.v4.new_code_cell('''from IPython.display import display,Image as DisplayImage
import pandas as pd
RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
print('结果目录：',RUN)
print(json.dumps(json.loads((RUN/'summary.json').read_text()),ensure_ascii=False,indent=2))
display(DisplayImage(filename=str(RUN/'public_layout.png')))
capture=pd.read_csv(RUN/'capture_curves.csv')
display(capture.groupby(['source','arm','key'],dropna=False).agg(completed=('status',lambda x:(x=='completed').sum()),captured=('pose_compatible_top2','sum')))
display(pd.read_csv(RUN/'closure_readout.csv'))
print('channel_curves保留逐身份score/margin/gap、16相位与排名；region_readout逐区；candidate_paths完整候选；writer_cost实际预算和成本。')
'''))
 cells.append(nbf.v4.new_markdown_cell('## 全部新图自然度与局部支持复核\n左旧无水印、右新图；允许自然细节变化。图片不足保留缺失。'))
 cells.append(nbf.v4.new_code_cell('''from PIL import Image
layout=json.loads((RUN/'public_layout.json').read_text())['geometry']
for sid in ('test03','test04'):
    with Image.open(SOURCE/'ABC_spatial/images'/sid/'unmarked/image.png') as im:clean=im.convert('RGB')
    for arm in ('A','B','C','D','D_no_content'):
        path=RUN/'images'/sid/arm/'image.png'
        if not path.exists():print(sid,arm,'missing retained');continue
        with Image.open(path) as im:marked=im.convert('RGB')
        panel=Image.new('RGB',(1024,512));panel.paste(clean,(0,0));panel.paste(marked,(512,0))
        print(sid,arm,'quality review pending');display(panel)
        specs=layout[sid]['components']
        tiles=[]
        for spec in specs:
            x,y=spec['point'];half=spec['side']*4;box=(x-half,y-half,x+half,y+half)
            tile=Image.new('RGB',(256,128));tile.paste(clean.crop(box).resize((128,128)),(0,0));tile.paste(marked.crop(box).resize((128,128)),(128,0));tiles.append(tile)
        for start in range(0,len(tiles),8):
            part=tiles[start:start+8];sheet=Image.new('RGB',(1024,128*((len(part)+3)//4)))
            for i,tile in enumerate(part):sheet.paste(tile,((i%4)*256,(i//4)*128))
            print([x['name'] for x in specs[start:start+8]]);display(sheet)
print('本轮停止，不自动扩展配置、来源或攻击。')
'''))
 nb=nbf.v4.new_notebook(cells=cells,metadata=old.metadata);nb.metadata['colab']['name']=NAME
 for i,cell in enumerate(nb.cells):
  cell.id=f'subject-factorial-{i:02d}'
  if cell.cell_type=='code':cell.outputs=[];cell.execution_count=None;compile(cell.source,f'cell{i}','exec')
 nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME);print(REPO/'notebooks'/NAME)
if __name__=='__main__':build()
