from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
NAME='CEG_WM_21Channel_NineRegion_Coexistence_V1_Colab.ipynb'
METHODS='''## 固定配置与停止点
- 两开发来源test03/test04，复用原z18缓存及未写入RGB，不重新准备来源。冻结SD3.5和VAE，采样轨迹逐图联合优化；不是一次前向通用嵌入器。
- 每来源nine和no_content两张，共4张新图，每图从固定初始化总计16步，共64次有效更新。断线恢复最后完整参数/Adam检查点；未提交迭代的预留与重算单独记录，不能按失败追加有效更新。
- 全图总共21个方向身份，目标抵消角−20、−18、…、20；整个(A,B,C)模板按−C预旋转。不是每个内容区21份，也不是在中心叠21份。公开21身份字典对所有臂和密钥相同，额外TRAIN8/EVAL32密钥分离。
- 新标记采用12×12 latent读取窗（96px），实际径向支持外半径3.5、内半径2.5 latent，32个非零格。固定分散位置由旧内容/参考公开支持掩模的可放置空间确定，未看生成结果；全部坐标、C分配、预旋转符号及支持图在inspect阶段保存。方向序号i映射到布局索引(8*i)%21，使邻近方向分散在不同位置。
- 九份内容仍用原16×16读取窗、原位置派生模板和实际掩模；零参考仍24×24窗。全部标记/参考/内容的实际非零latent支持互不重叠；读取窗允许重叠。模型的RGB影响不保证局限于这些掩模。
- 绝对上限=`0.048 × norm(z18 * 旧三个24×24窗并集)`，并集固定1600 latent格。标记总平方幅度份额50%，21份均分；参考25%；九份内容共25%。no_content省去内容份额，不重新分配。所有分量实际联合范数和存储dtype舍入后配额均检查；不扩大旧分母。
- 21个标记中心各编码一次，使用身份排名+既有空间margin竞争目标，整体权重0.4；参考/内容在−20/0/20真值往返训练视图整体权重0.6。每次联合更新24个编码/反传视图，再沿生成尾段回传一次；仍16步，但比旧5视图更新更贵。实报成本，不承诺十几分钟。
- 评价角度：21中心+20交界整数+固定种子20261210生成4个小数角，共45角。nine/no_content/unmarked ×2来源=270物理条件，main/wrong共540密钥读出。原视图16相位共享编码，前端共4320次编码；不对接收图枚举旋转角。
- 仅预声明−20、−9、0、9、20这5角执行完整后端：30物理条件、60密钥条件，其中10个nine/main正例和50个内容负例。全部这些条件都运行，不按捕获成功筛选；其他角明确只测前端，不声称内容闭环。
- 冻结winner_score排序、同分时原margin排序、原NMS、top2；无truth/原图/嵌入记录参与检测。实际标记位置与方向只在候选冻结后作事后评价，逐通道记录全部16相位近真位置诊断，最佳相位不能作为盲捕获证据。
- 后端复用原两锚点联合/单候选回退、零参考细调、实际载波支持可读区域、原内容统计和阈值0.027525536715984344。所有区域读完后，至少两份支持且无可信身份冲突才多副本接受；姿态类代表由参考选定，不用内容选角。正向/盲回正/真值回正分别输出。
- 真值仅用于最后oracle/误差审计。保持角误差≤0.5°、原点/标记误差≤4px的严格诊断；内容成功不等于精确几何成功。新码本完整规则未校准，负例0/N不代表FPR保证。
- 原始候选保存压缩包；后端跨密钥复用精确视图的标量缓存，每64个参考视图保存。完成条件跳过，中断读取保留记录后续读，显式失败保留不自动重试；Run all可续跑。一个结果目录仅允许一个运行进程。
- 数值通过要求完整分母：180个有标记主密钥前端条件均有方向兼容的正确top2，84个中心条件对应通道都进入top2，10个后端正例全部内容/严格链通过，50负例均不接受。捕获、闭环、各通道失败分别保留，不以平均掩盖缺口。
- 全部4张新图需整体和局部自然度复核，尤其test04天空。允许自然细节变化，无PSNR硬门槛。此轮不加裁剪、不扩大来源、不追加预算/步数、不自动执行后续实验；45个离散点不构成连续覆盖保证。
'''

def build():
 old=nbf.read(REPO/'notebooks/CEG_WM_NineRegion_Redundancy_Closure_V1_Colab.ipynb',4)
 closure=nbf.read(REPO/'notebooks/CEG_WM_NineRegion_ScoreRank_Closure_V1_Colab.ipynb',4)
 cells=old.cells[:8]
 cells[0].source='''# 21方向坐标标记＋九区内容：小规模共存验证
选择GPU → 全部运行；挂载原Drive，HF_TOKEN沿用已有Colab Secret。无需上传代码。
**4张新图、64次联合更新、270个前端物理条件、60个后端密钥条件。**
独立目录：`MyDrive/CEG-WM/angle-sync-21channel-v1/runs/`。旧结果只读。本交付尚无真实模型结果。
'''
 cells[2].source=METHODS
 cells[3].source=cells[3].source.replace('angle_sync_nine_region','angle_sync_21channel').replace('CEG-WM/angle-sync-nine-region-v1','CEG-WM/angle-sync-21channel-v1')
 # Reuse exact frozen worker/dependencies, including last tested cache backend.
 cells[4].source=closure.cells[4].source
 for name in ('run_rerank.py','expected_inputs.json'):
  cells[4].source=cells[4].source.replace('(DRIVER_ROOT/'+repr(name)+')','(FROZEN_DRIVER/'+repr(name)+')')
 for name in ('method21.py','reader21.py','run21.py'):
  cells[4].source+='\n(DRIVER_ROOT/'+repr(name)+').write_text('+repr((HERE/name).read_text(encoding='utf-8-sig'))+",encoding='utf-8')\n"
 cells[7].source=cells[7].source.replace('run_nine.py','run21.py')
 for title,stage in [('检查来源、21坐标布局与预算','inspect'),('四张图写入、固定前端角度与有限完整闭环','run'),('全部分母、逐通道与内容核验汇总','report')]:
  cells.extend([nbf.v4.new_markdown_cell('## '+title),nbf.v4.new_code_cell(f"run_stage('{stage}')")])
 cells.append(nbf.v4.new_code_cell('''from IPython.display import display,Image as DisplayImage
import pandas as pd
RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
print('结果目录：',RUN)
print(json.dumps(json.loads((RUN/'summary.json').read_text()),ensure_ascii=False,indent=2))
display(DisplayImage(filename=str(RUN/'public_layout.png')))
capture=pd.read_csv(RUN/'capture_curves.csv')
display(capture.groupby(['source','arm','key'],dropna=False)[['pose_compatible_top2']].agg(['count','sum']))
closure=pd.read_csv(RUN/'closure_readout.csv');display(closure)
import matplotlib.pyplot as plt
fig,axes=plt.subplots(2,1,figsize=(12,6),sharex=True)
for ax,sid in zip(axes,('test03','test04')):
    for arm,marker in [('nine','o'),('no_content','x')]:
        q=capture[(capture.source==sid)&(capture.arm==arm)&(capture.key=='main')].sort_values('angle')
        values=q.pose_compatible_top2.map({True:1,False:0}).where(q.status=='completed')
        ax.plot(q.angle,values,marker+'-',label=arm)
    ax.set_title(sid+' / original-view compatible top2, sampled angles only');ax.set_yticks([0,1]);ax.legend();ax.grid(alpha=.2)
axes[-1].set_xlabel('Attack degrees');fig.tight_layout();fig.savefig(RUN/'capture_plot.png',dpi=140);display(fig);plt.close(fig)
print('channel_curves.csv保留逐身份/真假峰/全部相位诊断；closure_readout.csv与region_readout.csv保留完整闭环及每份内容。')
print('未进入固定5角的后端不在本轮计划内；不能把它们当作闭环通过。到此停止。')
'''))
 cells.append(nbf.v4.new_markdown_cell('## 全部新图自然度复核\n左原无水印，右新图。检查整体与局部固定纹理、色块、接缝及主体破坏；允许自然细节变化。'))
 cells.append(nbf.v4.new_code_cell('''from PIL import Image
layout=json.loads((RUN/'public_layout.json').read_text())['components']
for sid in ('test03','test04'):
    with Image.open(SOURCE/'ABC_spatial/images'/sid/'unmarked/image.png') as im:clean=im.convert('RGB')
    for arm in ('nine','no_content'):
        path=RUN/'images'/sid/arm/'image.png'
        if not path.exists():print(sid,arm,'missing retained');continue
        with Image.open(path) as im:marked=im.convert('RGB')
        panel=Image.new('RGB',(1024,512));panel.paste(clean,(0,0));panel.paste(marked,(512,0))
        print(sid,arm,'quality review pending');display(panel)
        # One contact sheet contains every marker,reference,and content window.
        tiles=[]
        for spec in layout:
            x,y=spec['point'];half=spec['side']*4;box=(x-half,y-half,x+half,y+half)
            tile=Image.new('RGB',(256,128));tile.paste(clean.crop(box).resize((128,128)),(0,0));tile.paste(marked.crop(box).resize((128,128)),(128,0));tiles.append(tile)
        for start in range(0,len(tiles),8):
            part=tiles[start:start+8];sheet=Image.new('RGB',(1024,128*((len(part)+3)//4)))
            for i,tile in enumerate(part):sheet.paste(tile,((i%4)*256,(i//4)*128))
            print([x['name'] for x in layout[start:start+8]]);display(sheet)
'''))
 nb=nbf.v4.new_notebook(cells=cells,metadata=old.metadata);nb.metadata['colab']['name']=NAME
 for i,cell in enumerate(nb.cells):
  cell.id=f'abc21-{i:02d}'
  if cell.cell_type=='code':cell.outputs=[];cell.execution_count=None;compile(cell.source,f'cell{i}','exec')
 nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME);print(REPO/'notebooks'/NAME)

if __name__=='__main__':build()
