from pathlib import Path
import nbformat as nbf
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
NAME='CEG_WM_NineRegion_Redundancy_Closure_V1_Colab.ipynb'

METHODS='''## 本轮固定配置
- 复用test03/test04原来源缓存。原CEG的z18采样轨迹写入，再继续采样和VAE解码；冻结生成器/VAE。不是VAE训练，也不是一次前向共享嵌入器。
- 三臂single、nine、no_content，每来源各一张，共6张新图、96次更新。每图固定初始化，总共16步。另复用未写入图。0°、46°、46°偏心裁剪两种，共32物理条件×主/错误密钥×single/nine公开模式=128条件、384条直接/盲/真值路径。
- 两个预旋转坐标标记仍为45°/47°，位置(128,128)/(384,128)；零参考仍在(256,256)，三者保留24×24 latent读取窗。本轮不支持任意角或360°；不补45.5°旧失败。
- 内容读取窗改为**16×16 latent，即128×128像素**。九区编号按3×3行优先。中心依次(64,64)、(256,64)、(448,64)、(64,256)、(320,320)、(448,256)、(64,448)、(256,448)、(448,448)。中区内容向右下偏移，仍在原图中区。single只写公开slot7。
- 内容名义支持是半径6.5 latent的径向窗，内半径4.5；剔除两标记和零参考的非零支持位置。中心区域和上方角区因此有固定缺口。**载波支持互不重叠，读取窗可能重叠**；同一位置所有正确/负模板都用相同公开掩模。模型前保存支持图和裁剪几何，不按图像结果改变布局。
- 绝对扰动上限仍为`0.048 × norm(z18 * 旧三个窗口并集)`，并集1600 latent像素，不因九区扩张分母。平方幅度配额：标记各25%，参考25%，内容总25%；single给slot7，nine九份均分。no_content省去内容份额，不重新分配。存储dtype舍入后的每分量、内容总能量与联合范数全部记录；实际能量不是逐比特相等的保证。
- 每步仍5个编码视图：两个方向中心的空间竞争，及clean/45°/47°往返的参考和内容目标；九份内容loss取平均。每份共享同一编码，不重复九次VAE。46°和裁剪不加入优化。
- 四种攻击先统一灰补边128至768：clean不旋转；46°完整；46°裁剪[0,0,768,568]；46°裁剪[0,0,600,568]。不缩放。几何预检分别保留9/9/6/4个完整读取窗，两标记和参考也保留；裁剪后完整载荷窗余量至少16px，避免0.31px临界设计。单份slot7在两种裁剪下被删除；部分残留窗口另报，不当完整副本。
- 检测仅接收RGB、key和冻结公共资产；原视图16相位、top2不变。不能用实际写入臂/身份/裁剪/保留副本真值选候选。
- 两个不同坐标和方向候选若长度不一致≤32px（原16px定位半径的两端和，仅开发界限）且方向一致，则共同拟合固定尺度几何；否则各自提出候选。**细调不再用4px观测锚点残差硬截断**。原点/标记真值4px及角误差0.5°仍是事后严格几何评价。
- 零参考搜索固定：粗角±2°步长0.5°、9个平移；围绕粗参考最大值追加±0.75°步长0.25°、各轴±1px步长0.5px，共至多81+175姿态/候选。方向身份范围仍约束搜索。只用零参考选姿态、固定顺序处理并列；不以内容选角、不加候选直到过检。每次从原始接收RGB独立重采样。参考分数不构成水印正证据。
- 可见区域在读取内容前确定：128px窗边界余量≥8px为内部；[-8,8)为边界不确定，仍按同一姿态读一次，越界采用固定灰填充；<-8排除。不会根据哪份读成功改窗口/可见集合。分别保存严格完整可见与允许读取集合，不把边界不确定称为完整保留。
- 同一预定内容身份按位置派生模板，不是任意消息比特解码/ECC。每个位置使用同一公共身份标签集，TRAIN8与EVAL32严格分离。支持=预定身份rank1且margin>0.027525536715984344；可信冲突=某个替代身份胜出且其对第二名margin超过同一阈值。
- **旧阈值在16×16新特征和九区聚合下未校准**，仅预声明开发标量，不继承任何FPR保证，也不按本轮结果调整。
- nine模式检查所有预测允许读取区域，至少两份支持预定身份且任何已读区域均无可信冲突，才记multi_copy接受；只有一个可读区且通过时记single_copy，不能算多副本一致性成功。多个可读区只有一份支持则拒绝。single模式只核验slot7，单独报告；两模式不择优合并。
- 同一候选的所有区域都保存分数/支持/冲突；多个不一致姿态类通过则歧义。几何代表在内容评分前冻结。主比较single/single、nine/nine；交叉模式和96个负例条件完整保留。零参考与无内容图不能单独提供正证据。
- 三条路径保持同一模板、密钥、预处理和开发阈值。direct盲找零参考后仅平移，不假设接收图中心为原点；blind用坐标标记回正；oracle只在盲决定冻结后用真值作诊断。0°主要检查direct/oracle共存可读性，不暗称45/47通道覆盖0°。
- 检查全部6张图自然度与可见伪影，特别是test04天空；允许合理细节变化，没有PSNR硬门槛。本轮不自动扩展角度、来源、优化步数或校准。
'''


def build():
    old=nbf.read(REPO/'notebooks/CEG_WM_TwoCopy_Content_Crop_Closure_V1_Colab.ipynb',4)
    cells=old.cells[:8]
    cells[0].source='''# 九区冗余＋坐标同步＋零参考：小规模完整结构验证
选择GPU → 全部运行，挂载原Drive并提供HF_TOKEN；无需上传代码文件。
复用test03/test04；**6张新图、96次联合更新、32个物理条件、128个密钥模式条件**。
输出独立目录：`MyDrive/CEG-WM/angle-sync-nine-region-v1/runs/`。旧图与结果只读。
本轮是有限46°附近的结构验证，尚无真实运行结果或FPR保证。
'''
    cells[2].source=METHODS
    cells[3].source=cells[3].source.replace('/content/angle_sync_two_copy_frozen_worker','/content/angle_sync_nine_region_worker').replace('/content/angle_sync_two_copy_frozen','/content/angle_sync_nine_region_frozen').replace('/content/angle_sync_two_copy_v1','/content/angle_sync_nine_region_v1').replace('/content/drive/MyDrive/CEG-WM/angle-sync-two-copy-crop-v1','/content/drive/MyDrive/CEG-WM/angle-sync-nine-region-v1')
    cells[3].source='\n'.join(line for line in cells[3].source.splitlines() if not line.startswith('CALIBRATION='))+'\n'
    # Prior reader/writer are frozen dependencies, not mutable experiment outputs.
    cells[4].source=cells[4].source.replace("(DRIVER_ROOT/'copy_method.py')","(FROZEN_DRIVER/'copy_method.py')").replace("(DRIVER_ROOT/'copy_reader.py')","(FROZEN_DRIVER/'copy_reader.py')").replace("(DRIVER_ROOT/'run_copies.py')","(FROZEN_DRIVER/'run_copies.py')")
    for name in ('nine_method.py','nine_reader.py','run_nine.py'):
        cells[4].source+='\n(DRIVER_ROOT/'+repr(name)+').write_text('+repr((HERE/name).read_text(encoding='utf-8-sig'))+",encoding='utf-8')\n"
    cells[7].source=cells[7].source.replace('run_copies.py','run_nine.py')
    for title,stage in [('先检查九区支持、裁剪余量与原来源缓存','inspect'),('六张新图联合写入与三路径读取','run'),('固定分母、逐区结果与成本汇总','report')]:
        cells.extend([nbf.v4.new_markdown_cell('## '+title),nbf.v4.new_code_cell(f"run_stage('{stage}')")])
    cells.append(nbf.v4.new_code_cell('''from IPython.display import display,Image as DisplayImage
import pandas as pd
RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
print('结果目录：',RUN)
print(json.dumps(json.loads((RUN/'summary.json').read_text()),ensure_ascii=False,indent=2))
display(pd.read_csv(RUN/'comparison.csv'))
display(DisplayImage(filename=str(RUN/'comparison.png')))
print('region_support.png/support_geometry.json：实际载波支持与模型前几何检查。')
print('paired_readout.csv、content_paths.csv、copy_readout.csv：三路径及每个区域的真实/预测保留、实际读取、排名、支持、冲突。')
print('readout/保留扫描、全部候选与零参考曲线；writer_cost.json保留预算、96次更新与成本。')
print('到此停止，不追加步数或按结果调阈值；真实画质需检查以下全部图像。')
'''))
    cells.append(nbf.v4.new_markdown_cell('## 原图与全部新图：整体、同步与九区局部\n新图自然度尚待复核。检查天空固定纹理、接缝、色块和主体破坏；允许细节变化。断线后Run all复用完成图/读出并从已提交checkpoint续跑。预留未提交更新明确保留为失败，不隐式追加。'))
    cells.append(nbf.v4.new_code_cell('''from PIL import Image
layout=json.loads((RUN/'run.json').read_text())['config']
display(DisplayImage(filename=str(RUN/'region_support.png')))
for sid in ('test03','test04'):
    with Image.open(SOURCE/'ABC_spatial/images'/sid/'unmarked/image.png') as im:clean=im.convert('RGB')
    for arm in ('single','nine','no_content'):
        p=RUN/'images'/sid/arm/'image.png'
        if not p.exists():print(sid,arm,'missing retained');continue
        with Image.open(p) as im:marked=im.convert('RGB')
        panel=Image.new('RGB',(1024,512));panel.paste(clean,(0,0));panel.paste(marked,(512,0))
        print(sid,arm,'quality review pending');display(panel)
        windows=[('marker0',(128,128),96),('marker1',(384,128),96),('reference',(256,256),96)]
        windows += [('content'+str(i+1),pt,64) for i,pt in enumerate(layout['copy_points'])]
        for name,(x,y),half in windows:
            box=(int(x-half),int(y-half),int(x+half),int(y+half));side=half*4
            panel=Image.new('RGB',(side*2,side));panel.paste(clean.crop(box).resize((side,side),Image.Resampling.NEAREST),(0,0));panel.paste(marked.crop(box).resize((side,side),Image.Resampling.NEAREST),(side,0))
            print(name,'original / marked, 2x, no contrast enhancement');display(panel)
'''))
    nb=nbf.v4.new_notebook(cells=cells,metadata=old.metadata);nb.metadata['colab']['name']=NAME
    for i,cell in enumerate(nb.cells):
        cell.id=f'nine-region-{i:02d}'
        if cell.cell_type=='code':cell.outputs=[];cell.execution_count=None;compile(cell.source,f'cell{i}','exec')
    nbf.validate(nb);nbf.write(nb,REPO/'notebooks'/NAME)
    print(REPO/'notebooks'/NAME)

if __name__=='__main__':build()
