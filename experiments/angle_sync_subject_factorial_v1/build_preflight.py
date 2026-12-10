"""Self-contained Colab geometry gate. Never loads diffusion or executes writes."""
from pathlib import Path
import base64, json, math
import nbformat as nbf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLAN = {
    'stage': 'subject_nearby_carrier_budget_2x2_preflight_v1',
    'sources': ['test03', 'test04'],
    'channels': list(range(-20, 21, 2)),
    'old_denominator_latent_cells': 1600,
    'base_relative_l2': .048,
    'strong_relative_l2': .048 * math.sqrt(2.5),
    'energy_quotas_relative_to_old_total_squared': {
        'A': {'radius': 3.5, 'marker': .5, 'reference': .25, 'content': .25},
        'B': {'radius': 4.5, 'marker': .5, 'reference': .25, 'content': .25},
        'C': {'radius': 3.5, 'marker': 2., 'reference': .25, 'content': .25},
        'D': {'radius': 4.5, 'marker': 2., 'reference': .25, 'content': .25},
        'D_no_content': {'radius': 4.5, 'marker': 2., 'reference': .25, 'content': 0.},
    },
    'planned_images': 10, 'planned_committed_updates': 160,
    'updates_per_image': 16,
    'planned_front_angles': sorted(set([float(x) for x in range(-20,21)] + [-17.5,-3.5,8.5,19.5])),
    'planned_backend_angles': [-20., -9., 0., 9., 20.],
    'discovery': 'original view; 16 phases; winner_score; unchanged NMS; top2',
    'backend': 'unchanged zero-reference refinement and content criteria; no new calibration',
    'input_scope': 'saved unmarked final-RGB masks; not injection-time adaptive placement',
    'runtime_scope': 'geometry only; writer/detector factorial execution not implemented because geometry prerequisite failed',
    'failure_policy': 'no smaller carrier, fewer channels, extra distance or unmatched arms; no model execution',
}

INTRO = '''# CEG-WM 主体附近21标记：四组对照的布局前置核验

**本版是CPU几何核验，不是四组水印运行版。** 本地实算：在固定8px公共坐标网格、主体外扩最多128px、保护零参考与九份内容支持、标记非零支持互不重叠的条件下，半径4.5载波最多容纳 test03 **18** 个、test04 **15** 个；均不足21。因此按约定停止，不生成或优化新图。

直接 **Run all**，无需上传代码、无需GPU。仅连接Drive保存独立核验产物；输入掩模及脚本已嵌入。支持按相同代码/掩模哈希续跑。此Notebook会重新计算容量并输出布局图，不会运行160次写入。原结果不变。

这里的不可行只针对本次固定离散网格和约束，不是任意位置、任意布局的数学不可能性。
'''

METHOD = '''## 固定配置和边界

主体掩模来自已完成的 `angle-sync-subject-preview-v1/runs/c3880fa294a0e45ac791`，保持全部前景组成部分。按0、32、64、96、128px依次扩张；距离按**整个实际支持内所有像素到主体的最大距离**计算。128px是本轮预先选择的实现上限，不是用户钦定或已经验证的最优距离。

大载波：12×12 latent读取窗，渐消外半径4.5、内半径3.5，共60个非零latent格；小载波对应3.5/2.5，共32格。几何门槛使用大载波。保护原零参考和九份内容的实际支持，读取窗可重叠、标记支持不可重叠。半径定义采用网格采样渐消窗；未来写入需在预旋转后重新施加同一支持，不能让插值尾部越出已核验支持。

先求21个互不重叠支持，再在失败时求同一范围的最大容量。记录求解状态、可行排布、上界，不把超时或贪心失败称不可行。容量图中的数字只是容量见证编号，**不是已批准减少通道后的水印布局**。

四组计划保留在 `factorial_plan.json`：小/大载波×原/4倍同步平方幅度预算，参考和内容绝对份额不变。旧1600格分母不扩大；增强总相对L2上限约0.075895。没有实际写入，因此本轮没有扰动预算通过、画质或可读性结论。发现前不加入旋转搜索。
'''

RUN = r'''
import hashlib, json, sys, time, platform
from pathlib import Path
import numpy as np
import scipy
from PIL import Image
sys.path.insert(0, str(WORK))
import solve_layout as packing
import supports

fingerprint = hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
run_id = fingerprint[:20]
out = OUTPUT_BASE / 'runs' / run_id
out.mkdir(parents=True, exist_ok=True)

def save_json(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
    tmp.replace(path)

save_json(out/'factorial_plan.json', PLAN)
save_json(out/'manifest.json', {'sha256':fingerprint,'rule':packing.RULE,
          'python':platform.python_version(),'scipy':scipy.__version__,
          'inputs':'embedded copies of saved masks; source Drive paths untouched'})
results = {}
for sid in PLAN['sources']:
    cache = out / (sid + '_geometry.json')
    if cache.exists():
        item = json.loads(cache.read_text())
        if item['input_fingerprint'] != fingerprint:
            raise RuntimeError('Cached configuration differs; refusing reuse')
        print(sid, 'resume verified geometry record')
    else:
        mask = np.array(Image.open(WORK/'assets'/f'{sid}_subject_mask.png').convert('L')) >= 128
        tick = time.perf_counter()
        item = packing.solve(mask)
        item.update(input_fingerprint=fingerprint, seconds=time.perf_counter()-tick)
        save_json(cache,item)
    results[sid] = item

# Verify stored witnesses independently with 512px support rasters.
protected = supports.pixels(np.logical_or.reduce(list(supports.frozen_supports().values())))
for sid,item in results.items():
    mask = np.array(Image.open(WORK/'assets'/f'{sid}_subject_mask.png').convert('L')) >= 128
    distance = scipy.ndimage.distance_transform_edt(~mask)
    witness = item['positions'] or (item.get('capacity_diagnostic') or {}).get('positions',[])
    occupied = np.zeros((512,512),bool)
    for row in witness:
        raster = supports.pixels(supports.insert(np.zeros((64,64)),
                          (supports.radial(12,4.5,3.5)>0).astype(float),row['point'])>0)
        assert not (raster & protected).any()
        assert not (raster & occupied).any()
        assert distance[raster].max() <= 128
        assert set(np.flatnonzero(raster.reshape(64,8,64,8).any(axis=(1,3)))) == set(row['cells'])
        occupied |= raster
gate = all(x['status']=='feasible' for x in results.values())
summary = dict(stage=PLAN['stage'],status='geometry_pass_writer_not_implemented' if gate else 'stopped_geometry_gate',
    geometry_gate=gate, sources={sid:dict(status=x['status'],
        capacity_lower=(x.get('capacity_diagnostic') or {}).get('verified_lower_bound'),
        capacity_upper=(x.get('capacity_diagnostic') or {}).get('solver_upper_bound'),
        solver_optimal=(x.get('capacity_diagnostic') or {}).get('optimal')) for sid,x in results.items()},
    planned_new_images=10,completed_new_images=0,planned_committed_updates=160,committed_updates=0,
    diffusion_calls=0,vae_calls=0,crop_simulations=0,scientific_status='geometry_only_no_watermark_evidence',
    factorial_runtime_implemented=False,automatic_expansion=False)
save_json(out/'summary.json',summary)
import csv
with (out/'planned_units.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=['source','arm','planned_updates','committed_updates','status'])
    writer.writeheader()
    for sid in PLAN['sources']:
        for arm in ['A','B','C','D','D_no_content']:
            writer.writerow(dict(source=sid,arm=arm,planned_updates=16,committed_updates=0,
                status='not_executed_geometry_gate' if not gate else 'not_executed_writer_not_implemented'))
print(json.dumps(summary,indent=2,ensure_ascii=False))
print('结果目录：',out)
'''

PLOT = r'''
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from IPython.display import display
fig, axes = plt.subplots(1,2,figsize=(13,6),layout='constrained')
for ax,sid in zip(axes,PLAN['sources']):
    mask=np.array(Image.open(WORK/'assets'/f'{sid}_subject_mask.png').convert('L'))>=128
    distance=scipy.ndimage.distance_transform_edt(~mask)
    rgb=np.ones((512,512,3))
    rgb[distance<=128]=[.90,.94,1.]
    rgb[mask]=[.55,.70,.84]
    rgb[protected]=[.80,.65,.65]
    item=results[sid]
    witness=item['positions'] or (item.get('capacity_diagnostic') or {}).get('positions',[])
    for i,row in enumerate(witness,1):
        raster=supports.pixels(supports.insert(np.zeros((64,64)),
                       (supports.radial(12,4.5,3.5)>0).astype(float),row['point'])>0)
        rgb[raster]=[.35,.70,.48]
        x,y=row['point'];ax.text(x-4,y-4,str(i),ha='center',va='center',fontsize=8)
    ax.imshow(rgb,extent=(0,512,512,0)); ax.set_title(f'{sid}: {len(witness)} / 21 supports fit')
    ax.set_xlabel('Original x (pixels)');ax.set_ylabel('Original y (pixels)')
fig.legend(handles=[Patch(color=c,label=l) for c,l in [([.55,.70,.84],'Subject'),
    ([.90,.94,1.],'Within 128px'),([.80,.65,.65],'Frozen reference/content'),
    ([.35,.70,.48],'Capacity witness; not a 21-channel layout')]],loc='outside lower center',ncol=2)
fig.savefig(out/'capacity_witness.png',dpi=140,bbox_inches='tight')
display(fig);plt.close(fig)
'''

def main():
    payload={name:(HERE/name).read_text(encoding='utf-8') for name in ['supports.py','solve_layout.py']}
    masks={sid:base64.b64encode((HERE/'assets'/f'{sid}_subject_mask.png').read_bytes()).decode() for sid in PLAN['sources']}
    payload.update({f'assets/{sid}_subject_mask.png':value for sid,value in masks.items()})
    cells=[nbf.v4.new_markdown_cell(INTRO),nbf.v4.new_markdown_cell(METHOD),
        nbf.v4.new_code_cell('''import sys, subprocess
if 'google.colab' in sys.modules:
    subprocess.check_call([sys.executable,'-m','pip','-q','install','scipy==1.15.3','pillow','matplotlib'])
from pathlib import Path
if 'google.colab' in sys.modules:
    from google.colab import drive
    drive.mount('/content/drive')
    OUTPUT_BASE=Path('/content/drive/MyDrive/CEG-WM/angle-sync-subject-factorial-preflight-v1')
else:
    OUTPUT_BASE=Path.cwd()/'preflight_local_outputs'
WORK=OUTPUT_BASE/'embedded_runtime'
WORK.mkdir(parents=True,exist_ok=True)
'''),nbf.v4.new_code_cell('import json, base64\nPLAN=json.loads('+repr(json.dumps(PLAN))+')\npayload=json.loads('+repr(json.dumps(payload))+')\n'+'''
for name,value in payload.items():
    target=WORK/name; target.parent.mkdir(parents=True,exist_ok=True)
    data=base64.b64decode(value) if name.endswith('.png') else value.encode('utf-8')
    if target.exists() and target.read_bytes()!=data:
        raise RuntimeError('Embedded runtime identity mismatch: '+name)
    target.write_bytes(data)
'''),nbf.v4.new_markdown_cell('## 求解与逐来源续跑\n重新计算全部距离级别；同一配置完成记录可续用。独立像素栅格检查支持范围与重叠。'),
        nbf.v4.new_code_cell(RUN),nbf.v4.new_markdown_cell('## 容量见证图\n绿色为在固定约束下的最大可行支持排布，红色为保留的参考/内容支持。没有实际写入水印。'),
        nbf.v4.new_code_cell(PLOT),nbf.v4.new_markdown_cell('''## 停止点

当前几何门槛失败，四组写入没有实施或执行，10张计划图和160次更新均显式保留为未执行。增大同步强度不能解决支持空间不足。

下一项需要变更的结构应另行决定：例如调整参考/内容公开布局，或重新定义允许的主体邻近范围。不能用当前失败自动授权扩大到全图、减少通道或容许重叠。已有21通道与主体预览结果保持不变。本Notebook不自动进入后续阶段。
''')]
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},'colab':{'name':'CEG_WM_Subject21_Factorial_Geometry_Preflight_V1_Colab.ipynb'}})
    nbf.validate(nb)
    path=ROOT/'notebooks'/'CEG_WM_Subject21_Factorial_Geometry_Preflight_V1_Colab.ipynb'
    nbf.write(nb,path)
    (HERE/'factorial_plan.json').write_text(json.dumps(PLAN,indent=2),encoding='utf-8')
    print(path)

if __name__=='__main__':main()
