"""Package frozen saved-image readers plus a separate direction/tolerance worker."""
import ast
import base64
import hashlib
import json
import textwrap
import zlib
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NAME = 'CEG_WM_AngleSync_Direction_Tolerance_Colab.ipynb'
ROOT = '/content/angle_sync_direction_tolerance_v1'
BASE = '/content/drive/MyDrive/CEG-WM/angle-sync-direction-tolerance-v1'


def md(text):
    return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip())


def code(text):
    return nbf.v4.new_code_cell(textwrap.dedent(text).strip() + '\n')


def build():
    old = nbf.read(REPO / 'notebooks/CEG_WM_AngleSync_048_FineSearch_Confirm12_Colab.ipynb', 4)
    encoded = next(n.value for n in ast.walk(ast.parse(old.cells[4].source))
                   if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) > 1000)
    files = json.loads(zlib.decompress(base64.b64decode(encoded)))
    policy = json.loads(files['config.json'])
    policy.update(stage='saved_048_direction_ablation_and_residual_tolerance_v1',
                  coarse_angles=[-10, 0, 10], tolerance_attack_angles=[0, 10],
                  residual_angles=[-3, -2.5, -2, -1.5, -1, -.75, -.5, -.25, 0, .25, .5, .75, 1, 1.5, 2, 2.5, 3],
                  probe_worker_sha=hashlib.sha256((HERE / 'run_probe.py').read_bytes()).hexdigest())
    files['config.json'] = json.dumps(policy, indent=2) + '\n'
    files['run_probe.py'] = (HERE / 'run_probe.py').read_text(encoding='utf-8')
    for name in ('run_fine.py', 'config.json', 'source_method.json', 'frozen_manifest.json'):
        (HERE / name).write_text(files[name], encoding='utf-8')
    raw = json.dumps(files, ensure_ascii=False).encode()
    payload = base64.b64encode(zlib.compress(raw, 9)).decode()
    settings = old.cells[3].source.replace('/content/angle_sync_ref_fine_confirm_v1', ROOT).replace(
        '/content/drive/MyDrive/CEG-WM/angle-sync-ref-fine-confirm-v1', BASE)
    cells = [md('''
        # 方向通道贡献对照与残余角度容忍度
        GPU → Run all。复用12来源0.048保存RGB；不生成、不优化、不改写入/密钥/读取器，不覆盖旧结果。
        使用已保存的 `e83a4c494a1696d0831a`，只加载VAE编码器。全部代码内置，无需上传代码。
        当前已有零参考细搜索：粗角附近±2°，间隔0.5°。本轮区分搜索步长、残差容忍度和写入通道间隔。
        本Notebook不预写实验结论；完成后以真实VAE输出判断。
        '''), old.cells[1], md('''
        ## 固定比较设计
        **480条件**：12来源×5臂×8攻击角（0、10、9、11、8.7、9.3、10.7、11.3°）。
        A：原方向身份提出top2粗角 → 零参考唯一筛选 → 原局部细搜索。
        B：不使用方向身份提候选，零参考直接检查同样的−10/0/+10° → 唯一筛选 → 相同细搜索。
        两路均3次粗几何编码，成功进入细搜索再8次几何编码，最终选角后最多1次内容编码。
        各路独立执行、不共享缓存；报告实际调用数、耗时、身份排名、角误差、拒绝和未写入响应。
        相同11+1调用上限不等于每个条件都消耗相同计算；拒绝后的提前结束另报。
        真值回正只作额外诊断，其成本单列；不参与选角。内容分数也不参与选角。
        **这是读取时使用方向信息的消融，保存图仍带原信号，不能据此宣称可删除方向写入。**

        **2040个容忍度读数**：12来源×5臂×原攻击0/10°×17个残差。
        残差为0、±0.25、±0.5、±0.75、±1、±1.5、±2、±2.5、±3°。
        每次从原受攻击图独立施加 −真实攻击角＋指定残差，不连续旋转累积损伤。
        记录内容排名/分差及零参考响应。正负方向分开，报告从0开始连续通过的采样区间和首次失败点。
        不将离散采样区间当连续保证，不假设曲线单调；扫描端仍通过则标记首次失败未观测。
        此诊断知道真值角，绝不向盲读取流程反馈“最佳角度”或按图选择参数。

        **另有1020个方向捕获读数**：12来源×5臂×17个偏角，直接读取攻击为10°＋偏角的图。
        检查当前+10°方向身份的3候选排名、35密钥排名和top2覆盖，记录其从标签角向两侧的捕获区间。
        这与“回正后内容能否读出”分开；当前图未共同写入−10°通道，不能外推其捕获范围。
        '''), code(settings), code(f'''
        raw=zlib.decompress(base64.b64decode({payload!r}))
        assert hashlib.sha256(raw).hexdigest()=={hashlib.sha256(raw).hexdigest()!r}
        for name,text in json.loads(raw).items():
            path=ROOT/name
            if not path.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Unsafe embedded path')
            path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8')
        print('Read-only saved RGB:',SOURCE)
        print('Independent results:',BASE)
        '''), old.cells[5], old.cells[6], code('''
        STAGE_RESULTS={}
        def run_stage(stage):
            if not READY:STAGE_RESULTS[stage]='environment_unavailable';return
            if stage in ('compare','tolerance') and STAGE_RESULTS.get('inspect')!='completed':
                STAGE_RESULTS[stage]='skipped_after_input_error';return
            env=os.environ.copy();env.update({'PYTHONUNBUFFERED':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','HF_HUB_DISABLE_TELEMETRY':'1'})
            cmd=[PYTHON,ROOT/'run_probe.py',stage,'--base',BASE,'--source',SOURCE]
            if VALIDATION_ONLY:cmd.append('--synthetic')
            try:
                run_command(cmd,BASE/(stage+'.log'),env)
                current=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
                summary=json.loads((current/'summary.json').read_text())
                if stage=='inspect':ok=json.loads((current/'inputs.json').read_text())['ready']==480
                elif stage=='compare':ok=summary['completed_comparison_conditions']==480
                elif stage=='tolerance':ok=summary['completed_tolerance_units']==120
                else:ok=summary['status']=='completed'
                STAGE_RESULTS[stage]='completed' if ok else 'incomplete'
            except Exception as exc:
                STAGE_RESULTS[stage]='failed';print(stage,safe_text(exc))
            print('Stage:',stage,STAGE_RESULTS[stage])
        '''), md('## 1. 保存图与冻结方法检查'), code("run_stage('inspect')"),
        md('## 2. 两路盲读取对照（480条件）'), code("run_stage('compare')"),
        md('## 3. 残余容忍度2040读数＋方向捕获1020读数'), code("run_stage('tolerance')"),
        md('''
        ## 4. 汇总、曲线与决策边界
        两路相同预算下比较组合图成功/失败配对、0/+10°退化、偏角恢复、无内容对照和实际成本。
        参考搜索胜出也不能证明“方向写入无用”，需要后续等总预算的写入消融。
        容忍度用于选择下一次验证的候选间隔，不自动改变通道布局或搜索参数。
        若不做细搜索、仅取最近理想通道，通道间距Δ需满足Δ/2不超过容忍半宽；这只是几何条件。
        有细搜索时还受粗通道捕获范围、拒绝/歧义、参考峰偏差和最终残差影响，不能直接按此定间隔。
        12来源/重复角度不是独立大样本；严格排名不是校准FPR。旧失败和人工画质pending保留。
        '''), code('''
        run_stage('report')
        print('Stage execution:',STAGE_RESULTS)
        from IPython.display import display,Markdown,Image as DisplayImage
        if (BASE/'latest_run.json').exists():
            RUN=Path(json.loads((BASE/'latest_run.json').read_text())['root'])
            summary=json.loads((RUN/'summary.json').read_text())
            print('结果目录：',RUN)
            print(json.dumps({k:v for k,v in summary.items() if k not in ('comparison','missing_or_failed')},ensure_ascii=False,indent=2))
            table=['|臂|攻击角|完成/计划|方向→参考|仅参考搜索|新增成功/损失|', '|---|---:|---:|---:|---:|---:|']
            for r in summary['comparison']:
                table.append('|'+ '|'.join(str(x) for x in [r['arm'],r['attack_angle'],str(r['completed'])+'/12',
                    r['direction_then_reference_pass'],r['reference_only_search_pass'],
                    str(r['reference_search_gains'])+'/'+str(r['reference_search_losses'])])+'|')
            display(Markdown('\\n'.join(table)))
            print('逐条件：paired_routes.csv；容忍曲线：tolerance_readout.csv；每图连续采样区间：tolerance_intervals.csv。')
            print('方向捕获：direction_capture.csv、direction_capture_intervals.csv。内容残差容忍度与方向捕获宽度分别解释。')
        '''), code('''
        # Render from saved CSV only; missing outcomes stay missing, never replaced with successful values.
        plot_script = ROOT/'plot_results.py'
        plot_script.write_text("""
        import csv,sys
        from pathlib import Path
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        root=Path(sys.argv[1])
        with (root/'tolerance_summary.csv').open() as stream: rows=list(csv.DictReader(stream))
        fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
        for theta,style in [(0,'o-'),(10,'s--')]:
            group=[r for r in rows if r['arm']=='combined' and float(r['attack_angle'])==theta]
            group.sort(key=lambda r:float(r['residual']))
            x=[float(r['residual']) for r in group]
            y=[float(r['content_pass'])/12 if int(r['completed'])==12 else float('nan') for r in group]
            margins=[float(r['content_mean_margin']) if r['content_mean_margin'] and int(r['completed'])==12 else float('nan') for r in group]
            axes[0].plot(x,y,style,label=f'Attack {theta} deg')
            axes[1].plot(x,margins,style,label=f'Attack {theta} deg')
        axes[0].set(ylabel='Content rank-1 fraction (12 sources)',ylim=(-.05,1.05),title='Sampled residual tolerance: combined')
        axes[1].set(ylabel='Mean target-minus-wrong-key margin',title='Content margin: combined')
        axes[1].axhline(0,color='gray',linewidth=1)
        for ax in axes: ax.set_xlabel('Signed residual angle (degrees)');ax.grid(alpha=.2);ax.legend()
        fig.savefig(root/'tolerance_curves.png',dpi=150)
        plt.close(fig)
        with (root/'direction_capture.csv').open() as stream: direction=list(csv.DictReader(stream))
        fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
        for arm,style in [('combined','o-'),('sync_only','s--'),('unmarked','^:')]:
            x=sorted({float(r['offset_from_label']) for r in direction})
            top2=[];rank35=[]
            for offset in x:
                group=[r for r in direction if r['arm']==arm and float(r['offset_from_label'])==offset and r['status']=='completed']
                top2.append(sum(r['label_in_top2']=='True' for r in group)/12 if len(group)==12 else float('nan'))
                rank35.append(sum(r['identity_rank35']=='1' for r in group)/12 if len(group)==12 else float('nan'))
            axes[0].plot(x,top2,style,label=arm)
            axes[1].plot(x,rank35,style,label=arm)
        axes[0].set(title='+10 identity: top-2 coverage',ylabel='Fraction of 12 sources')
        axes[1].set(title='+10 identity: rank 1 / 35',ylabel='Fraction of 12 sources (not FPR)')
        for ax in axes: ax.set(xlabel='Offset from +10 degree label',ylim=(-.05,1.05));ax.grid(alpha=.2);ax.legend()
        fig.savefig(root/'direction_capture.png',dpi=150)
        plt.close(fig)
        """)
        if 'RUN' in globals():
            run_command([PYTHON,plot_script,RUN],BASE/'plots.log')
            display(DisplayImage(filename=str(RUN/'tolerance_curves.png')))
            display(DisplayImage(filename=str(RUN/'direction_capture.png')))
        print('到此结束；不自动调参、生成新图、优化或扩展九区。')
        '''), old.cells[14], old.cells[15]]
    nb = nbf.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.12'}, 'accelerator': 'GPU',
        'colab': {'name': NAME}, 'payload_sha256': hashlib.sha256(raw).hexdigest()})
    for i, cell in enumerate(nb.cells):
        cell.id = f'direction-tolerance-{i:02d}'
        if cell.cell_type == 'code':
            compile(cell.source, f'cell_{i}', 'exec')
    nbf.validate(nb)
    nbf.write(nb, REPO / 'notebooks' / NAME)
    print(REPO / 'notebooks' / NAME)


if __name__ == '__main__':
    build()
