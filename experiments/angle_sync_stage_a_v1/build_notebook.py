"""Build a standalone notebook with exact, hashed CEG primitive sources."""
import base64
import hashlib
import json
from pathlib import Path
import textwrap
import zlib
import nbformat as nbf

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
NAME="CEG_WM_AngleSync_StageA_CEGSampling_Colab.ipynb"


def md(s): return nbf.v4.new_markdown_cell(textwrap.dedent(s).strip())
def code(s): return nbf.v4.new_code_cell(textwrap.dedent(s).strip()+"\n")


def build():
    # Read file inventory without importing torch in the notebook builder.
    import ast
    tree=ast.parse((HERE/"stage_a.py").read_text(encoding="utf-8"))
    modules=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
                 and any(isinstance(t,ast.Name) and t.id=="MODULES" for t in n.targets))
    files={"stage_a.py":(HERE/"stage_a.py").read_text(encoding="utf-8"),
           "config.json":(HERE/"config.json").read_text(encoding="utf-8")}
    files.update({"cegwm/"+name:(REPO/"src/cegwm"/name).read_text(encoding="utf-8") for name in modules})
    payload=json.dumps(files,ensure_ascii=False).encode(); checksum=hashlib.sha256(payload).hexdigest()
    encoded=base64.b64encode(zlib.compress(payload,9)).decode()
    old=nbf.read(REPO/"notebooks/CEG_WM_AngleSync_V1_SingleSite_Colab.ipynb",as_version=4)
    setup=old.cells[2].source.replace('/content/angle_sync_v1','/content/angle_sync_stage_a_v1').replace(
        'CEG-WM/angle-sync-feasibility-v1/runs','CEG-WM/angle-sync-stage-a-v1/runs')
    stages=old.cells[8].source.replace('ROOT/"runner.py"','ROOT/"stage_a.py"')
    cells=[md('''
    # 阶段 A：CEG 采样写入与局部零角度读取

    **独立的新试验。不会覆盖逐图优化版或共享网络版，也不读取它们的缓存。**

    4 个固定开发来源，每来源 3 个同种子独立生成臂：**未写入 / 全图写入 / 中心局部写入**。
    20 步采样，在从零计数第 18 步回调注入，继续第 19 步后由 pipeline 输出最终 RGB。
    没有逐图优化、共享网络训练或最终 latent 二次写入。只验证阶段 A，不运行旋转、九区、B/C/D 或留出试验。

    复用 CEG 原 HF 单载波构造与注入函数；关闭 LF/HF 双链分配、DINO 路由和 SyncSeal。
    局部臂在中心 24×24 latent 窗口写入，对应 512 图像的 192×192 区域。
    全图预算为全图 latent L2 的 0.012；局部预算为该窗口 latent L2 的 0.012。
    两者不是总能量匹配试验；局部化伴随总能量和读取维度减少。

    读取器只接收最终 RGB、密钥与固定资产，先对**完整 RGB 做 VAE 重编码**，再读取全图或中心窗口。
    一个正确密钥加 32 个固定错误密钥。密钥公开，仅用于诊断，不声称安全性或低误报率。
    使用未写入图的成对分数差只作离线诊断，不输入检测器。

    **运行：** Colab 选择 GPU（建议高 RAM）；向 Secrets 添加 `HF_TOKEN` 并授权，
    账户需已获 [SD3.5 Medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) 访问权限。
    点击 **Run all**，按提示挂载 Drive。共 12 次生成；完成的臂按哈希校验后跳过。
    本交付只做过 CPU 工程验证，真实 SD3.5/GPU 结果尚待运行。
    '''),md('''
    ## 1. 独立目录与运行工具
    结果目录：`MyDrive/CEG-WM/angle-sync-stage-a-v1/runs/<身份>/`。
    中断后同环境 Run all；当前未完成的生成臂从头运行，不影响已完成臂。
    不要让两个 runtime 同时写这一目录。
    '''),code(setup),md('''
    ## 2. 解包固定代码
    内置 CEG 原始载波、注入回调和重编码代码，无需 Git 克隆。
    `stage_a.py` 只增加局部窗口与独立试验入口。原模块保持内容一致，并记录哈希。
    '''),code(f'''
    raw=zlib.decompress(base64.b64decode({encoded!r}))
    assert hashlib.sha256(raw).hexdigest()=={checksum!r}
    sources=json.loads(raw)
    for name,source in sources.items():
        path=ROOT/name
        assert path.resolve().is_relative_to(ROOT.resolve())
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(source,encoding="utf-8")
    print("Verified embedded payload:",{checksum!r})
    print("4 sources × 3 arms; 20 sampling steps; callback index 18; zero training/optimization.")
    '''),md('''
    ## 3. 环境与授权
    隔离环境继承 Colab CUDA PyTorch，保留全部三个文本编码器并启用 CPU offload。
    生成和读取分别启动子进程，避免同时保留去噪器和读取用 float32 VAE。
    '''),code(old.cells[6].source),md('''
    ## 4. 生成三个对照臂
    每个臂重新设置同一个种子并完整采样。全图臂直接调用 CEG 的 HFInjectionCallback；
    局部臂在相同回调位置将原 inject_hf_carrier 应用于中心窗口。
    保存完整 RGB、扰动预算和回调步序列；不向读取器提供生成 latent。
    '''),code(stages),md('''
    ## 5. 从保存的 RGB 盲读取
    冻结 float32 VAE，使用 posterior mode，保持 CEG scaling/shift 定义。
    对三个生成臂都运行全图和局部读取器，保存全部 33 个密钥分数。
    全图/局部读取分数的尺度不同，不直接比较分数高低。
    '''),code('''
    if not VALIDATION_ONLY:
        run_stage("evaluate")
    '''),md('''
    ## 6. 报告与判断
    `readout.csv`：各来源/生成臂/读取窗口的分数、错误密钥最大值、正确密钥排名。
    `source_metrics.csv`：匹配写入臂的全图/局部 PSNR、像素变化、成对分数增益。
    每个臂的 `readback.json` 保存全部密钥分数；`embedding.json` 保存步序列和实际扰动预算。

    `diagnostic_separation` 仅表示正确密钥超过 32 个错误密钥，且高于同来源未写入分数；
    后一个条件使用配对原图，只作离线诊断，不能当成部署检测规则。
    没有接受阈值，不把排名第一称为校准检测成功，也不估计自然图总体 FPR。
    PSNR≥38 dB 且中心 PSNR≥32 dB 只是预设质量筛查；仍需人工检查完整图与局部图。

    全图可读而局部不可读：定位到局部化/能量/维度问题；两者均不可读：先检查当前复现；
    两者可读：才支持继续讨论方向验证。本 Notebook 不自动继续任何后续阶段。
    '''),code('''
    from IPython.display import display, Image as DisplayImage
    # Even if generation was interrupted, report the fixed denominator and missing arms.
    if READY and not VALIDATION_ONLY:
        env=os.environ.copy()
        env.update({"PYTHONUNBUFFERED":"1","CUBLAS_WORKSPACE_CONFIG":":4096:8"})
        run_command([PYTHON,ROOT/"stage_a.py","report","--base",BASE],BASE/"report.log",env)
    if READY and (BASE/"latest_run.json").exists():
        RUN=Path(json.loads((BASE/"latest_run.json").read_text())["root"])
        print("阶段 A 结果目录：",RUN)
        if (RUN/"summary.json").exists():
            print((RUN/"summary.json").read_text())
        for name in ("scores.png","patches.png"):
            if (RUN/name).exists(): display(DisplayImage(filename=str(RUN/name)))
        print("到此结束。没有执行角度攻击、训练、逐图优化或后续阶段。")
    ''')]
    nb=nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
        "language_info":{"name":"python","version":"3.12"},"accelerator":"GPU","colab":{"name":NAME},"payload_sha256":checksum})
    for i,cell in enumerate(nb.cells):
        cell.id=f"stage-a-{i:02d}"
        if cell.cell_type=="code": compile(cell.source,f"cell_{i}","exec")
    nbf.validate(nb); nbf.write(nb,REPO/"notebooks"/NAME)
    print(REPO/"notebooks"/NAME)


if __name__=="__main__": build()
