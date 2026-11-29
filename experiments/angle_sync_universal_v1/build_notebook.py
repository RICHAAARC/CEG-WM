"""Create a separate one-pass writer Colab; never rebuild the running per-image notebook."""
import base64
import hashlib
import json
from pathlib import Path
import textwrap
import zlib

import nbformat as nbf


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OLD = HERE.parent/"angle_sync_v1"
NAME = "CEG_WM_AngleSync_Universal_V1_Colab.ipynb"


def md(value):
    return nbf.v4.new_markdown_cell(textwrap.dedent(value).strip())


def code(value):
    return nbf.v4.new_code_cell(textwrap.dedent(value).strip()+"\n")


def build():
    old = nbf.read(REPO/"notebooks/CEG_WM_AngleSync_V1_SingleSite_Colab.ipynb", as_version=4)
    files = {name: (HERE/name).read_text(encoding="utf-8") for name in ("universal.py", "learning.py", "roster.py")}
    files.update({name: (OLD/name).read_text(encoding="utf-8") for name in ("core.py", "runner.py")})
    files["universal_config.json"] = (HERE/"config.json").read_text(encoding="utf-8")
    files["per_image_config.json"] = (OLD/"config.json").read_text(encoding="utf-8")
    payload = json.dumps(files, ensure_ascii=False).encode()
    sha = hashlib.sha256(payload).hexdigest()
    encoded = base64.b64encode(zlib.compress(payload, 9)).decode()
    cells = [md('''
    # 单位置三角度：共享嵌入器的未见来源验证

    **这是通用路线的新 Notebook。正在运行的逐图优化版可以继续，不需要中止、更新或重跑。**

    本 Notebook 冻结 SD3.5 与 VAE，只训练一个共享小型 CNN。**32 训练 / 8 开发 / 12 留出来源**，
    固定 800 次更新、有效 batch=2（逐样本累积）。使用最后一次更新，不按开发集或测试集挑检查点。
    开发/留出图上冻结网络、**单次前向**写入，禁止逐图梯度优化或适配。

    同一中心位置，−10°/0°/+10°通道；固定模板读取器、画质指标、13 个旋转条件与逐图版一致。
    LF/HF 和 SyncSeal 均不加载。仍不运行九区、裁剪、完整消息或完整几何回正。

    **使用：** 选择 GPU（建议高 RAM），为 Colab Secret `HF_TOKEN` 授权；账户需已获
    [SD3.5 Medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) 访问权限。
    **Run all** 后按提示挂载 Drive。两个 Notebook 可先后运行，不要求同时使用两个 GPU。

    本文件未包含任何真实模型实验结果。有限留出结果只能支持当前模型、来源与预算下的初步判断。

    **当前证据提醒：** 已完成的四图逐图试验报告工程门槛 0/4、正确提议 0/52。
    这说明相同模板/载体尚未建立可靠读出，不能预设共享网络会解决问题。
    本 Notebook 是独立待验证路线；Run all 会启动上述固定训练预算，不会修复或覆盖旧试验。
    ''')]
    cells.append(md('''
    ## 1. 独立目录

    共享模型结果写入 `CEG-WM/angle-sync-universal-v1/`；来源缓存写入 `CEG-WM/angle-sync-source-cache-v1/`。
    原逐图结果目录只读。原四张图仅列入开发集，不属于训练集或留出集。
    '''))
    setup = old.cells[2].source.replace('/content/angle_sync_v1', '/content/angle_sync_universal_v1')
    setup = setup.replace('CEG-WM/angle-sync-feasibility-v1/runs', 'CEG-WM/angle-sync-universal-v1/runs')
    setup += '\nCACHE = Path("/content/drive/MyDrive/CEG-WM/angle-sync-source-cache-v1")\n'
    cells.append(code(setup))
    cells.append(md('''
    ## 2. 校验内置代码与固定方案

    内置共享嵌入器、训练入口、固定读取器及来源名单，无需克隆仓库。
    解包后可直接检查运行目录中的 `.py` 与配置文件。
    '''))
    cells.append(code(f'''
    PAYLOAD_SHA256 = {sha!r}
    PAYLOAD_B64 = {encoded!r}
    raw = zlib.decompress(base64.b64decode(PAYLOAD_B64))
    assert hashlib.sha256(raw).hexdigest() == PAYLOAD_SHA256
    sources = json.loads(raw)
    assert set(sources) == {set(files)!r}
    for name, source in sources.items():
        (ROOT/name).write_text(source, encoding="utf-8")
    cfg = json.loads(sources["universal_config.json"])
    print("Verified payload:", PAYLOAD_SHA256)
    print("Splits:", cfg["split_counts"], "Training updates:", cfg["training_steps"], "Batch:", cfg["effective_batch"])
    print("Inference: frozen shared writer, exactly one forward, zero adaptation updates.")
    '''))
    cells.append(md('''
    ## 3. 环境和授权

    使用与逐图版相同的依赖版本与模型 revision。隔离环境继承 Colab CUDA PyTorch。
    生成保留三个文本编码器并使用 CPU offload；训练/测试由单独进程只加载 VAE 和小型写入器。
    缓存和检查点经过身份与哈希校验；环境改变会建立新的结果身份，不自动混用。
    '''))
    cells.append(code(old.cells[6].source))
    cells.append(md('''
    ## 4. 生成并缓存 52 个来源

    来源名单在运行前固定，不根据画质或检测结果挑图。完成且身份一致的原四图 latent 可只读复用。
    仅生成/缓存测试图不用于模型训练；训练入口只能读取训练来源。
    '''))
    stage_code = old.cells[8].source
    stage_code = stage_code.replace('ROOT/"runner.py", stage, "--base", BASE',
        'ROOT/"universal.py", stage, "--base", BASE, "--cache", CACHE')
    cells.append(code(stage_code))
    cells.append(md('''
    ## 5. 准备冻结 VAE 的干净图

    保存同一最终 latent 的 float32 VAE 干净解码，供训练目标和独立画质评价使用。
    原图不输入检测器，测试时也不输入共享写入器。检查跨来源重复内容，不删除失败来源。
    '''))
    cells.append(code('''
    if not VALIDATION_ONLY:
        run_stage("prepare")
    '''))
    cells.append(md('''
    ## 6. 训练共享嵌入器

    只更新小型 CNN 参数，冻结 SD3.5/VAE。训练目标与逐图版一致：在固定画质约束下拟合方向参考。
    800 次更新后冻结最终模型；每 50 次更新保存参数与 Adam。中断后同环境 Run all 可续跑。
    不根据开发集或留出集自动延长训练、调整强度、阈值或网络。
    '''))
    cells.append(code('''
    if not VALIDATION_ONLY:
        run_stage("train")
    '''))
    cells.append(md('''
    ## 7. 开发集：单次写入与盲读取

    8 个开发来源，包括原逐图版的四张图。报告单独保存；不会用开发结果选检查点或调整当前试验。
    '''))
    cells.append(code('''
    if not VALIDATION_ONLY:
        run_stage("dev")
    '''))
    cells.append(md('''
    ## 8. 留出集：冻结参数、一次前向

    12 个未进入训练的来源。每张图只调用一次写入网络，再解码与量化。
    参数哈希在整组评价前后必须一致；没有优化器，没有逐图适配。
    使用固定最终检查点，即使开发效果差也如实报告留出结果；本 Notebook 不根据结果继续训练。
    '''))
    cells.append(code('''
    if not VALIDATION_ONLY:
        run_stage("test")
    '''))
    cells.append(md('''
    ## 9. 查看独立结果与成本

    `dev/` 和 `test/` 分开报告；`source_metrics.csv` 包含全图/局部 PSNR、写入时间和显存。
    `training_cost.json` 单独记录共享模型训练成本。写入时间不含扩散生成或模型加载，第一张冷启动不剔除。

    逐图版四张开发图与此处十二张留出图不能直接当作公平成功率对比。
    后续若比较两条路线，需要在同一来源缓存上分别运行；本 Notebook 不自动追加逐图优化。
    '''))
    cells.append(code('''
    from IPython.display import display, Image as DisplayImage
    if READY and (BASE/"latest_run.json").exists():
        RUN = Path(json.loads((BASE/"latest_run.json").read_text())["root"])
        print("共享路线结果目录：", RUN)
        if (RUN/"training_cost.json").exists():
            print("训练成本：", (RUN/"training_cost.json").read_text())
        for split in ["dev", "test"]:
            report = RUN/split/"summary.json"
            if not report.exists():
                print(split, "尚无评价结果。")
                continue
            print(split, json.dumps(json.loads(report.read_text()), ensure_ascii=False, indent=2))
            for page in sorted((RUN/split).glob("page_*")):
                print(split, page.name, "（固定来源顺序，不按效果选图）")
                for name in ["response_curves.png", "quality_patch_sheet.png"]:
                    if (page/name).exists():
                        display(DisplayImage(filename=str(page/name)))
        print("结果只适用于对应路线与来源。阈值未校准，视觉质量待复核；不自动扩展试验。")
    else:
        print("尚未建立运行目录，请查看前面单元的错误。")
    '''))
    notebook = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"}, "accelerator": "GPU",
        "colab": {"name": NAME}, "angle_sync_route": "shared_one_pass", "payload_sha256": sha})
    for i, cell in enumerate(notebook.cells):
        cell["id"] = f"shared-angle-sync-{i:02d}"
        if cell.cell_type == "code":
            compile(cell.source, f"cell_{i}", "exec")
    nbf.validate(notebook)
    nbf.write(notebook, REPO/"notebooks"/NAME)
    print(REPO/"notebooks"/NAME)


if __name__ == "__main__":
    build()
