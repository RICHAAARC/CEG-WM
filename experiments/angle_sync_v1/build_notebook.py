"""Build a portable Colab notebook with hash-verified embedded worker sources."""
import base64
import hashlib
import json
from pathlib import Path
import textwrap
import zlib

import nbformat as nbf


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FILES = {name: (HERE/name).read_text(encoding="utf-8") for name in ("config.json", "core.py", "runner.py")}
PAYLOAD = json.dumps(FILES, ensure_ascii=False).encode("utf-8")
SHA = hashlib.sha256(PAYLOAD).hexdigest()
ENCODED = base64.b64encode(zlib.compress(PAYLOAD, 9)).decode("ascii")


def md(text):
    return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip())


def code(text, **metadata):
    return nbf.v4.new_code_cell(textwrap.dedent(text).strip()+"\n", metadata=metadata)


def build():
    cells = [md('''
    # CEG-WM：单位置、三角度最小验证

    **这是待运行的真实 SD3.5 试验，Notebook 内没有预先取得的模型结果。**

    LF/HF 与 SyncSeal 均不加载。4 张固定开发图；中心单位置；−10°/0°/+10°三通道；
    每张图在最终潜变量上优化 200 步；最终 RGB8 上进行盲检测，并测 13 个旋转角。
    不训练模型参数，不运行九区、裁剪、消息或完整几何恢复，不自动扩展实验。

    **使用：** 选择 GPU，建议高 RAM；在
    [SD3.5 Medium 模型页面](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium)
    接受访问条件；将有读取权限的 `HF_TOKEN` 放入 Colab Secrets 并授权本 Notebook；然后 **Run all**。
    挂载 Drive 时按提示授权。未设置 Secret 时会出现隐藏输入框。

    不要求指定 GPU 型号；CPU offload 保留全部三个文本编码器。生成后单独启动 VAE 优化进程。
    中断后同一环境 Run all 可复用缓存并从最近 20 步断点继续；不要开两个 runtime 同时写同一目录。
    ''')]
    cells.append(md('''
    ## 1. 运行目录与状态

    结果只写入新的 `MyDrive/CEG-WM/angle-sync-feasibility-v1/`。
    模型、模板、优化预算和攻击列表已内置固定；此处不提供自动调参。
    代码或环境改变会生成新身份目录，不混用旧结果。
    '''))
    cells.append(code('''
    from pathlib import Path
    import os, sys, json, subprocess, hashlib, base64, zlib, re
    READY = False
    STAGES_OK = False
    VALIDATION_ONLY = False  # 正式 Colab 保持 False；仅供交付前无模型工程执行
    ROOT = Path("/content/angle_sync_v1")
    BASE = Path("/content/drive/MyDrive/CEG-WM/angle-sync-feasibility-v1/runs")
    ROOT.mkdir(parents=True, exist_ok=True)

    def safe_text(value):
        value = str(value)
        token = os.environ.get("HF_TOKEN", "")
        if token:
            value = value.replace(token, "[REDACTED]")
        return re.sub(r"hf_[A-Za-z0-9]+", "[REDACTED]", value)

    def run_command(command, log=None, env=None):
        output = open(log, "a", encoding="utf-8", buffering=1) if log else None
        process = subprocess.Popen([str(x) for x in command], stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1, env=env, start_new_session=True)
        try:
            for line in process.stdout:
                line = safe_text(line)
                print(line, end="", flush=True)
                if output:
                    output.write(line)
            if process.wait():
                raise RuntimeError("Worker failed; inspect the redacted output and saved progress.json.")
        except BaseException:
            if process.poll() is None:
                import signal
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            raise
        finally:
            if output:
                output.close()
    '''))
    cells.append(md('''
    ## 2. 解包内置代码

    Notebook 内置完整运行代码，不需要克隆仓库。解包后校验 SHA-256，
    可以在 Colab 文件栏查看 `core.py`、`runner.py`、`config.json`。
    '''))
    cells.append(code(f'''
    PAYLOAD_SHA256 = {SHA!r}
    PAYLOAD_B64 = {ENCODED!r}
    raw = zlib.decompress(base64.b64decode(PAYLOAD_B64))
    assert hashlib.sha256(raw).hexdigest() == PAYLOAD_SHA256, "Embedded code checksum mismatch"
    sources = json.loads(raw)
    assert set(sources) == {{"config.json", "core.py", "runner.py"}}
    for name, source in sources.items():
        (ROOT/name).write_text(source, encoding="utf-8")
    print("Embedded worker verified:", PAYLOAD_SHA256)
    config = json.loads(sources["config.json"])
    print("Sources:", len(config["sources"]), "Channels:", config["channel_angles"])
    print("Updates per source:", config["optimization_steps"], "Rotation conditions:", len(config["attack_angles"]))
    ''', cellView="form"))
    cells.append(md('''
    ## 3. 准备环境、挂载 Drive 与模型权限

    使用隔离的 Python 环境，继承 Colab 的 CUDA PyTorch，不升级或替换宿主 PyTorch。
    安装与导入检查在子进程完成，无需重启 Notebook。GPU/RAM 只报告，不做容量硬门禁。
    模型访问令牌只传入进程环境，不写入结果、配置或日志。
    '''))
    cells.append(code('''
    if VALIDATION_ONLY:
        PYTHON = Path(sys.executable)
        BASE.mkdir(parents=True, exist_ok=True)
        READY = STAGES_OK = True
        print("Synthetic engineering validation only — no model weights.")
    else:
        from google.colab import drive
        drive.mount("/content/drive")
        BASE.mkdir(parents=True, exist_ok=True)
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("请在 Colab 运行时设置中选择 GPU，再重新运行全部单元。")
        print("GPU:", torch.cuda.get_device_name(0), "VRAM GiB:",
              round(torch.cuda.get_device_properties(0).total_memory/2**30, 1))
        try:
            from google.colab import userdata
            token = userdata.get("HF_TOKEN")
        except Exception:
            from getpass import getpass
            token = getpass("HF_TOKEN（输入隐藏，账户需已获 SD3.5 Medium 访问权限）: ")
        if not token or not token.strip():
            raise RuntimeError("需要 Hugging Face 读取令牌。")
        os.environ["HF_TOKEN"] = token.strip()
        del token
        VENV = ROOT/"venv"
        run_command([sys.executable, "-m", "venv", "--system-site-packages", "--without-pip", VENV])
        PYTHON = VENV/"bin/python"
        import importlib.metadata as metadata
        constraints = ROOT/"torch-constraints.txt"
        constraints.write_text("\\n".join(f"{x}=={metadata.version(x)}" for x in ["torch", "torchvision"]))
        # Every binary numerical dependency is explicit; no resolver upgrade of torch.
        packages = ["diffusers==0.35.1", "transformers==4.56.2", "accelerate==1.10.1",
                    "huggingface-hub==0.34.4", "tokenizers==0.22.0", "safetensors==0.6.2",
                    "sentencepiece==0.2.1", "protobuf==5.29.5", "numpy==2.2.6", "scipy==1.15.3",
                    "pillow==11.3.0", "matplotlib==3.10.6", "tqdm", "packaging", "psutil",
                    "requests", "filelock", "fsspec", "pyyaml", "regex", "importlib-metadata",
                    "typing-extensions", "hf-xet", "zipp", "certifi", "charset-normalizer", "idna",
                    "urllib3", "contourpy", "cycler", "fonttools", "kiwisolver", "pyparsing",
                    "python-dateutil", "six"]
        run_command([sys.executable, "-m", "pip", "--python", PYTHON, "install", "--no-user",
                     "--no-deps", "--only-binary=:all:", "-c", constraints, *packages], BASE/"setup.log")
        probe = "import torch,torchvision,numpy,scipy,matplotlib,sentencepiece; from diffusers import StableDiffusion3Pipeline,AutoencoderKL; from transformers import T5EncoderModel,CLIPTextModelWithProjection; print('Imports OK; CUDA:',torch.cuda.is_available())"
        run_command([PYTHON, "-c", probe], BASE/"setup.log")
        READY = STAGES_OK = True
    '''))
    cells.append(md('''
    ## 4. 生成四个无水印来源

    不调用任何 CEG 写入回调。使用固定模型 revision、提示词和种子，保存最终潜变量。
    生成完成后子进程退出，释放文本编码器与去噪器内存。已完成来源通过哈希检查后跳过。
    '''))
    cells.append(code('''
    def run_stage(stage):
        global STAGES_OK
        if not READY or not STAGES_OK:
            print("SKIPPED:", stage, "— earlier setup/stage failed; resolve it, then Run all.")
            return
        env = os.environ.copy()
        env.update({"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONUNBUFFERED": "1",
                    "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false"})
        try:
            run_command([PYTHON, ROOT/"runner.py", stage, "--base", BASE], BASE/(stage+".log"), env)
        except BaseException:
            STAGES_OK = False
            raise
    if VALIDATION_ONLY:
        run_stage("synthetic")
    else:
        run_stage("generate")
    '''))
    cells.append(md('''
    ## 5. 冻结 VAE，优化单位置三通道参考

    每图固定 200 步，只更新潜变量扰动。每 20 步保存 Adam 与扰动；不按检测结果延长预算或挑选检查点。
    信号经过 VAE 解码后才成为最终图像，没有在输出 RGB 上直接追加模板。
    '''))
    cells.append(code('''
    if not VALIDATION_ONLY:
        run_stage("optimize")
    else:
        print("Synthetic writer was exercised in the previous cell.")
    '''))
    cells.append(md('''
    ## 6. 盲检测与方向响应

    对普通 RGB8 图进行全图模板搜索，检测函数不知道攻击角，也不知道中心位置。
    记录未写入图、错误身份、非通道中心角度和所有失败。阈值是预设诊断值，不是低误报校准结果。
    '''))
    cells.append(code('''
    if not VALIDATION_ONLY:
        run_stage("evaluate")
    else:
        print("Synthetic evaluation and report completed; these are not SD3.5 results.")
    '''))
    cells.append(md('''
    ## 7. 查看结果与视觉检查

    实线是写入图，虚线是同来源未写入图；颜色对应三个角度标签。
    理想情况是每个通道在自己的标签角度附近出现主峰，同时定位正确。
    曲线记录全图最大响应，宿主干扰产生的异地峰不会被删掉。

    **门槛通过仍需查看原图与中心局部：** 全图 PSNR≥38 dB 不能保证局部纹理不可见。
    四张都是开发图，不据此声称泛化、裁剪鲁棒、完整同步或有效消息水印。
    '''))
    cells.append(code('''
    from IPython.display import display, Markdown, Image as DisplayImage
    if READY and (BASE/"latest_run.json").exists():
        RUN = Path(json.loads((BASE/"latest_run.json").read_text())["root"])
        print("结果目录：", RUN)
        if (RUN/"summary.json").exists():
            summary = json.loads((RUN/"summary.json").read_text())
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            for name in ["response_curves.png", "quality_contact_sheet.png", "quality_patch_sheet.png"]:
                if (RUN/name).exists():
                    display(DisplayImage(filename=str(RUN/name)))
            display(Markdown("逐条件分数见 `readout.csv`；每图结果见 `source*/evaluation.json`。本轮到此结束，不自动扩展。"))
        elif (RUN/"progress.json").exists():
            print("尚无完整结果；当前记录：", (RUN/"progress.json").read_text())
    else:
        print("尚未建立运行目录。请先解决前面单元的错误。")
    '''))
    notebook = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
        "accelerator": "GPU", "colab": {"name": "CEG_WM_AngleSync_V1_SingleSite_Colab.ipynb"},
        "angle_sync_payload_sha256": SHA})
    for i, cell in enumerate(notebook.cells):
        cell["id"] = f"angle-sync-{i:02d}"
        if cell.cell_type == "code":
            compile(cell.source, f"cell_{i}", "exec")
    nbf.validate(notebook)
    path = REPO/"notebooks/CEG_WM_AngleSync_V1_SingleSite_Colab.ipynb"
    nbf.write(notebook, path)
    print(path)


if __name__ == "__main__":
    build()
