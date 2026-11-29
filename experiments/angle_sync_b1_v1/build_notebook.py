"""Self-contained B1: VAE readback and CPU diagnostics only."""
import ast
import base64
import hashlib
import json
from pathlib import Path
import textwrap
import zlib
import nbformat as nbf

HERE=Path(__file__).resolve().parent; REPO=HERE.parents[1]
NAME="CEG_WM_AngleSync_B1_ReadersOnly_Colab.ipynb"
def md(s): return nbf.v4.new_markdown_cell(textwrap.dedent(s).strip())
def code(s): return nbf.v4.new_code_cell(textwrap.dedent(s).strip()+"\n")


def build():
    source_a=(HERE.parent/"angle_sync_stage_a_v1/stage_a.py").read_text(encoding="utf-8")
    tree=ast.parse(source_a)
    modules=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="MODULES" for t in n.targets))
    files={name:(HERE/name).read_text(encoding="utf-8") for name in ("b1.py","readers.py","config.json")}
    files["stage_a.py"]=source_a
    files["stage_b.py"]=(HERE.parent/"angle_sync_stage_b_v1/stage_b.py").read_text(encoding="utf-8")
    files.update({"cegwm/"+name:(REPO/"src/cegwm"/name).read_text(encoding="utf-8") for name in modules})
    raw=json.dumps(files,ensure_ascii=False).encode(); checksum=hashlib.sha256(raw).hexdigest()
    payload=base64.b64encode(zlib.compress(raw,9)).decode()
    old=nbf.read(REPO/"notebooks/CEG_WM_AngleSync_StageB_SeparateAngles_Colab.ipynb",as_version=4)
    setup=old.cells[2].source.replace("/content/angle_sync_stage_b_v1","/content/angle_sync_b1_v1").replace(
        "CEG-WM/angle-sync-stage-b-v1/runs","CEG-WM/angle-sync-b1-v1/runs")
    setup+='\nSOURCE = Path("/content/drive/MyDrive/CEG-WM/angle-sync-stage-b-v1/runs/bbc0aff48318fe805c79")\n'
    environment=old.cells[6].source.replace("from diffusers import StableDiffusion3Pipeline,AutoencoderKL; from transformers import T5EncoderModel,CLIPTextModelWithProjection;", "from diffusers import AutoencoderKL;")
    cells=[md('''
    # B1：复用阶段 B 图像的读取器对照

    **只读取已有图像，不重新生成、不重新攻击、不训练、不修改写入或预算。**
    固定输入为阶段 B 的 `bbc0aff48318fe805c79`：24张已有输出、312个已保存攻击条件。
    缺失/损坏的图像记为缺失，不补生成；阶段 B 与之前 Notebook 均不修改。

    比较三种固定读取规则：原 CEG 相关性、通道×频率环分组归一化、正则化对角白化。
    同一张已保存 RGB 仅重编码一次完整图像，再取原24×24 latent窗口；三种读取器共用该观测。
    分组统计和白化权重只来自当前待检图，所有候选身份共用，观测和模板一致变换。
    不使用对应原图估计专属白化器，不使用真实攻击角选择权重，不加载历史 LF/DCT 白化资产。

    另做**载波旋转往返 CPU 诊断**：原载波→预旋转→重新归一化→反向旋转→匹配。
    该诊断不经过扩散或 VAE，不代表生成图读取效果。

    **运行：** 选择 GPU（仅用于冻结 VAE 的312次读取），为 `HF_TOKEN` 授权，点击 **Run all** 并挂载 Drive。
    仅加载 SD3.5 的 VAE，不加载去噪器、文本编码器，也不执行生成入口。
    账户需已获 [SD3.5 Medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) 访问权限。
    本交付尚未在真实阶段 B 图像上运行这三种读取对照；没有预先指定胜者。
    '''),md('''
    ## 1. 固定输入与独立输出
    输入为阶段 B 指定运行目录，不跟随 latest_run。输出为 `CEG-WM/angle-sync-b1-v1/runs/<身份>/`。
    写入输出路径不允许位于输入目录内。阶段 B 原始PNG、记录和分数均只读。
    '''),code(setup),md('''
    ## 2. 固定算法与代码
    高频范围保持0.58–1.0，分为四环：[0.58,0.685)、[0.685,0.79)、[0.79,0.895)、[0.895,1.0]。
    每个latent通道每个环分别去均值；权重由当前观测的组内方差/局部经验谱功率估计。

    分组归一化：按每组观测方差缩放该组的观测和所有模板，再做整体余弦相关。
    白化：先把组方差按25%收缩到全局方差；对角方差取75%组先验＋25%频谱3×3邻域功率。
    两者都设全局方差5%的下限，权重比限制在[0.25,4]。全部参数提前固定，不做搜索。
    这是单图经验对角白化，不是已拟合真实背景协方差的保证。
    '''),code(f'''
    raw=zlib.decompress(base64.b64decode({payload!r}))
    assert hashlib.sha256(raw).hexdigest()=={checksum!r}
    for name,source in json.loads(raw).items():
        path=ROOT/name
        assert path.resolve().is_relative_to(ROOT.resolve())
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(source,encoding="utf-8")
    print("Verified B1 payload:",{checksum!r})
    print("Read-only source:",SOURCE)
    print("No generation/training; all 3 reader candidates are reported.")
    '''),md('''
    ## 3. 环境和 VAE 权限
    沿用固定依赖版本；继承 Colab PyTorch，不升级宿主 PyTorch。
    使用冻结 float32 VAE posterior mode；特征统计和相关性在CPU计算。
    '''),code(environment),md('''
    ## 4. CPU 载波旋转往返
    检查真实构造的16通道、24×24载波，保留阶段 B 的bicubic/零填充/固定窗口规则。
    报告归一化前范数、往返后的空间余弦及原读取器匹配分数。
    归一化恢复总范数不代表恢复原图案；这些分数也不等于真实图像中的水印能量保留率。
    '''),code('''
    def run_stage(stage):
        global STAGES_OK
        if not READY or not STAGES_OK:
            print("SKIPPED:",stage,"— resolve the earlier error, then Run all.")
            return
        env=os.environ.copy()
        env.update({"PYTHONUNBUFFERED":"1","CUBLAS_WORKSPACE_CONFIG":":4096:8",
                    "HF_HUB_DISABLE_TELEMETRY":"1","TOKENIZERS_PARALLELISM":"false"})
        command=[PYTHON,ROOT/"b1.py",stage,"--source",SOURCE,"--base",BASE]
        if VALIDATION_ONLY: command.append("--synthetic-fixture")
        try: run_command(command,BASE/(stage+".log"),env)
        except BaseException:
            STAGES_OK=False
            raise
    run_stage("roundtrip")
    '''),md('''
    ## 5. 检查已保存输入并比较读取器
    按阶段 B 原清单校验PNG和读取记录哈希，逐条件比较三个读取器。
    不会重建缺失攻击图或重新生成源图。输出缓存只写B1目录，Run all可恢复已完成读取。

    原读取器分数与阶段 B 保存分数逐项比较，最大允许绝对差1e-5。
    若 baseline_replay_pass=false，先查缺失、输入或数值环境差异，不能把漂移当成读取改进。
    '''),code('''
    run_stage("compare")
    '''),md('''
    ## 6. 结果与解释
    `reader_comparison.csv`：每种读取器的目标角峰、身份排名、联合满足数、零度/正向对照及未写入排名。
    `curves.json`、`readout.csv`、`paired_controls.csv`：全部来源和条件，不选择最佳来源或最佳角度。
    `conditions/.../scores.json` 保存三种读取器各35个分数及权重范围；`observed_patch.pt`是从RGB重新编码的观测，非写入latent。

    各读取器分数尺度不同，主要比较固定条件下的峰位置、身份排名及对照变化，不比较分数绝对值大小。
    没有接受阈值；未写入身份排名计数不是FPR。三种方法全量报告，不自动选赢家或继续调参。
    当前四图仍是开发来源，任何改进都需要后续新来源验证。
    '''),code('''
    from IPython.display import display, Image as DisplayImage
    if READY and (BASE/"latest_run.json").exists():
        RUN=Path(json.loads((BASE/"latest_run.json").read_text())["root"])
        print("B1结果目录：",RUN)
        for name in ("carrier_roundtrip.json","summary.json"):
            if (RUN/name).exists(): print(name,(RUN/name).read_text())
        figures=[RUN/"carrier_roundtrip.png",RUN/"reader_comparison.png"]+sorted(RUN.glob("source*_reader_curves.png"))
        for file in figures:
            if file.exists(): display(DisplayImage(filename=str(file)))
        print("B1到此结束。阶段B输入只读；没有生成图像、改变写入或运行后续阶段。")
    ''')]
    nb=nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
        "language_info":{"name":"python","version":"3.12"},"accelerator":"GPU","colab":{"name":NAME},"payload_sha256":checksum})
    for i,cell in enumerate(nb.cells):
        cell.id=f"b1-{i:02d}"
        if cell.cell_type=="code": compile(cell.source,f"cell_{i}","exec")
    nbf.validate(nb); nbf.write(nb,REPO/"notebooks"/NAME); print(REPO/"notebooks"/NAME)


if __name__=="__main__": build()
