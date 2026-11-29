"""Build standalone Stage B without modifying Stage A or previous notebooks."""
import ast
import base64
import hashlib
import json
from pathlib import Path
import textwrap
import zlib
import nbformat as nbf

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
OLD=HERE.parent/"angle_sync_stage_a_v1"
NAME="CEG_WM_AngleSync_StageB_SeparateAngles_Colab.ipynb"


def md(value): return nbf.v4.new_markdown_cell(textwrap.dedent(value).strip())
def code(value): return nbf.v4.new_code_cell(textwrap.dedent(value).strip()+"\n")


def build():
    old=nbf.read(REPO/"notebooks/CEG_WM_AngleSync_StageA_CEGSampling_Colab.ipynb",as_version=4)
    source_a=(OLD/"stage_a.py").read_text(encoding="utf-8")
    tree=ast.parse(source_a)
    modules=next(ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign)
        and any(isinstance(target,ast.Name) and target.id=="MODULES" for target in node.targets))
    files={name:(HERE/name).read_text(encoding="utf-8") for name in ("stage_b.py","config.json")}
    files["stage_a.py"]=source_a
    files.update({"cegwm/"+name:(REPO/"src/cegwm"/name).read_text(encoding="utf-8") for name in modules})
    payload=json.dumps(files,ensure_ascii=False).encode(); checksum=hashlib.sha256(payload).hexdigest()
    encoded=base64.b64encode(zlib.compress(payload,9)).decode()
    setup=old.cells[2].source.replace("/content/angle_sync_stage_a_v1","/content/angle_sync_stage_b_v1").replace(
        "CEG-WM/angle-sync-stage-a-v1/runs","CEG-WM/angle-sync-stage-b-v1/runs")
    stages=old.cells[8].source.replace('ROOT/"stage_a.py"','ROOT/"stage_b.py"')
    cells=[md('''
    # 阶段 B：单位置三角度的分别写入与方向响应

    **独立 Notebook 和结果目录。保留阶段 A 及此前两个版本，不修改、不覆盖，也不复用它们的结果缓存。**

    保持阶段 A 的 SD3.5 revision、20 步采样、从零计数第 18 步回调写入、后续第 19 步、
    512×512 图像、中心 24×24 latent（192×192 RGB）窗口、局部相对 L2 上限 0.012。
    继续使用原 HF 单载波构造及预算投影，不启用 LF/HF 双链、DINO 或 SyncSeal。

    三个身份对应 −10°/0°/+10°标签，**每张图只写一个身份**：
    - 预旋转臂：标签 α 的载波旋转 −α，再按原局部预算归一化写入。
    - 同身份对照：相同载波、相同种子、相同预算，但不预旋转。
    - 未写入对照：同种子，无水印。

    0°的预旋转和不预旋转严格相同，合并为一个物理输出；其密钥与阶段 A 相同。
    每来源六个唯一输出，四个开发来源共 **24 次完整生成**（20 张写入、4 张未写入）。
    所有输出测试 13 个攻击角：−15/−12/−10/−7/−5/−2/0/2/5/7/10/12/15°。
    共 **312 个唯一条件 = 260 标记 + 52 未标记**。不把0°重复计数。

    读取器始终使用三个**正向标准码**及32个错误密钥；从最终 RGB 做完整 VAE 重编码后读取中心窗口。
    不主动旋转搜索、不输入真实攻击角、不做逐图优化或训练；不叠加三通道、不回正、不进入 C/D。

    **使用：** Colab 选择 GPU（建议高 RAM），将有模型读取权限的 `HF_TOKEN` 放入 Secrets 并授权，
    然后 **Run all** 并挂载 Drive。账户需已获
    [SD3.5 Medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) 访问权限。
    本文件仅做过 CPU 工程检查，未包含真实阶段 B 结果。
    '''),md('''
    ## 1. 独立目录
    `MyDrive/CEG-WM/angle-sync-stage-b-v1/runs/<身份>/`。
    已完成输出及逐角度读取可按哈希恢复；未完成生成臂从头执行。
    原阶段 A 目录不读写。不要让两个 runtime 同时写同一阶段 B 目录。
    '''),code(setup),md('''
    ## 2. 校验内置源代码
    内置阶段 A 的只读辅助函数、原 CEG 原语和新阶段 B 入口，无需克隆仓库。
    正角定义为视觉逆时针。载波采用 bicubic/零填充旋转，固定窗口内裁切，随后重新归一化。
    这保留预算，但旋转插值会改变纹理；不把插值后的载波当作无损副本。
    '''),code(f'''
    raw=zlib.decompress(base64.b64decode({encoded!r}))
    assert hashlib.sha256(raw).hexdigest()=={checksum!r}
    sources=json.loads(raw)
    for name,source in sources.items():
        path=ROOT/name
        assert path.resolve().is_relative_to(ROOT.resolve())
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(source,encoding="utf-8")
    print("Verified payload:",{checksum!r})
    print("Stage B only: 24 unique images, 312 unique rotation conditions; zero training.")
    '''),md('''
    ## 3. 环境与模型权限
    与阶段 A 相同的依赖版本，隔离环境继承 Colab CUDA PyTorch。
    全部三个文本编码器和 CPU offload；生成与读取分进程释放模型内存。
    '''),code(old.cells[6].source),md('''
    ## 4. 分别生成预旋转与同身份对照
    每个臂重新设置相同来源种子并执行全部20步；仅第18步的载波身份/预旋转改变。
    保存各臂实际预算和旋转后归一化前的载波范数，便于区分插值影响和预算变化。
    '''),code(stages),md('''
    ## 5. 固定角度攻击及盲读取
    保存每个攻击后的 RGB；PIL bicubic 绕图像中心旋转，固定画布、灰色填充，0°直接复制不插值。
    攻击角只供攻击生成和离线统计使用，读取函数不接受角度。
    每条件仅重编码一次完整 RGB，然后比较3个通道身份和32个错误密钥。
    '''),code('''
    if not VALIDATION_ONLY:
        run_stage("evaluate")
    '''),md('''
    ## 6. 读方向响应，不只看“有没有分数”
    - `curves.json`：每个唯一标记臂的响应峰。预旋转±10°臂预期峰在标签附近，对照臂预期在0°附近。
      允许误差±2°；等高峰全部保留，缺条件的曲线不判峰成功。
    - `paired_controls.csv`：同身份预旋转相对不预旋转，在目标角处的分数增益；
      另报两者在0°处差异及差上差，不用“一个身份比另一个强”替代方向效应。
    - `readout.csv`：所有条件、全部三个通道分数、32错误密钥最大值和35身份排名；
      完整35个分数保存在逐条件 `readback.json`。
    - `source_metrics.csv`：各未攻击写入图相对同源未写入图的全图/局部PSNR与最大改动。

    曲线按全部四来源输出，不挑最好图。密钥公开，仅用于机制诊断；没有校准接受阈值。
    “目标角排名第一”“峰靠近标签”“比同身份对照强”分开报告，不合成为正式检测成功率。
    若预旋转和对照均可在任何角度读出，也不能据此推断可靠的角度选择性。
    未写入图的成对差异只作离线分析，不输入盲读取器。
    '''),code('''
    from IPython.display import display, Image as DisplayImage
    if READY and not VALIDATION_ONLY:
        env=os.environ.copy()
        env.update({"PYTHONUNBUFFERED":"1","CUBLAS_WORKSPACE_CONFIG":":4096:8"})
        run_command([PYTHON,ROOT/"stage_b.py","report","--base",BASE],BASE/"report.log",env)
    if READY and (BASE/"latest_run.json").exists():
        RUN=Path(json.loads((BASE/"latest_run.json").read_text())["root"])
        print("阶段 B 结果目录：",RUN)
        if (RUN/"summary.json").exists(): print((RUN/"summary.json").read_text())
        for source in json.loads((ROOT/"config.json").read_text())["sources"]:
            for suffix in ("responses","patches"):
                file=RUN/(source["id"]+"_"+suffix+".png")
                if file.exists(): display(DisplayImage(filename=str(file)))
        print("阶段 B 到此结束；没有叠加三通道、回正或运行后续阶段。")
    ''')]
    nb=nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
        "language_info":{"name":"python","version":"3.12"},"accelerator":"GPU","colab":{"name":NAME},"payload_sha256":checksum})
    for i,cell in enumerate(nb.cells):
        cell.id=f"stage-b-{i:02d}"
        if cell.cell_type=="code": compile(cell.source,f"cell_{i}","exec")
    nbf.validate(nb); nbf.write(nb,REPO/"notebooks"/NAME); print(REPO/"notebooks"/NAME)


if __name__=="__main__": build()
