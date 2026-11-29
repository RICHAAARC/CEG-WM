# 单位置、三角度：有限范围可行性验证

本轮由用户明确授权关闭 LF/HF 与 SyncSeal，独立验证同步参考。旧内容链代码保持原样，
新入口完全不导入 `cegwm`、自参照网络或 `governance`。同步响应不作为内容归属证据。

## 一次 Run all 做什么

1. SD3.5 Medium 原始管线生成 4 个 512×512 来源，保存最终 scaled latent。
2. 生成进程退出后，单独加载冻结 float32 VAE。
3. 在最终潜变量上优化加性扰动，各图固定 200 步 Adam，lr=0.01，逐元素限制 ±0.15。
4. 目标是在中心 96×96 区域叠加三路不同公共模板；标签 −10/0/+10° 对应物理预旋转 +10/0/−10°。
   三路合成后总局部 RMS 固定为 0.025，三个通道共享总预算。模板来自固定种子的带限随机纹理及 Hann 窗。
5. 保存普通 RGB8 PNG。检测输入只有 RGB 与公共模板配置，去除低频后进行全图有效位置 NCC 匹配。
   同时查询三个错误身份模板。不存在读取端旋转搜索、中心裁剪读取或攻击角输入。
6. 对未写入/已写入图分别测量 13 个固定角度，共 4×2×13=104 个条件槽位。
   曲线中的每个值都是全图最大响应，因此宿主产生的错误峰不会被真实位置筛掉。

没有九区、裁剪、消息、透视或完整几何回正，也不自动启动下一阶段。

## 优化定义

`I=D(z)`，`T=clip(I+reference)`，`I'=RGB8(D(z+delta))`。
最小化 `mean(w*(I'-T)^2) + 0.001*mean(delta^2)`，中心 patch 的 `w=16`，其余 `w=1`。
RGB8 前向真实量化，反向使用 STE。VAE 冻结，但保留输入梯度；不在输出 RGB 上直接添加信号。
只采用最终第 200 步，不按检测结果挑图或挑检查点，不逐图延长预算，不训练通用网络。
干净参考图和输出图均由同一 float32 VAE 路径生成；生成阶段的低精度只作用于最终 latent 的产生。

## 固定范围与判断

- 四张图都是开发来源，没有独立测试集，本轮结果不得解释为泛化率。
- 角度为 −15,−12,−10,−7,−5,−2,0,2,5,7,10,12,15°；正号为 PIL 逆时针；固定画布、双线性、黑填充。
- 评分阈值 0.12、目标身份领先错误身份 0.02，是预设诊断阈值，不是校准阈值。
- 单图工程门槛：全图 PSNR≥38 dB；零角度提议被接受且定位≤3 px、标签正确；
  三通道各自曲线峰偏差≤2°且峰位置误差≤3 px、峰评分≥0.12。
- 非通道角度允许最近通道的并列答案，另报粗角度误差；不把通道标签称为精确角度。
- 汇总保留 4 来源、52 正条件、52 未写入条件的固定计划分母；缺失与失败不删除。
- 画质另报中心 patch PSNR、最大像素改动并展示原图/写入图/放大残差；视觉复核始终标记 pending。
  全局 PSNR 不能掩盖局部可见标记。错误身份对照和四张未写入图不构成自然图总体 FPR。

本轮若失败，不能推断所有同步水印都不可行；若成功，只建立这个载体/模板/优化设置下的初步证据。
这不是算法创新性验证，也不是快速单次前向写入器。

## Colab

Notebook: `notebooks/CEG_WM_AngleSync_V1_SingleSite_Colab.ipynb`。
Notebook 内置三个运行文件与内容哈希，可直接上传 Colab，不依赖 GitHub clone 或本地路径。
先在模型页面接受 SD3.5 Medium 访问条件，给 Colab Secret `HF_TOKEN` 授权，选择 GPU，再 Run all。
建议高 RAM；不会要求特定 GPU 型号或设置显存容量门禁。生成使用全部三个文本编码器和 CPU offload，
优化只保留 VAE；运行实际资源不足会明确失败，不静默换模型、删文本编码器或缩小图像。

运行根目录 `MyDrive/CEG-WM/angle-sync-feasibility-v1/runs/<identity>/`。
identity 包含代码、配置、依赖、模型版本及 GPU 身份；环境变化建立另一目录，不混用。
每图 latent 落盘，优化每 20 步存 Adam 和 delta；同环境 Run all 可续跑。
不要用两个 Colab runtime 同时写同一目录。`running` 文件不能证明远端进程仍在运行。
所有输出仅写该新目录；不覆盖原项目实验。

重点查看 `summary.json`、`readout.csv`、`response_curves.png`、`quality_contact_sheet.png`，
以及每个来源的 clean/marked 原图、`evaluation.json` 和 `optimization.json`。
代码/配置哈希、模型 revision 和运行依赖记录在 `run.json`；token 不进入记录。

## 本地工程验证

```bash
python -m pytest experiments/angle_sync_v1/test_pilot.py -q
python experiments/angle_sync_v1/runner.py synthetic --base /tmp/angle-sync-engineering
```

synthetic 使用显式 toy decoder 和小图，只检查写入、读取、结果及图表链路，不能验证 SD3.5。
实际 Colab 入口默认运行真实模型；不以 synthetic 替代真实实验结果。

接口依据：
- https://huggingface.co/docs/diffusers/v0.35.1/en/api/pipelines/stable_diffusion/stable_diffusion_3
- https://huggingface.co/stabilityai/stable-diffusion-3.5-medium
