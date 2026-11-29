# 阶段 A：CEG 采样写入的局部零角度可读性

独立入口：`notebooks/CEG_WM_AngleSync_StageA_CEGSampling_Colab.ipynb`。
只实现用户授权的阶段 A。原逐图版、通用网络版、原 CEG 内容链均未修改。

## 复用和改动

- 原 `HFInjectionCallback`：全图对照直接复用；20 步采样、第 18 步结束时写入，再执行第 19 步。
- 原 `inject_hf_carrier`：局部对照将其用于中心 24×24 潜变量窗口，其余位置不变。
- 原 `reconstruct_hf_carrier`：保留密钥 PRG、0.58–1.0 径向频段、实数 Rademacher 频谱构造。
- 原 `encode_final_rgb_image`：完整 RGB 经冻结 VAE posterior mode 重编码，保持 scaling/shift；再取中心 latent 窗口。
- 读取分数保留原实部 rFFT、频段选择、去均值归一化相关性。全图分数与原 `score_hf_image` 做数值一致性测试。

本轮保留 HF 单载波这一底层技术；没有 LF/HF 双链、内容自适应分配、DINO、SyncSeal、训练或逐图优化。
全图臂是原 HF 单载波锚点对照，不是对完整已完成 CEG 双链结果的复现。
Notebook 打包原模块的必要依赖，其中有 LF 的函数定义，但不实例化或调用 LF 写入。

局部臂是新方法：窗口形状改变了密钥载波的维度及其确定性序列。
矩形边界、不加窗，优先保留原注入和相关性公式；不在本轮同时引入新纹理或频带。
不把全图码直接裁成一块，也不把裁出的 RGB 放大后送入 VAE。

## 固定规模与预算

4 个原开发提示词和种子，各独立生成未写入/全图/局部三臂，共 12 次完整生成。
SD3.5 Medium revision `b940f670f0eda2d07fbb75229e779da1ad11eb80`，512×512，20 步，CFG 4.5，max sequence 256。
三臂每次重新建立同种子 generator，保留全部三个文本编码器并 CPU offload。
生成直接使用 pipeline 的最终 RGB 输出，不优化最终 latent，也不在 RGB 上追加信号。

全图预算是全图 latent L2 的 0.012；局部预算是窗口 latent L2 的 0.012。
沿用原实际 dtype 注入/测量函数，并额外报告局部写入的全图相对扰动。
因此这是局部相对强度约束试验，不是全图/局部等总能量比较。
采样及 VAE 可能使最终 RGB 改动扩散到窗口外；保证只改窗口的是注入时 latent，不是最终 RGB 支持域。

首次仅四张开发图，无角度攻击、定位搜索、坐标解码、任意比特恢复或留出泛化声明。
没有自动强度搜索、参数调优或后续阶段。所有来源按固定顺序输出。

## 结果、诊断边界

`MyDrive/CEG-WM/angle-sync-stage-a-v1/runs/<identity>/`：

- `summary.json`：计划 4 来源/12 来源臂、完成情况、缺失臂及两种写入的诊断分离计数。
- `readout.csv`：每臂都记录全图和局部两个读取器的正确分数、错误最大分数、排名。
- `source_metrics.csv` / `comparisons.json`：匹配读写臂的全图/局部 PSNR、最大像素改动及成对分数增益。
- `source*/{unmarked,global,local}/image.png`：完整输出。
- 同目录 `embedding.json`：全部 20 步回调记录、注入预算、写入后剩余一步、零优化更新。
- 同目录 `readback.json`：正确密钥及 32 个固定错误密钥的完整分数，两种读取窗口分别报告。
- `scores.png` / `patches.png`：所有来源的分数及中心局部图。

密钥公开且固定，仅是研究诊断身份，不宣称密钥保密性。
没有沿用旧 NCC 0.12 或 CEG 原阈值，也没有新设接受阈值。
`diagnostic_separation` = 标记图正确密钥分数高于32个错误密钥，且高于同源未写入图正确密钥分数。
成对增益使用原图，只能做离线分析；盲读取函数本身不接收原图、来源信息、生成臂或 latent。
排名和成对分离不是校准检测成功，不构成自然图总体 FPR。
全图和局部读取维度不同，不能直接比较两种分数的绝对大小。

画质筛查为全图 PSNR≥38 dB 且中心 PSNR≥32 dB；这不是不可感知保证，仍需视觉检查。
PSNR 字段为 null 且 identical_rgb=true 表示两张 RGB 完全相同（PSNR 数学上无穷大），不是缺测。

若全图可读、局部不可读，优先检查局部化导致的能量、维度及宿主干扰；
若全图和局部都不可读，先检查当前环境与锚点复现；若二者可读，才有理由继续方向机制验证。
这些解释不将单次四图结果推广成一般可行/不可行结论。

## 恢复及工程检查

每个完成臂及读取结果保存文件哈希。代码、配置、软件版本、GPU/dtype 纳入运行身份。
Run all 跳过已完成且校验一致的结果；未完成生成臂从头采样，不读取旧两个 Notebook 的缓存。
遇到文件损坏拒绝复用；科学负结果不会自动重算。错误记录保留，汇总报告当前缺失分母。
生成和读取分进程运行；不要同时启动两个写入同目录的 runtime。

```bash
python -m pytest experiments/angle_sync_stage_a_v1/test_stage_a.py -q
python experiments/angle_sync_stage_a_v1/build_notebook.py
python experiments/angle_sync_stage_a_v1/validate_notebook.py --output /path/to/stage-a-engineering
```

交付检查：7 项 CPU 测试通过，覆盖 float32/float16/bfloat16 原注入一致性、局部支持域与预算、
采样步序列、原读取分数一致性、完整 RGB 只重编码一次、缓存保护与缺失分母。
全部 Notebook 代码单元已在实际 Jupyter 内核执行合成流程；输出图已检查。
CPU 合成数据/恒等 VAE 不证明 SD3.5 可读性。本轮未执行真实模型或 GPU 实验；
Colab 的实际内存占用、运行耗时和科学结果仍待用户运行。
