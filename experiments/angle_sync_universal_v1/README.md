# 共享嵌入器与逐图优化：独立保留的两条路线

用户最新授权同时保留两条路线。本目录只新增共享嵌入器，不修改正在运行/已完成的
`angle_sync_v1`、原 Notebook、旧科学配置或结果身份。主 LF/HF 内容链代码保持原样；
两条候选入口都不加载 LF/HF、SyncSeal 或 self-reference B0/B1/C。

| 路线 | 对新图的写入 | 成功证据范围 |
|---|---|---|
| 原逐图版 | 固定目标与超参数，200 步优化该图的 latent 扰动 | 四张开发图上的逐图可写性 |
| 本共享版 | 冻结共享 CNN，单次前向给出扰动，VAE 解码一次 | 与训练来源分离的有限留出来源上，一次写入可行性 |

逐图成功不能替代共享泛化；共享失败也不自动否定逐图优化。
现有逐图真实试验已报告 0/4 工程门槛、0/52 正确提议，因此共同模板/载体仍未被证实可靠。
本交付不承诺共享训练会解决该瓶颈，也不自动追加逐图训练或 GPU 诊断。

## 固定方案

- SD3.5 Medium revision、512 RGB、96×96 中心 patch、三方向模板、−10/0/+10°标签、
  13 个旋转条件、NCC 读取器和诊断阈值均与逐图版一致。
- `roster.py` 明示 32 train / 8 dev / 12 test，提示词、种子与来源身份不交叉。
  每个场景是一个声明的 source group；另查生成 latent/干净 RGB 的精确重复。
  这些检查不保证不存在语义相似场景，也不把 12 张图推广成自然图总体结论。
- 原四张图只在 dev。其余 train/test 未使用原四图，不把旧失败样本移入训练。
- 写入器：三层 3×3 Conv+SiLU，宽度48，1×1 输出16通道；末层零初始化；
  `delta = 0.15*tanh(head)`。输入为最终 latent 和固定模板的 pixel-unshuffle 表示。
  不把模板平均降采样后当作保留了全部方向纹理；pixel-unshuffle 保留模板像素。
- 冻结 SD3.5/VAE。只有共享写入器参数更新；float32 VAE 允许对输入反向传播。
- 800 次 Adam 更新，lr=3e-4，有效 batch=2，以两个 microbatch=1 累积；无 dropout、随机攻击或测试适配。
  来源抽样日程由训练种子预先固定，与损失/检测表现无关。
- 与逐图版相同 RGB8 STE 目标：局部目标匹配权重16，其他像素权重1，加0.001 latent扰动MSE。
  这只是当前构造，不把局部像素目标损失下降等同于盲读取成功。
- 只使用最后第800步模型，不按 dev/test 选检查点。dev 与 test 均如实评价，开发失败不触发自动调参。

## 单次写入边界

`learning.write_once(writer,z,decode)` 在 `torch.inference_mode()` 中执行。
要求网络 eval 且参数全部 `requires_grad=False`，只调用一次 writer 和一次 decode。
接口没有原图、真实角度、梯度步数或优化器。每组评价前后检查共享参数与 buffer 哈希不变。
读取器仍仅接收最终 RGB 与公共配置。真实角度与中心位置仅在离线评价中用于误差计算。

测试每图独立保存单次前向结果、原图、质量、方向曲线和资源成本。
失败来源保留计划分母；已完成的科学失败不因 Run all 自动重算或增大预算。
单个工程错误可在同配置下修复后重试，原 failure.json 保留，汇总区分当前完成和缺失。

## 入口、缓存与恢复

Notebook：`notebooks/CEG_WM_AngleSync_Universal_V1_Colab.ipynb`。
内置源代码及哈希；选 GPU，配置有模型访问权限的 HF_TOKEN，挂载 Drive，Run all。

- 共享结果：`MyDrive/CEG-WM/angle-sync-universal-v1/runs/<identity>/`
- 新来源缓存：`MyDrive/CEG-WM/angle-sync-source-cache-v1/<generation_identity>/`
- 原逐图结果：仍为 `MyDrive/CEG-WM/angle-sync-feasibility-v1/runs/<identity>/`，本入口只读。

原四图只有在模型、来源、原始生成代码、软件与 GPU 身份一致，且已完成 latent 哈希验证时才复用。
不一致则在新缓存生成，绝不改写旧记录。共享来源缓存不含训练分组语义；分组由新运行的冻结 roster 控制。
新旧 Notebook 可以先后在同一 GPU 运行，不自动开第二个 runtime。

每50步保存共享参数和 Adam；恢复必须训练数据、代码、配置与环境身份一致。
最终模型校验成功后，重跑不会继续训练。生成、干净解码、训练、dev、test 分进程运行。
不要同时让两个 runtime 写同一新目录。

## 如何读结果和比较两条路线

- `training_cost.json`：训练更新、参数量、已完成训练片段的耗时及显存峰值。
  耗时不含来源生成、模型加载和硬中断后未落盘的工作，最后一次 checkpoint 序列化不计入该片段。
- `dev/summary.json` 与 `test/summary.json`：独立分母。test 为12来源、156标记条件、156未写入条件。
- `source_metrics.csv`：每源全图/局部 PSNR、最大像素改动、工程门槛，以及写入和解码耗时/显存。
  writer 时间不含扩散生成、加载或 CPU 文件读写；writer+decode 另报。冷启动第一张保留并标注。
- `readout.csv` 与逐图 `evaluation.json`：完整角度、位置、错误身份分数及失败。
- 所有来源按预定顺序分页绘图；不择优展示。全尺寸原图/写入图保存在每个来源目录。

旧四张开发图与新十二张 test 不是配对数据，不能直接比较成功率或给“更好”结论。
后续公平比较应让逐图优化在相同留出缓存上、按相同预定预算另行运行，并保留其按图优化成本。
原四图旧输出没有完整计时/显存字段，本代码不伪造或倒推这些成本。
当前共享 Notebook 不自动运行这项额外配对试验。

## 工程检查

```bash
python -m pytest experiments/angle_sync_universal_v1/test_universal.py -q
python experiments/angle_sync_universal_v1/build_notebook.py
python experiments/angle_sync_universal_v1/validate_notebook.py --output /tmp/angle-sync-shared-qa
```

synthetic 只验证共享训练→冻结→单次写入→统计的代码链路，不是 SD3.5 或未见真实图像泛化证据。
