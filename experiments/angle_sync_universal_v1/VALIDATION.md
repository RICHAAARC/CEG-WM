# 共享路线交付检查（2026-11-29）

本文件记录工程检查，不报告共享嵌入器的真实模型效果。

- `python -m pytest experiments/angle_sync_universal_v1/test_universal.py -q`：7 项通过。
  覆盖来源划分、拒绝非训练来源、断点恢复一致性、冻结参数的一次写入、最终步模型约束、
  缺失来源保留分母，以及旧缓存只读复用和环境不匹配拒绝。
- 新 Notebook 经 nbformat 校验，全部代码单元在真实 Jupyter 内核中执行完成。
  验证副本明确开启 `VALIDATION_ONLY`，使用 CPU、合成图像和恒等解码器，
  6/2/3 来源、8 次共享训练更新。交付 Notebook 默认仍为真实模型模式。
- 已检查输出方向曲线和局部质量图：所有来源按固定顺序分页，图上标记
  `SYNTHETIC ENGINEERING ONLY`、共享单次写入路线及 dev/test 分组。
- 未运行本路线的 SD3.5/CUDA 生成或训练；显存适配、真实模型运行时间、泛化效果尚待 Colab 验证。
- 逐图版目录及 Notebook 相对 `6d33475c50f2ff2e249fc84698b88370c97c303f` 无改动。

另有用户已完成的逐图真实试验 `ea0c48dba35268e69e86`：4/4 来源完成，
工程门槛 0/4、正确标记提议 0/52。这是另一条路线的负结果，不能混作本路线的评价。
使用其保存 RGB 的 CPU 重放/理想 RGB 模板对照也不构成本路线的真实模型实验。

交付时本地工程检查产物：
`D:/CodexData/artifacts/angle-sync-universal-v1-20261129/engineering/ENGINEERING_ONLY_executed.ipynb`。
