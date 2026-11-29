# 阶段 B 交付检查（2026-11-30）

本记录只描述工程验证。没有启动真实 SD3.5/GPU 实验，没有阶段 B 科学结果。

1. `python -m pytest experiments/angle_sync_stage_b_v1/test_stage_b.py -q`：9 项通过。
   检查0°与原阶段 A 逐值一致、旋转预算和局部支持域（float32/float16/bfloat16）、
   PIL/tensor旋转方向、同身份对照/零度去重、原读取分数一致性、等高峰不择优解释、
   缺失条件保留分母、读取缓存恢复，以及生成入口的同种子和回调配置。
2. Notebook 为13个单元，其中6个代码单元；全部在实际 Jupyter 内核中执行。
   验证副本使用CPU、合成图像、恒等VAE，完整运行24个唯一生成臂、312个唯一攻击条件。
   交付 Notebook 默认真实模型模式，未混入合成输出。
3. 已查看方向响应与局部对照图。图上明确标记 `SYNTHETIC ENGINEERING ONLY`。
   预旋转、同身份正向对照、未写入曲线分别显示；0°不显示虚假的重复独立对照。
4. 阶段 A 与此前两个 Notebook、对应实验目录、原 CEG `src/` 无改动。

工程执行副本：
`D:/CodexData/artifacts/angle-sync-stage-b-v1-20261130/engineering/ENGINEERING_ONLY_executed.ipynb`。

真实 Colab 的模型载入、显存、运行耗时、各通道读取及方向选择性仍待运行验证。
