# 交付验证记录（2026-11-29）

## 已完成

- 10 项 CPU 检查通过：旋转符号/通道身份、全图非中心定位、常量图拒绝、NCC 独立计算、
  固定预算断点恢复、无信号失败、缓存篡改拒绝、缺失分母、盲检测接口/无旧模块导入、冻结 VAE 输入梯度。
- 梯度测试使用随机初始化的小型 AutoencoderKL，并从下载的 `diffusers==0.35.1` wheel 加载实现；
  没有加载 SD3.5 权重。冻结参数、eval 和 gradient checkpointing 同时开启，输入梯度非零且有限。
- Notebook 结构验证、全部代码单元语法检查、内置代码与外部源文件逐字一致检查通过。
- 使用真实 Jupyter kernel 执行全部 15 个 Notebook 单元；仅在验证副本中切换为
  `VALIDATION_ONLY=True`，用 toy decoder 替代 SD3.5，并跳过 Colab 挂载、认证与安装。
- 工程执行覆盖 4 个合成来源、104 个条件槽位、CSV/JSON、响应曲线及全图/局部对照图。
  图表明确标记 SYNTHETIC ENGINEERING ONLY，已查看方向曲线与局部对照的实际渲染。
- 交付 Notebook 保持真实运行默认值；不含合成执行输出或伪造的真实结果。

## 尚未验证

当前执行环境只有 CPU PyTorch。未执行 Colab 授权、Colab 环境安装、模型权重下载、
真实 SD3.5 生成或 GPU 潜变量优化，因此模型访问、Colab 依赖兼容、GPU 显存与实际方向响应仍待运行确认。
不能将上述检查解释为水印有效、画质合格、低误报或理论创新成立。

## 重现工程检查

```bash
python -m pytest experiments/angle_sync_v1/test_pilot.py -q
python experiments/angle_sync_v1/build_notebook.py
python experiments/angle_sync_v1/validate_notebook.py --output /tmp/angle-sync-notebook-validation
```

最后一个命令需要 nbformat、nbclient、ipykernel、Jupyter client 以及运行器的数值/绘图库。
真实模型验证：打开交付 Notebook，选择 GPU、配置 HF_TOKEN 并挂载 Drive，Run all；
查看 summary.json、response_curves.png 与原图/局部画质图，保留所有失败来源。
