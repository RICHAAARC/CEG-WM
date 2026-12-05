# 12来源确认：断点续跑

独立Notebook：`CEG_WM_MatchedSpatial_Calibrated12_Resume_V1_Colab.ipynb`。
GPU、挂载原Drive、HF_TOKEN，然后Run all。全部代码内嵌，无需上传。

源运行固定为`angle-sync-calibrated-confirm-v1/runs/36525b7a5b461ec1a827`。
新输出在`angle-sync-confirm-resume-v1/runs/`。源文件只读；先逐文件哈希复制并核验缓存、图像和检查点，再继续。
不调用来源生成。已完成单元直接复用；未完成单元恢复参数及Adam。
0.048强度、目标、窗口、读取器、阈值、来源与身份不变。CAL全部720记录仍作预检。

## 本次断线状态

已核实AB_local十二来源和ABC_spatial前三来源完成：240更新、75图。
ABC_spatial/test04实际checkpoint包含completed=[0,1,2]、三份日志/成本及Adam状态；活动账本reserved=4。
源检查点最后修改于2026-12-05 08:52:31 UTC，用户已确认运行时停止。

恢复重做未提交的第4步，使该单元最终有16次有效更新。累计尝试为17（含中断一次），额外损失耗时/调用数未知，不填成零。
新副本将旧预留账本内容写入`resume_events.json`，随后只调整新副本的活动账本；源账本不改。journal先写后恢复，重复调用不重复记账。
如再次发生硬中断，用户再次Run all时会记录新增中断尝试；不自动重试有failure.json的数值/代码失败，不因检测结果追加优化。

## 报告与停止边界

- 数值检测仍保留720条件固定分母；全部写入产物就绪才开始读取。
- `abandoned_attempts`、`total_attempts_including_abandoned`和`lost_compute_seconds`明确额外计算。
- 受影响路线的`equal_original_total_compute_budget=false`，不把数值成功冒称为严格同总尝试预算的确认通过。
- `frozen_budget_confirmation_pass`将数值门槛与总计算预算可比性分开；画质另审。
- 不覆盖旧结果、不扩多通道或九区；不自动重新校准。
- 环境变化记入`runtime_attempts.jsonl`，运行目录身份不依赖新GPU，避免换运行时丢失续跑。

CPU验证会模拟三步后第四次预留中断，执行Notebook全部单元，核对恢复13次更新、最终16提交/17尝试、原文件及已完成图像不变，并再次Run all验证幂等。它是ToyRuntime工程测试，不是实际SD3.5成功证据。
