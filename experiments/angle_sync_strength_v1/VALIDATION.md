# 工程验证记录

2026-11-30。此记录仅为本地CPU替身与静态工程检查，没有执行真实SD3.5、远端Colab或GPU实验。

- 15项显式测试通过：除强度/像素MSE外写入配置一致，三种强度在float32/float16/bfloat16下的实际预算，低PSNR不能阻止可读性C0，原可读性失败仍阻止通过，匿名映射不进入审查包，评分/编号续跑保留，旧联合payload逐文件冻结，Notebook格式与首单元约束。
- 无MSE兼容检查：全部目标满足且梯度为0允许固定预算继续；正目标但零梯度或非有限梯度仍失败。非零梯度情形下新包装与冻结联合实现的损失及梯度一致。
- 修订后的发布Notebook完整CPU Run all通过：192次真实执行的替身Adam更新，80份图像文件，320个C0条件，80个匿名审查条目。没有为了测试减少16步预算。
- CPU替身各路线C0未通过，C1按规则跳过；未将此提升为真实模型结果。数值质量门槛已删除，最终强度保持null，人工画质审查保持pending。
- 重复write/precheck/blind/report通过：无追加更新，检查点、PNG、读取记录、分量分配、匿名映射和评分表未改动。
- 输入源文件和此前AngleSync Notebook保持原字节；最终只读一致性检查通过。
- 已查看发布版匿名预览面板：整图、2倍最近邻局部、匿名编号及说明可见，没有配置标签或裁切缺失。没有把CPU替身噪声图当作真实自然画质证据，也未声称浏览器HTML渲染检查。

最终工程产物：`D:/CodexData/artifacts/angle-sync-strength-v1-20261130/engineering-release/`，含执行Notebook、validation.json、审查ZIP及CPU结果。
此前完整CPU检查位于engineering-final，发布验证以engineering-release为准。

真实运行仍由用户在Colab执行。新结果须结合独立读取、全部匿名自然画质审查判断，不能用本工程记录、PSNR、或单张较佳结果选择最终强度。
