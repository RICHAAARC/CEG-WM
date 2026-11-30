# 工程验证记录

日期：2026-11-30。所有验证均为本地CPU或模拟读取器，不是SD3.5实验结果。

- 显式单测：11 passed。覆盖float32/float16/bfloat16实际总预算、单分量对照共用系数、严格排名并列、top2界限、独立重采样、参考唯一筛选、内容不参与选角、C0失败不加载模型。
- C1模拟读取器：完整80条件写盘；再次运行不加载模型，不改变结果。这个模拟仅覆盖分支和存储协议。
- 内嵌原四线MemoryFix的每个文件与原Notebook逐字节文本一致；新worker与构建源一致。
- Notebook格式和每个代码单元编译通过，首代码单元仅Drive挂载。
- 整本Notebook用独立CPU缓存替身Run all：20/20图像、80/80 C0条件完成；C0未通过，C1正确为skipped_by_precheck，判定项为null。没有伪报C1失败为科学结果，也没有把未执行计为成功。
- 连续重复inspect/write/precheck/blind/report：已完成PNG、读取记录、预算记录均未改动。旧来源文件与原有AngleSync notebooks未改动。
- 新配置与用户W结果run.json的真实模式和阶段已核对。真实模型、GPU、Colab、Drive实验均未在本地启动。

完整CPU执行产物保存在仓库外 `D:/CodexData/artifacts/angle-sync-limited-loop-v1-20261130/engineering-final/`，包含执行Notebook和validation.json。
其中缓存完成元数据是明确标记的工程夹具，并未真实执行16步W优化。没有将该夹具冒充原W来源或方法证据。

待验证：用户在Colab执行真实C0；只有满足冻结前置条件才继续C1。真实画质、回正收益和泛化均不由上述工程检查建立。
