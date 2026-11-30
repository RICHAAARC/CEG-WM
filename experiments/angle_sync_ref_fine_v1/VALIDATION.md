# 交付验证：2026-12-01

本次只完成代码与CPU工程验证，没有运行真实SD3.5、远端GPU、Colab或改写Google Drive。

- 新Notebook格式和全部代码单元编译通过，首个代码单元仅挂载Drive。
- 14单元完整Run-all，使用标识为`synthetic_engineering_only`的CPU图像fixture与Toy VAE。
- 80/80条件完成，20行臂×角比较；数值重放和历史决策重放通过（仅CPU fixture）。
- 对inspect/read/report再次运行：91个逐条件JSON/细回正PNG哈希不变。
- 283个fixture源文件哈希不变；所有旧AngleSync Notebook哈希不变。
- 冻结的原强度Notebook载荷每个文件SHA256一致。新worker单独打包，不改旧读取器。
- 对本地已下载的真实运行`a046a31ccf045d1c3505/run.json`只读核对：base_config和design与内置版本完全一致。
- 选角测试覆盖符号、原图独立重采样、中心缓存、0角、边界/并列/参考失败、粗拒绝不重开、内容不参与选角、输出路径隔离、失败分母及源完整性。
- 已检查Notebook实际输出表：全部五臂×四角均显示完成分母、直接/粗/细/真值内容计数、增益/损失及拒绝数；无错误输出。

完整CPU执行件和`validation.json`在本地验证目录`/home/richar/.cache/angle-sync-ref-fine-qa-final/`。
CPU排名不构成水印检测证据，也没有证明细搜索优于粗回正。
真实GPU可能因数值路径不同出现历史分数重放误差；新Notebook保留固定容差并独立报告决策改变，不默默放宽。
