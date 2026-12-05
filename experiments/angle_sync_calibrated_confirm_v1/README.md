# 冻结校准后的12新来源复核

独立入口：`CEG_WM_MatchedSpatial_Calibrated12_Confirmation_Colab.ipynb`。
Run all，挂载已有Drive并提供SD3.5 Medium访问凭据；不上传代码。

绑定CAL `f29f630dc2d397b57f5f`，共享阈值0.027525844052433968，严格`rank == 1 and margin > threshold`。
预检核对冻结资产、CAL run和720条原始记录哈希，以及68个历史方法/配置文件。
历史run把整个venv也纳入了code清单；本交付不把安装路径当方法资产，分别记录CAL/TEST依赖版本。
不宣称跨硬件精确数值重放。CAL文件只读；新输出位于`angle-sync-calibrated-confirm-v1`。

## 固定实验

- AB_local与ABC_spatial，匹配码本V2，复用原写入/读取路径。
- 并集总相对L2 0.048，每来源每路线16更新；12新来源×2路线=384更新。
- 四种位置/角度身份各三来源。提示词、种子与既有开发/CAL不重复。
- 五臂：unmarked、marker_only、reference_only、content_only、combined。
- 三个既定偏心旋转/裁剪姿态，主密钥与独立TEST错误主密钥，共720条完整盲读。
- 576条负例来自12个来源簇；不当成576个独立样本，不声称固定FPR保证。
- AB三旋转视图，ABC原视图；均16空间相位、NMS前二、零参考选姿态、一次内容读取。
- 不使用内容选角；位置/攻击真值只在盲判定之后用于研究评价。

每路线核心数值门槛：marker_only定位12/12、combined定位12/12、combined校准完整链12/12、288条所测负例零接受且360条全部完成。
其他姿态完整报告。单一预旋转标记不代表大角度覆盖。
所有失败与缺失显式留存；不按测试结果改阈值、加步、筛来源。到此停止，不扩九区或多通道。

## 质量与证据边界

CAL的240张匿名面板已作AI全图/三个局部窗口筛查，未见明显水印式图案；自行车结构、容器形状、提示词属性仍有缺陷/疑点，且对应未写入图也存在。
这是有限AI筛查，不是人工感知研究或所有图像自然度通过。TEST全部120输出另做匿名质量复核，质量不由数值门槛自动授予，不设PSNR硬门槛。

这是冻结逐图优化算法的独立来源复核，非共享嵌入器一次前向泛化。
本地工程QA使用ToyRuntime，不加载模型/GPU；不能支持真实水印成功。

重建：`python experiments/angle_sync_calibrated_confirm_v1/build_notebook.py`。
检查：显式运行本目录`test_confirmation.py`和`validate_notebook.py --output <独立QA目录>`。
