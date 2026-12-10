# 保存 RGB 的主体与位置预览

独立入口：`notebooks/CEG_WM_Subject_Mask_Layout_Preview_V1_Colab.ipynb`。
默认 CPU、Run all、代码内嵌，无需上传文件或 HF token。用户运行模型推理；开发端仅做严格权重加载与合成图工程测试。

## 范围与资产

- 输入固定为既有 confirmation run `11d258d9f4175b307e9f` 的 test03、test04、ABC_spatial/unmarked 原始 512 RGB。输入只读，不依赖正在运行的 21 通道结果。
- 输出独立 `MyDrive/CEG-WM/angle-sync-subject-preview-v1`，不改变任何水印配置。
- 冻结归档 InSPyReNet-SwinB，base 1024，depth64，threshold=None，float32。9 个模型源文件从旧 CEG 的 minimal vendor 逐字节复制；原版权和 MIT LICENSE 保留。未复制旧 provider、代理后端或治理代码。
- `asset_provenance.json` 列出源文件散列、来源、官方权重 URL 和固定 SHA256。官方 base MD5 与本地归档一致。严格加载 90,721,443 个参数成功，不代表真实分割效果已验证。
- 输入双线性 1024 RGB、ImageNet 归一化；保存最终 sigmoid 与官方 min-max 相对显著图，双线性恢复 512（align_corners=True）。相对显著图不是校准概率。
- 固定显著度 0.5 二值化，保留所有连通部分；不使用 quantile、Otsu、形态学补洞、最大连通域或梯度代理。低纹理/无主体须人工判断，不静默补成中心框。

上游：[transparent-background](https://github.com/plemeri/transparent-background)、[InSPyReNet](https://github.com/plemeri/InSPyReNet)。归档文件并未宣称等于当前上游 HEAD。

## 几何规则

保留既定零参考及九份内容的非零支持。标记使用 12×12 latent 窗、3.5/2.5 径向支持，32 个非零 latent 格；每格的全部 8×8 RGB 映射像素须属于主体。仅中心在主体内不合格。

公开网格为 x,y∈{48,56,…,464}，固定 grid_id 可反解原坐标。全部候选须与参考/内容支持无交叠，读取窗完整在原画幅内。读取窗本身可交叠，最小支持距离另报。这里检查的是名义 latent 载波支持映射，**不是证明 VAE 解码后的图像影响局限在这些像素内**。

确定性贪心先选主体边界余量最大的位置，再按距已有中心最远排序；平局按边界余量、y、x。选出的支持互不交叠，计数是容量下界。所有合法支持并集面积除以 32 是上界；两者之间不冒称精确最大容量。方向 C 未分配，这不是最终码本或自适应写入布局。

仅有小主体时如实报告容量不足；缺少明确主体时标注数值警示并始终保留人工复核状态。不会扩背景以凑齐 21 个位置。以后必须从注入前 VAE 预览冻结选址，检测不能消费私有 mask/选址记录。本次最终 RGB 准备不证明生成时预览和最终主体一致。

## 输出与续跑

每图保存 `maps.npz`（float32 相对显著图、sigmoid）、原图、16bit 显著图、二值 mask、轮廓叠加、候选位置、互不重叠排布和六联预览。
`candidate_positions.csv` 包含 2809 个公开位置的合法性及拒绝原因布尔字段；`packing.csv` 是容量下界的具体见证；`components.json` 保留全部组成部分。
`capacity.csv`、`summary.json` 保留两个来源及失败；模型加载、下载和逐图推理成本分别保存。

已完成图与已提交的浮点图复用，显式失败不会偷偷重试。仅断线且未提交的推理可能重新执行；不涉及任何水印更新。

**零扩散生成、零水印写入/优化/读取、零裁剪模拟。**“主体保留”只是本次场景前提。数值容量或工程 PASS 都不是水印可读性、裁剪鲁棒性或科学通过。

## 工程检查

显式运行 `python check_engineering.py <独立临时产物目录>`，使用合成 RGB 和合成显著图，测试完整支持约束、保护区、所有连通部分、容量上下界、映射、输出、续跑及失败分母。
`validate_notebook.py` 验证 notebook、内嵌载荷、源码一致性与独立路径。不会启动真实模型推理。
