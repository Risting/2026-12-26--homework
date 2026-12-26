# 研究汇报复现

从 `code` 目录使用 PowerShell 运行以下命令。生成器只读实验结果，不调用显卡训练或推理。

```powershell
.\slides\render.ps1 -Methods
.\slides\render.ps1 -Preview
.\slides\render.ps1
```

第一条仅预览方法部分，第二条预览完整内容，第三条生成正式的 `artifacts/submission/KCL-MRI-slides.pptx`。完整构建在输出前清空文档属性，检查匿名受试者编号、汇总指标、权重轮次和演讲备注。每次在 `artifacts/slides/build-*` 保留预览图与验证记录，复核时以本次命令打印的目录为准。输入变更后重新检查末六页的图像和文字是否对应。

## 依赖

演示文稿生成采用本机 Codex 的 Node.js 运行环境、Artifact Tool 和 Sharp，以及演示文稿工具包提供的版式与导出验证模块。无需修改训练用 Python 环境。本机验证的 Artifact Tool 版本为 2.8.268。若目录与默认布局不同，使用 `-Dependencies` 指定包含 `node` 与 `python` 的运行环境根目录，使用 `-PresentationSkill` 指定含 `container_tools` 的演示文稿工具目录。中文字体为 Microsoft YaHei。

## 输入清单

- 封面与末页优先读取 `artifacts/slides/sub-HYPE18_GE_T1_z153.png` 和 `artifacts/slides/sub-HYPE10_GE_T2_z138.png`。轻量工程包带有这两张真实轴位切片即可离线重建汇报。缺少其中任何一张时，生成器会从 `../KCL` 对应训练集的 NIfTI 文件重新渲染并缓存。
- 固定划分在 `splits/kcl_v1.json`，配准图和清单在 `artifacts/qc/T1` 与 `artifacts/qc/T2`。
- 第 5 页默认复核一例明显过度旋转。需要 `artifacts/slides/unconstrained_T1_sub-HYPE13.json` 和同目录的 `unconstrained_T1_sub-HYPE13_overlay.png`。若未保留初次配准记录，自动改用训练集第 06 号的轴位和矢状位配准图。
- 实验结果目录 `artifacts/results` 中需具备 `freeze.json`、`subjects.csv`、`summary.csv`、`figures.csv` 及 `figures` 子目录。以验证集选择的主模型为准，不用测试结果替换主模型。
- 结果页保留固定 12 轮消融对照和各组按验证集选取的权重对照。报告脚本使用一致的受试者级统计口径。
