# 100 轮实验的研究汇报

在 `code` 目录启动 PowerShell。以下命令只读取预处理质检、训练记录与测试汇总，生成文稿时无需显卡。

```powershell
.\slides100\render.ps1 -Methods
.\slides100\render.ps1 -Preview
.\slides100\render.ps1
```

第一条仅预览前四页，第二条预览全稿，第三条生成正式稿 `artifacts/epoch100/submission/KCL-MRI-slides-100epochs.pptx`。输出前清空演示文稿及嵌入工作簿的文档属性。每次运行均在 `artifacts/epoch100/slides/build-*` 下保留独立的预览和验证记录。以本次命令输出的目录为准。

## 运行环境

沿用本机 Codex 的 Node.js、Artifact Tool、Sharp、Python、openpyxl 与演示文稿工具包。文稿使用 Microsoft YaHei 字体。若本机目录不同，使用参数 `-Dependencies` 指定包含 `node` 与 `python` 的依赖根目录，使用 `-PresentationSkill` 指定含 `container_tools` 的演示文稿工具目录。

## 数据要求

- `splits/kcl_v1.json` 与 `artifacts/qc/T1/summary.csv`、`artifacts/qc/T2/summary.csv` 提供固定划分、切片数和配准统计。
- 封面与末页使用 `artifacts/slides/sub-HYPE18_GE_T1_z153.png`、`artifacts/slides/sub-HYPE10_GE_T2_z138.png` 两张配对数据集的原始轴位影像。也可将两张图置于 `artifacts/epoch100/slides/`。缺图时从 `../KCL` 读取对应的原始体数据。
- `artifacts/epoch100/` 下各训练方法需有完整的 `history.csv` 和 `complete.json`。每种方法必须完成 100 轮，四种 T1 方法共用的 10 轮预训练另计。
- `artifacts/epoch100/results/` 下需有 `freeze.json`、`summary.csv`、`subjects.csv`。只读本次 100 轮实验的第 100 轮和按验证集选择的结果。生成器会依据验证记录复核模型选择，根据受试者指标复算每种方法的均值与样本标准差。
- `artifacts/epoch100/results/figures/` 下需有 `T1_grid.png`、`T1_error.png` 和 `T2_grid.png`，均由 `scripts/figures100.py` 生成。幻灯片保留全部测试受试者、原始灰度与误差色标，列标题改为可编辑文字。

## 核验范围

先检查文稿包结构、版式、原生表格、原生图表、嵌入工作表与演讲备注，再导出逐页图片。曲线横坐标按十轮分段，每段分别取十次像素损失、五次验证集 SSIM 的均值。原生图表的工作表保留数据来源，曲线平滑统计不参与模型选择。数据变更后应重新核阅版面和文字结论。
