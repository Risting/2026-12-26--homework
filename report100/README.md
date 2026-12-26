# 100 轮实验报告

本目录单独生成 100 轮实验的中文学术报告，保留早期短程训练报告及其源文件。生成器只读实验数据。生成报告无需运行训练或推理。

## 依赖与生成

使用 Python 3.10 以上版本、XeLaTeX、CTeX、Fandol、TeX Gyre、TikZ 和 pdflscape。本机核验环境为 Python 3.12 和 TeX Live 2026。

从代码仓库根目录运行下列命令。

```sh
python -B report100/make_report.py
```

输出文件为 `artifacts/epoch100/submission/KCL-MRI-report-100epochs.pdf`。排版中间文件位于 `artifacts/epoch100/report_build/final/`。使用 `--artifacts` 可指定包含 `qc/` 和 `epoch100/` 的目录。使用 `--preview` 只进行排版检查，读取群体构成和配准统计，其余内容留空，不写入提交目录。

## 数据与核验

- 固定受试者划分来自 `splits/kcl_v1.json`，切片数和配准数据来自 `artifacts/qc/{T1,T2}/summary.csv`。
- 各模型的 100 轮训练记录来自 `artifacts/epoch100/{A,B,C,D,T2}/history.csv` 与 `complete.json`。程序核对每两轮的验证记录，重新计算所有候选轮次的选择结果，并与 `results/freeze.json` 比对。
- 以 `artifacts/epoch100/results/subjects.csv` 逐人结果计算均值、样本标准差、配对差值及改善人数，核对 `summary.csv`。末轮与验证选定的评价共用同一插值基线。
- 全测试队列对照图来自 `artifacts/epoch100/results/figures/{T1_comparison,T2_grid}.png`。第 9 页为 A4 横向影像与误差对照图。训练曲线、验证曲线与受试者配对差异图按记录绘制为矢量图。
- 训练后期按第 61 至 80 轮、81 至 100 轮划分。每段含 20 轮总损失和 10 次验证。末段验证 SSIM 的样本标准差衡量轮次间波动，区别于组间结果表的受试者间标准差。
- 图像观察、讨论和结论以本次实验为准。更换数据或重训后应重新核实群体层面的定性描述。

如需逐页检查，安装 Poppler 后在仓库根目录运行下列命令。

```sh
pdftoppm -scale-to 1300 -png artifacts/epoch100/report_build/final/report.pdf artifacts/epoch100/report_build/final/p
```
