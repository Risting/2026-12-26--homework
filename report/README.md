# KCL 配对影像短程训练报告

报告对应 KCL 公开数据的 64 mT 至 3 T 配对实验。正文与网络结构图位于 `report.tex.in`。程序使用 Python 标准库读取训练日志和测试结果，校验统计口径，再让 XeLaTeX 排版。训练服务器无需安装 TeX。

## 生成

本机使用 Python 3.12 和 TeX Live 2026。需要能在命令行调用 `xelatex`，并安装中文支持、Fandol 字体、TeX Gyre 字体、TikZ 与 trimclip。在代码仓库根目录执行下列命令。

```sh
python -B report/make_report.py
```

正式 PDF 输出到 `artifacts/submission/KCL-MRI-report.pdf`。编译源文件和日志保存在 `artifacts/report_build/final/`。若有表格溢出、字体缺字或总页数变化，脚本保留编译文件以便检查，停止更新正式 PDF。

可用 `--artifacts 路径` 指定另一份结果目录。使用 `--preview` 只检查版式，空字段和预留图框不会进入正式报告。

## 输入与核对

| 输入 | 作用 |
| --- | --- |
| `splits/kcl_v1.json` | 检查 16、3、4 人的划分与测试编号 |
| `artifacts/qc/{T1,T2}/summary.csv` | 计算每组切片数、配准互信息、前景 Dice 和覆盖率，绘制配准前后互信息分布 |
| `artifacts/qc/T1/*_stages.png` | 按训练集顺序选择首幅可用的预处理过程图 |
| `artifacts/qc_v1/{T1,T2}/summary.csv` | 若保存了首次配准结果，则补充重试前后的群体统计 |
| `artifacts/runs/{W,A,B,C,D,T2}/{history.csv,complete.json}` | 训练曲线、实际耗时、峰值已分配显存和验证检查点 |
| `artifacts/results/freeze.json` | 从冻结记录读取主模型，按验证分数独立复核 |
| `artifacts/results/{subjects,summary}.csv` | 核对每组受试者、层数、训练轮次、均值和样本标准差 |
| `artifacts/results/figures.csv` 和 `figures/*.png` | 展示中间层和有效区平均绝对误差最大层 |

脚本只读取现有实验结果，无需再次执行模型前向计算。表中粗体按未舍入均值选择。图像观察及讨论对应本次实验，若更换数据、参数、作图布局或设备，请重新核对文字和图片裁切位置。

## 渲染检查

安装 Poppler 后，可将报告逐页转为 PNG，检查文字、图例与裁切位置。以下命令同样从仓库根目录运行。

```sh
pdftoppm -scale-to 1300 -png artifacts/report_build/final/report.pdf artifacts/report_build/final/p
```
