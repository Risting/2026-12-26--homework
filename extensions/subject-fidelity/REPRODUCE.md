# 复现实验

本目录是对原项目的增量扩展，沿用仓库根目录的 `src/kcl_mri`、`splits/kcl_v1.json` 和 `artifacts/qc/T1/summary.csv`。基于上游版本 `dcaf8f52d740a4bb10517b389d49be3e9ed20e8d`。请保留相对目录结构。公开包包含[去标识的数值记录](raw/)，汇报含 KCL 公开数据的处理后切片示例，不含原始扫描体积或扩展权重。若只核对已发布的表格，在仓库根目录运行 `python3 extensions/subject-fidelity/verify.py` 即可。

## 环境与快速检查

使用 Linux、Bash、Python、PyTorch、NumPy、SciPy、scikit-image、nibabel、Pillow 及系统工具 curl 和 gzip。训练需要 CUDA，代码以每个任务可见的第一张 GPU 为默认设备。原始运行环境如下，两个逻辑组可以在一张卡上依次重跑。PyTorch 版本与硬件不同会导致浮点运算、随机数和吞吐差异。

| 环境 | Python | PyTorch | NumPy | SciPy | scikit-image | nibabel | Pillow |
|---|---|---|---|---|---|---|---|
| 组 1 | 3.10.12 | 2.14.0，CUDA 13.0 | 2.2.6 | 1.15.3 | 0.25.2 | 5.4.2 | 12.3.0 |
| 组 2 | 3.9.18 | 2.2.0，CUDA 11.8 | 1.23.3 | 1.13.1 | 0.19.3 | 5.3.2 | 9.2.0 |

在仓库根目录运行。第一条检查不下载数据，在 CPU 上检查八种方法的解析终点、网络调用数与有限梯度。可通过环境变量 PYTHON 指定解释器。保留 Python 断言，避免启用优化模式。

```bash
cd extensions/subject-fidelity/code
bash run.sh check
```

## 数据和质控

请先查阅并遵守各数据源使用条件。下载脚本按需访问公开数据源，已有文件会与[输入清单](data/files.csv)核对字节数和 SHA-256。KCL 采用 [OpenNeuro ds006557](https://openneuro.org/datasets/ds006557) 的 HFC 轴位及 GE MPRAGE，沿用原项目的 23 人和划分。下载使用公开 S3 路径，未验证其与历史快照逐文件一致。北邮采用 [PairedMRIData](https://github.com/AI4DMR/PairedMRIData/tree/5d17c8112d08837dd93f9c81df8ad1826e5024e6) 的 10 对同号 MSSE 与非 ND MPRAGE。只有能合法获取数据时才执行下载。

```bash
bash run.sh fetch
bash run.sh prepare
```

两种数据按各自目录配对，使用原仓库低场去噪、强度标准化和跨模态互信息刚性配准。首次配准保存在 `prep`。北邮三例再按低场实际采集层面搜索变换，其余七例链接首次缓存，形成 `bupt-r2`。检查仿射关系、前景重叠、错移和镜像对照及叠图边缘。若检查异常，应复核实际数据和配准，不能通过查看测试分数调整预处理。

## 训练、验证与最终评测

下列命令按顺序可在单机运行。多设备时两组主训练可并发。粗模型完成后方可运行 extend1。extend2 只依赖预处理。transfer 依赖 main1 的 M。不要对相同输出目录同时启动两个写入任务。训练从已保存断点恢复，已完成的分支会跳过。若改变协议，使用新的工作副本。

```bash
export CUDA_VISIBLE_DEVICES=0
bash run.sh main1
bash run.sh main2
bash run.sh coarse
bash run.sh extend1
bash run.sh extend2
bash run.sh transfer
bash run.sh validate
```

| 阶段 | 入口与输出 |
|---|---|
| main1 | W、D、A、M、L、F，见 `runs/main/group-1` |
| main2 | W、D、M、S3、C3、R、R3、N，见 `runs/main/group-2` |
| coarse | R3 四折训练侧预测和全训练集粗模型，见 `runs/extend/coarse` |
| extend1 | resreg、resflow、pyr_ind、pyr_ar，使用粗预测 |
| extend2 | reg、flow、ddim、bridge，共享低场三层条件 |
| transfer | 北邮留一，见 `runs/bupt-r2-M/heldout.csv` |
| validate | 数据隔离检查、逐人复算、误差分解、采样比较、选择与验证者端到端检查 |

全部验证结果可在 `runs/selection/all`、`runs/extend/sampling`、`runs/identity` 查看。主选型使用验证集平均 SSIM，同分时 MAE 小者优先。扩展方法回归一步、其他四步且只取一次输出。多步扫描与随机均值只作为分析。融合候选为 S3 占 25%、50%、75% 的 S3/R3 组合，以及 S3 与验证集最强单扩展方法等权组合。融合超过最强单模型至少 0.001 SSIM 且三人中至少两人改善才可入选。查看 `selection.json` 及各项检查后，单独执行以下两步。

```bash
bash run.sh freeze
bash run.sh final
```

冻结清单记录选择、权重、代码摘要和采样规则。仅在冻结后对四名既有测试受试者进行一次固定比较。已写入的预测按方法和受试者复用。输出 `runs/final/summary.csv` 及本地逐人记录。此测试集已有原项目公开结果，不能宣称为首次盲测。完成后不要据此修改方案或选择权重。

## 可选外部验证

使用 [MRI-PairedField](https://huggingface.co/datasets/lipeirong/MRI-PairedField/tree/main/data/zenodo_20281403) 中来自 LUMC 的 11 对 T1W 文件。在 code 目录执行 `python3 sources.py fetch Leiden`，随后执行 `python3 sources.py verify all`。完成 validate 后运行 `bash run.sh external`。核对 `runs/leiden-derived/summary.csv`。不使用同一合集中的 KCL 副本。该衍生集的低场图使用了配对 3T 掩膜，不能用于证明无高场辅助的实际部署效果。

不要直接提交运行目录。完成固定测试审计后，执行 `python3 examples.py` 即可在 `runs/final/examples-private.png` 生成融合相对 S3 得分升降最大的两个案例，展示低场、3 T 参考、预测与绝对误差，图片仅供有权限的环境查看。

## 导出实验记录

在 code 目录执行 `python3 export_records.py`，将完整运行记录转换到新的 `local-records/`。它只导出数值、方法标签和配置，以随机代号替换原编号，拒绝混写两次导出的记录。该目录不会覆盖已经发布的 raw。可选的跨环境回放需在导出前运行，否则不会有 drift 表。比较不同复跑时，应按方法和队列统计，不能用重新生成的代号直接跨次匹配。

## 汇总与回放

`code/aggregate_tables.py` 仅按方案汇总平均值，不导出参与者编号、图像或路径。在全部阶段（含 external）完成后，使用原来的解释器依次运行下列命令即可更新自己副本中的汇总表和图。请保留原版以便比对。

```bash
python3 aggregate_tables.py
python3 make_charts.py
```

图表与统计数据分别位于 `figures`、`tables`。验证集中的 selected 指向 `runs/selection/all/selection.json` 确定的组合。disagreement 表中 precision 是按分歧或梯度选出最高 10% 体素后，落入该受试者绝对误差最高 10% 的比例。lift 为其与随机选择基准的比值。该诊断不等于概率校准。

若需核对重复推理，可在 code 下使用已训练的权重，令 PYTHONPATH 指向仓库根目录下的 src，再运行 `python3 drift.py R3 S3 reg flow bridge ddim`。只对验证者回放。训练硬件和框架版本不同可能造成微小数值误差，跨环境报告应同时列有效区域内误差及指标变化。

## 数据来源

- Váša 等，2025。[OpenNeuro ds006557 数据记录，版本 1.0.2](https://doi.org/10.18112/openneuro.ds006557.v1.0.2) 和 [Imaging Neuroscience 研究论文](https://doi.org/10.1162/IMAG.a.930)。历史版本号用于定位原队友的参考数据。
- Tan 与 Zong，2026。[跨场强配对 MRI 脑影像数据集的构建](https://xhyxzz.pumch.cn/en/article/doi/10.12290/xhyxzz.2026-0431)，协和医学杂志 17(4)，985–992。只使用同时具有两种场强的 10 人。
- [LUMC 数据来源](https://doi.org/10.5281/zenodo.20281403) 与 [MRI-PairedField 归档](https://doi.org/10.5281/zenodo.22816860)。使用的是[已经传播配对高场脑掩膜的衍生版本](https://github.com/PeirongLiL/MRI-PairedField/blob/main/docs/PROCESSING.md)。
