# 怎样复算北邮多序列对照

本扩展依赖[小组仓库的固定版本](https://github.com/taiyigong333/2026-12-26--homework/tree/16b9a8f0bf9cc9eecd8755f2c9f98bd5529d0911)。保持路径为 `extensions/bupt-multisequence`。完整实验依赖同仓库的 `src/kcl_mri`、`extensions/subject-fidelity`、`splits/kcl_v1.json` 及 KCL 质控和缓存校验表。保持上游代码和表格不变。

## 汇报中的小组单层基线

小组已完成的直接迁移、从头训练和单层微调三行由 `extensions/subject-fidelity/tables/transfer.csv` 提供。汇报用的 M 取自 adapt 行。扩展算法另行预训练，保留配对比较 D−B、E−B、F−B 和 H2−D。两批匿名编号只在各自表内使用。

独立解压的代码包中，`tables/report_summary.csv` 记录汇报均值和相对 M 的三项差值，`tables/group_transfer.csv` 是组内原表的副本。复核脚本检查原表内容、每个均值和相应差值。原始评估表中的同名 M 属于训练复核，未改变实验记录。完整重建汇报图表仍需小组固定版本中的原始迁移表和逐人数字。

## 只复核已公开的数字

在仓库根目录运行以下命令。第一项只需要 Python 和 NumPy。第二项是小组已有的复核程序。

```bash
python3 extensions/bupt-multisequence/verify.py
python3 extensions/subject-fidelity/verify.py
```

本轮公开表的 Q 编号是打乱顺序的独立代号。程序按受试者重算 16 个条件的均值、样本标准差、配对差、差值中位数和改善人数。公开编号改变了重采样时的数据顺序。因此区间端点的精确复算请使用本地原序的 `results/tables/person.csv` 和 `code/summarize.py`。区间只描述 10 人的观测波动。

## 生成小组汇报

可直接下载 [16 页 PPTX（含逐页讲稿）](slides/group-16.pptx?raw=true) 和 [16 页 PDF](slides/group-16.pdf?raw=true)，也可[在线预览](slides/group-16.pdf)。

如需重新生成，在完整仓库根目录运行下列命令。只依赖 `python-pptx` 和仓库中的原稿与结果表，无需下载影像、权重或安装训练环境。

```bash
python3 -m pip install python-pptx==1.0.2
python3 extensions/bupt-multisequence/code/briefing.py
```

脚本将两个文件写入 `extensions/bupt-multisequence/work/briefing/`。可用 `--output-dir` 指定其他输出目录。

- `group-16.pptx` 保留[小组原稿](../subject-fidelity/slides/briefing.pptx)前 11 页和备注。第 12–15 页依次展示北邮输入设计、配对差、结构复核和双路融合。第 16 页并列总结 KCL 与北邮。
- `briefing.pptx` 只含后五页。可直接下载[可编辑版](slides/briefing.pptx)或阅读[PDF](slides/briefing.pdf)。新增页采用汇总数据，图形和文字均可编辑。

仓库中的 16 页下载版压缩了原稿内的插图，便于传输。上述命令生成的 PPTX 保留原稿插图的分辨率。两版的文字、可编辑图表和讲稿一致。

要导出 PDF，可在 PowerPoint 中打开合并稿并另存为 PDF。使用已安装 LibreOffice 与 Noto Sans CJK 字体的 Linux 环境时，也可在仓库根目录执行以下命令。PDF 与 PPTX 保存在同一输出目录。

```bash
(cd extensions/bupt-multisequence/work && bash ../code/office.sh briefing briefing/group-16.pptx)
```

课堂版在本地保留逐人对照和误差图。下方 `graphics` 步骤需要完整复现输出，课堂版与公开版共用同一份结论和讲稿。

## 准备数据和两个 Python 环境

- 系统为 Linux，训练使用 PyTorch 2.6.0 和 CUDA 12.4，硬件为两张 RTX 3090。Python 3.10 环境的依赖见 [requirements.txt](requirements.txt)，按平台选择 PyTorch wheel。为还原小组的配准数值，另建一个安装 [requirements-registration.txt](requirements-registration.txt) 的环境。不要启用 Python 的 -O 选项，数据与权重检查依赖断言。
- KCL 来源为 [ds006557 v1.0.2](https://doi.org/10.18112/openneuro.ds006557.v1.0.2)。同日 64 mT 轴位 T1 和 3 T T1，按小组既定名单划分。指定 `KCL_CACHE` 为含有 `cache/T1` 和 `qc/T1` 的上游处理结果根目录。如从头配准，在配准环境运行下方的 KCL 命令。须按原项目约定准备同日扫描目录。核对训练与验证的 19 个缓存哈希和全部 23 人的层数。
- 北邮来源为 [PairedMRIData 固定版本](https://github.com/AI4DMR/PairedMRIData/tree/5d17c8112d08837dd93f9c81df8ad1826e5024e6)，仅用完整配对 001 至 010。原始路径和 SHA-256 见 [data/bupt_40.csv](data/bupt_40.csv)。指定 `BUPT_INPUT` 为平铺目录，按表中 subject 和 sequence 命名为 `001_MSSE.nii.gz`、`001_FSE.nii.gz`、`001_FLAIR.nii.gz`、`001_GE.nii.gz` 等。此处 GE 是本地对 3 T MPRAGE 的文件代号。没有使用 011、012 或高场 T2。现有表格不能证明秋季班级自采影像的身份。
- 工作目录默认 `work/`，图表输出默认 `work/delivery/`。至少为本轮分折权重预留约 16 GB，另为缓存、两套源模型断点、预测和可视化预留空间。旧实验请完整保留，在另一个副本中复现。

```bash
export PYTHON=/absolute/path/to/train/bin/python
export REG_PYTHON=/absolute/path/to/registration/bin/python
export KCL_CACHE=/absolute/path/to/kcl-processed
export BUPT_INPUT=/absolute/path/to/paired-flat
export GPU0=0 GPU1=1
# If required, prepare the KCL T1 cache with the upstream program.
PYTHONPATH=src "$REG_PYTHON" -m kcl_mri.data.prepare --seq T1 --root /absolute/path/to/KCL --out "$KCL_CACHE" --jobs 4
```

## 完整复现

每行在仓库根目录执行，若只使用一张卡，设置 `GPU0=0 GPU1=0` 后顺序训练。命令按依赖顺序串行列出。本次在两张卡上把部分相互独立的预训练、预处理和训练重叠执行。

```bash
run=extensions/bupt-multisequence/code/run.sh
bash "$run" prepare
bash "$run" source
bash "$run" train
bash "$run" evaluate
bash "$run" audit
bash "$run" graphics
```

1. prepare 校验原始文件，按组内初配准和 bupt-r2 复核三例。低场辅助序列先逐层非局部均值去噪，再对齐至 MSSE。保留原坐标和校正后版本。微小层间位移按半体素范围判定首尾覆盖，超出前景的位置清零。辅助通道没有读取高场目标。
2. source 直接调用小组 trial.py。W 预热后训练 M，R3 独立训练。每两轮验证一次，首先看结构相似度，同分看 MAE。训练轮次和验证选择受硬件和软件实现影响。
3. train 在进入北邮训练前锁定代码、输入和初始化。主线 7 × 10 次，补充 R9 共 10 次。中断后重跑 train 时校验已完成的文件，只重做不完整的留出折。各折文件夹含 final.pth、config.json、history.json、train_snapshots.npz 和 done.json。固定第 40 轮，不依据测试成绩调整。
4. evaluate 先验证全部 80 份权重、分组、40 轮历史和 560 张训练快照。推断只读取 aux 中的低场数组。全部预测完毕才读取参考，按小组 FP64 算法计算，并逐像素复核。原始校验值、按人和逐层指标均保存在 results/tables。
5. audit 逐一重新构造模型输入，加载权重重放预测。额外将配准后的参考沿两个面内方向分别平移 ±1 或 ±2 毫米，比较公共区域上四个方向的平均效果，不按最佳位移更新模型或评分。
6. graphics 生成汇报图、逐人图、电子表格、浏览器、NIfTI、三页主实验、双路融合单页及 15 页和 16 页课堂合并稿。默认使用 Linux Noto Sans CJK、LibreOffice、上游 briefing.pptx。更换环境后先目视检查字体和图文位置。浏览器自动核对另需本机 Firefox 和 marionette_driver，脚本为 code/check_viewer.py。

## 只运行一次留出推断

`code/replay.py` 独立构建低场输入。既可用同一折的 D 和 R9 得到 H4，也可以只传入单个权重，加 --no-flip 复算该模型原始预测。以下示例以第 1 位为例，在仓库根目录执行。

```bash
ext=extensions/bupt-multisequence
"$PYTHON" "$ext/code/replay.py" --device cuda --input "$ext/work/aux/BUPT001.npz" \
  --weights "$ext/work/runs/loo/D/BUPT001/final.pth" "$ext/work/runs/loo/R9/BUPT001/final.pth" \
  --output "$ext/work/replayed_H4.npy" --expected "$ext/work/results/predictions/BUPT001/H4.npy"
```

输入为预处理后的低场 MSSE、FSE、FLAIR 及 z 层号。配置的序列必须已经对齐，按层、行、列排列，每层 256 × 256，前侧在上，强度归一到 [0, 1]。expected 仅用于生成完成后的校验。软件、卡型和卷积数值精度不同会导致少量偏差。不得混用不同留出对象的权重评价训练内人员。

## 文件范围

本目录用于合并的部分包含方案、代码、依赖清单、匿名数值记录和校验代码。工作目录、原始扫描、可浏览的逐人图、完整权重、真实课堂采集记录不随合并包发布。本地交付的文档、代码、表格和图像只用于课程实验，不代表临床诊断结论。
