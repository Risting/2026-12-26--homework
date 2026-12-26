# 原始数值记录与字段说明

这里有 24 份 CSV，共 7,048 行数据，另含 2 份配置 JSON。它们覆盖正式实验中的逐轮训练、逐人评估、配准与误差诊断。不同表存在同一次实验的不同汇总层级，行数不能当作样本量。用 [verify.py](../verify.py) 可从这些记录重算 11 张发布表的 206 行，精度按发布表的小数位核对。

## 如何定位一条结果

打开 [test.csv](test.csv)，用同一个 `case` 比较 `C3`、`S3` 和 `selected` 三行。每行的 `vs_S3_*` 等于该方案减去同一个人的 S3。四人等权平均得到 [测试表](../tables/test.csv)。例如 T04 的融合 SSIM 降低 0.0061、PSNR 提高 0.25 dB。可在 [failures.csv](failures.csv) 找到该例最大层面误差。均值不能说明每个人都获益。

`case` 为本次导出时随机打乱的代号，V、T、B、E 分别标记 KCL 验证、KCL 测试、北邮留一和 Leiden 外部评估。同次导出内可连接表格，跨次导出不保证相同。公开文件不含代号到源数据的对应关系。小样本记录可能因数值特征而关联，请勿尝试还原身份。

| 文件 | 记录含义 |
|---|---|
| [config.json](config.json)、[checkpoints.csv](checkpoints.csv) | 14 次基线与 8 次扩展训练的参数、实际轮数和选中轮次。group 1、2 是两套运行环境，重名模型要同时看组号。 |
| [epochs.csv](epochs.csv)、[validation_epochs.csv](validation_epochs.csv) | 1,684 行训练曲线、2,166 行按人验证记录。未评价的轮次留空。不同损失的绝对值不能直接比较。 |
| [coarse_losses.csv](coarse_losses.csv)、[transfer_losses.csv](transfer_losses.csv) | 四个折外粗模型和一个全训练集粗模型各 56 轮。北邮 10 折各有从头训练和微调两组，各 40 轮。 |
| [selection.json](selection.json)、[validation.csv](validation.csv) | 固定候选、验证选择、融合权重、种子和采样步数。18 个验证候选各 3 人。 |
| [sampling.csv](sampling.csv)、[timing.csv](timing.csv) | 39 个采样配置的 117 条记录和 4 个参照的 12 条记录。每层耗时等于总毫秒数除以 107 层。nfe 是每层网络调用数。 |
| [pyramid.csv](pyramid.csv) | 逐尺度条件。predicted 是实际生成输入，oracle 使用前一级真值，仅作误差累积诊断。 |
| [test.csv](test.csv)、[failures.csv](failures.csv) | 16 个方案 × 4 人。最差层按融合 MAE 选取，索引从 0 开始，指向有效切片序列。 |
| [transfer.csv](transfer.csv) | 每人各留出一次。zero 表示直接迁移，scratch 表示从头训练，adapt 表示微调，diff 为 adapt 减去 scratch。 |
| [geometry_initial.csv](geometry_initial.csv)、[geometry.csv](geometry.csv)、[edges.csv](edges.csv) | 北邮首次配准、复核后的配准和五个方向或层面的边缘检查。互信息与位移及翻转对照之差用于检查配准。 |
| [external.csv](external.csv)、[external_delta.csv](external_delta.csv) | 11 人 × 三种输入或方法 × 两种掩膜，附配对差值。 |
| [displacement.csv](displacement.csv)、[perturbations.csv](perturbations.csv) | 验证集上的半像素扰动与其他平移、混合对照。 |
| [bands.csv](bands.csv)、[anatomy.csv](anatomy.csv) | 本人相关系数减去另外两人的均值，按频段和偏移拆分。另表报告边缘、内部、梯度及层间变化。 |
| [disagreement.csv](disagreement.csv) | 按代理信号选出最高 10% 体素，检查其命中实际高误差区的比例。lift 相对随机选择，不代表置信概率。 |
| [drift1.csv](drift1.csv)、[drift2.csv](drift2.csv) | 验证推理回放。native 表示与训练所用的 PyTorch 版本一致。指标为相对已保存输出的变化。 |

## 方法代号

- W 为短程 L1 检查，A 为全图 L1，D 为全图 L1 加结构约束。M 在掩膜内计算重建损失并保留结构约束。L、F 增加滤波或梯度约束，详见 [models.py](../code/models.py)。
- C3 与 S3 共享三通道 U-Net 结构，C3 重复中心层，S3 用真实邻层，缺层处重复中心层。R、R3 是单层与三层残差网络，N 为轻量恢复网络。
- reg、flow 从低场出发，resreg、resflow 从折外粗图出发。ddim 为条件扩散模型，采样时可比较 DDIM 和 DDPM。bridge 为布朗桥。pyr_ind、pyr_ar 分别为独立与自回归多尺度流。
- selected 为验证选定的等权图像融合。先平均图像，再算指标，不能直接平均两个模型的 SSIM。

[数据源和文件指纹](../data/) · [完整方法和结果](../REPORT.md) · [从头训练](../REPRODUCE.md)
