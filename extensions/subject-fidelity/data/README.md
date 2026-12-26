# 原始输入与完整性校验

[files.csv](files.csv) 给出本次读取的 88 个文件的下载地址、压缩字节数和 SHA-256。校验值来自实验实际使用的文件。[汇报](../slides/briefing.pdf)仅以 KCL 的去标识二维切片、模型输出及误差图作教学示例。仓库不托管原始扫描体积、整套预测、检查点或自采资料。原始数值结果见 [raw](../raw/)。

| 来源 | 使用范围 | 文件数和版本边界 |
|---|---|---|
| [OpenNeuro ds006557](https://openneuro.org/datasets/ds006557) | KCL 23 对 HFC 轴位与 GE MPRAGE。沿用[原始划分](../../../splits/kcl_v1.json)。 | 46 份 NIfTI。[元数据](https://github.com/OpenNeuroDatasets/ds006557/blob/main/dataset_description.json)标示 CC0。使用 S3 公开对象，不假定其始终等于某历史快照。 |
| [北邮 PairedMRIData](https://github.com/AI4DMR/PairedMRIData/tree/5d17c8112d08837dd93f9c81df8ad1826e5024e6) | 10 对 0.2 T MSSE 和 3 T 非 ND MPRAGE。 | 20 份 NIfTI。链接固定到同一提交，低场取 Git 文件，高场取 LFS 对象。未核实有权另行托管原始文件。 |
| [Leiden 衍生数据](https://huggingface.co/datasets/lipeirong/MRI-PairedField/tree/main/data/zenodo_20281403) | LUMC 的 11 对 T1W，排除合集中的 KCL。 | 22 份 NIfTI。此处是[已经处理的图像](https://github.com/PeirongLiL/MRI-PairedField/blob/main/docs/PROCESSING.md)，输入使用过配对高场掩膜。 |

请先阅读各来源的条款和引用要求。需要数据时，从扩展目录下的 `code/` 运行以下命令。单独下载时把 all 替换为 KCL、BUPT 或 Leiden。下载器只依赖 Python 标准库和 curl，已有文件也会检查。未满足来源许可时不要下载。

```bash
python3 sources.py fetch all
python3 sources.py verify all
```

使用可信的 Hugging Face 镜像时，可将环境变量 `MRI_HF_MIRROR` 设为该镜像的 HTTPS 根地址。镜像不可用或内容不符时回到官方源。KCL 与北邮直接从原始对象或固定提交获取。若上游内容变化，校验会报错，请查找相同版本，勿用新哈希掩盖输入变化。该检查只确认文件与实验一致，不证明历史快照或配准准确性。

[完整复现说明](../REPRODUCE.md)列出了原论文与训练、验证、审计步骤。
