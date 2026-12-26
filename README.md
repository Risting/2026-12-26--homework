# 超低场至高场脑磁共振图像合成

本实验基于 KCL 的 23 名健康成人配对影像，比较四种损失函数对 **64 mT 至 3 T** 脑 MRI 重建的影响。固定受试者划分和单通道 U-Net，四种 T1 方法分别训练 100 轮，另对 T2 影像微调 100 轮。

**[完整实验说明](docs/实验说明.md)** · [学术报告](artifacts/epoch100/submission/KCL-MRI-report-100epochs.pdf) · [汇报文稿](artifacts/epoch100/submission/KCL-MRI-slides-100epochs.pptx) · [训练与验证曲线](artifacts/epoch100/results/figures/loss100.png) · [复现指南](RUN100.md)

## 主要结果

在 4 名测试受试者上，结构约束模型均取得最高结构相似性，像素重建模型均取得最低平均绝对误差。对抗损失与感知约束产生更明显的颗粒状纹理，未带来更高的配对重建指标。表中轮次仅依验证集选定，测试指标按受试者等权平均。

| 序列与方法 | 选定轮次 | SSIM ↑ | PSNR ↑（dB） | MAE ↓ |
|---|---:|---:|---:|---:|
| T1 低场插值 | — | 0.3661 | 14.85 | 0.13829 |
| T1 像素重建 | 100 | 0.5108 | **19.21** | **0.07471** |
| T1 条件对抗 | 14 | 0.3810 | 17.60 | 0.09454 |
| T1 感知约束 | 14 | 0.3760 | 17.35 | 0.09613 |
| T1 结构约束 | 92 | **0.5260** | 19.07 | 0.07629 |
| T2 低场插值 | — | 0.2713 | 12.05 | 0.19570 |
| T2 迁移微调 | 90 | 0.3890 | 16.10 | 0.10319 |

![T1 的全部测试者、合成结果与统一色标的绝对误差](artifacts/epoch100/results/figures/T1_comparison.png)

每行对应一名测试受试者，展示有效轴位序列的中间层。数值来自该受试者全部有效层。左侧按结构相似性比较，右侧按平均绝对误差比较。绿色粗体为逐人最优值。

## 实验记录

| 内容 | 入口 |
|---|---|
| 队列与质控 | [固定划分](splits/kcl_v1.json) · [扫描清单](artifacts/manifests/scans.json) · [T1](artifacts/qc/T1/summary.csv) · [T2](artifacts/qc/T2/summary.csv) |
| 方法与实现 | [预处理](src/kcl_mri/data/prepare.py) · [网络](src/kcl_mri/models/__init__.py) · [损失](src/kcl_mri/training/losses.py) · [评估](src/kcl_mri/metrics.py) |
| 初始阶段 | [初始报告](artifacts/submission/KCL-MRI-report.pdf) · [初始汇报](artifacts/submission/KCL-MRI-slides.pptx) · [初始训练日志](artifacts/runs/) · [初始指标](artifacts/results/summary.csv) |
| 中期续训 | [阶段汇总](artifacts/continuation/summary.csv) · [续训日志](artifacts/continuation/run.log) |
| 100 轮训练 | [逐轮记录及配置](artifacts/epoch100/) · [续训日志](artifacts/epoch100/run.log) · [收敛统计](artifacts/epoch100/results/convergence.csv) |
| 选模和测试 | [冻结清单](artifacts/epoch100/results/freeze.json) · [逐人指标](artifacts/epoch100/results/subjects.csv) · [选定轮次与第 100 轮](artifacts/epoch100/results/summary.csv) |
| 复现资源 | [环境锁定](env/requirements-linux-cu126.txt) · [单元测试](tests/test_pipeline.py) · [匿名报告生成](report100/) · [汇报生成](slides100/) |

## 下载权重与独立推断

权重托管在[魔搭公开数据集](https://www.modelscope.cn/datasets/taiyigong3333/yixueyingxiang-benke/files)。目录 `KCL-MRI/` 包含 9 份生成器权重、[校验表](docs/models/SHA256SUMS)及[选择记录](docs/models/checkpoints.json)。五种方法对应十项评价，像素重建模型的两个轮次相同。主模型文件为 `weights/t1-structural-e092.pth`。

在仓库根目录运行以下命令，仅需标准库即可复算表格或下载并校验单份模型。传入 `--all` 可一次核验全部权重。

```bash
python scripts/check100.py
python scripts/download_weights.py
```

安装训练依赖后，令环境变量 `LOW_FILE` 指向一份低场轴位 T1 NIfTI 文件。输出为归一化二维切片及其空间映射。

```bash
PYTHONPATH=src python -m kcl_mri.infer --low "$LOW_FILE" \
  --checkpoint artifacts/downloads/weights/t1-structural-e092.pth --out prediction.npz
```

## 复现路径

- **核对已发布结果**。使用 `python scripts/inspect_results.py`、`python scripts/check_continuation.py` 和 `python scripts/check100.py` 分别检查初始、中期和最终结果。绘图命令见[复现指南](RUN100.md)。
- **重新训练**。按[扫描清单](artifacts/manifests/scans.json)准备数据，将 KCL 与本仓库放在同一级目录，保留配套 JSON。Linux 下运行 `bash scripts/reproduce100.sh`。检测到已发布记录时，脚本会为新训练创建独立目录。需要 NVIDIA GPU 和 uv。
- **实验边界**。同一组 4 名测试者在多个阶段接受评估。样本量有限，结果不支持 0.2 T、病变保真度或诊断性能的外推。仓库不含原始 NIfTI、完整三维预测、优化器状态或个人提交历史。

## 数据来源

[Váša 等，Imaging Neuroscience，2025](https://doi.org/10.1162/IMAG.a.930)。配对扫描取自 [OpenNeuro ds006557 v1.0.2](https://openneuro.org/datasets/ds006557/versions/1.0.2) 的同日子集。原数据集采用 [CC0](https://github.com/OpenNeuroDatasets/ds006557/blob/main/dataset_description.json)，划分和复核日志沿用公开数据集的研究编号。正文对测试受试者按固定顺序编号。
