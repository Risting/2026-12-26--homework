---
frameworks:
- Pytorch
tags:
- MRI
- U-Net
- image-to-image
---

# 64 mT 至 3 T 脑磁共振图像合成

基于 KCL 公开数据集 [OpenNeuro ds006557](https://openneuro.org/datasets/ds006557) 的配对轴位重建实验。共 23 人，按 16 人训练、3 人验证、4 人测试固定划分。T1 的四种训练目标共用 10 轮初始化，各自训练 100 轮。T2 从 T1 像素重建的第 20 轮初始化，独立微调 100 轮。

## 权重选择与评价

T1 结构相似性优先时选第 92 轮结构约束模型，像素误差优先时选第 100 轮像素重建模型。T2 选第 90 轮。每两轮验证一次，验证 SSIM 距最高值不超过 0.001 时优先较低 MAE。表中数值是同一批 4 名测试者的等权均值。重复使用过这批测试受试者，结果仅描述此公开队列。

| 模型 | 选择 | 轮次 | SSIM | PSNR（dB） | MAE | 权重 |
|---|---|---:|---:|---:|---:|---|
| T1 像素重建 | 验证选定、末轮 | 100 | 0.51085 | 19.21 | 0.07471 | `weights/t1-l1-e100.pth` |
| T1 条件对抗 | 验证选定 | 14 | 0.38100 | 17.60 | 0.09454 | `weights/t1-conditional-gan-e014.pth` |
| T1 条件对抗 | 末轮 | 100 | 0.34080 | 17.08 | 0.09988 | `weights/t1-conditional-gan-e100.pth` |
| T1 感知约束 | 验证选定 | 14 | 0.37598 | 17.35 | 0.09613 | `weights/t1-perceptual-gan-e014.pth` |
| T1 感知约束 | 末轮 | 100 | 0.33105 | 16.96 | 0.10115 | `weights/t1-perceptual-gan-e100.pth` |
| T1 结构约束 | 验证选定 | 92 | 0.52602 | 19.07 | 0.07629 | `weights/t1-structural-e092.pth` |
| T1 结构约束 | 末轮 | 100 | 0.52499 | 19.04 | 0.07658 | `weights/t1-structural-e100.pth` |
| T2 迁移微调 | 验证选定 | 90 | 0.38899 | 16.10 | 0.10319 | `weights/t2-transfer-e090.pth` |
| T2 迁移微调 | 末轮 | 100 | 0.38897 | 16.09 | 0.10301 | `weights/t2-transfer-e100.pth` |

## 加载和使用

每份文件是单通道 U-Net 生成器权重与轮次、方法、验证指标。使用 PyTorch 2.7.1 的 `torch.load(path, map_location="cpu", weights_only=True)` 读取，取返回值的 `model` 字段，按配套源码 `kcl_mri.models.UNet` 严格载入。生成器有 54,408,385 个参数，推断不使用判别器或 VGG16。

下载后，在模型目录运行 `sha256sum -c SHA256SUMS` 核对文件。进入实验代码仓库，激活配套环境，设置低场轴位 NIfTI 路径 `LOW_FILE` 和模型目录绝对路径 `MODEL_DIR`，运行下列命令。

```bash
PYTHONPATH=src python -m kcl_mri.infer --low "$LOW_FILE" --checkpoint "$MODEL_DIR/weights/t1-structural-e092.pth" --out prediction.npz
```

输出为形状为层数 × 256 × 256 的归一化二维图像及空间映射，保留低场采样层位。训练和推断均包含低场前景提取、去噪及强度标准化。输出没有经过病变保真度、其他设备或 0.2 T 数据验证，仅用于教学与研究，不用于诊断。
