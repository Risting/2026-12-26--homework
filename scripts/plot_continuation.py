"""Compare the six original histories to the A/D/T2 continuation runs.

Run with: python scripts/plot_continuation.py
The original CSV files are read-only. No network, checkpoints or test data are used.
"""

import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
OUT = ARTIFACTS / "continuation"
LABELS = {
    "W": "T1  共享预热",
    "A": "T1  重建损失",
    "B": "T1  加入对抗损失",
    "C": "T1  对抗与感知损失",
    "D": "T1  重建与结构损失",
    "T2": "T2  迁移微调",
}
EXTENDED = {"A", "D", "T2"}
INK, MUTED, GRID = "#122B43", "#51687C", "#DCE5EB"
BLUE, GREEN, ORANGE, SHADE = "#295EAD", "#007C73", "#BC5B12", "#FFF2DB"


def read_history(path):
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for item in csv.DictReader(stream):
            row = {"epoch": int(item["epoch"]), "loss": float(item["loss"])}
            if item["ssim"].strip().lower() not in ("", "nan", "none"):
                row.update({k: float(item[k]) for k in ("ssim", "mae", "psnr")})
            if row["epoch"] != len(rows) + 1 or not all(map(math.isfinite, row.values())):
                raise ValueError(f"Invalid epoch or numeric value in {path}: {row}")
            rows.append(row)
    if not any("ssim" in r for r in rows):
        raise ValueError(f"Missing validation data in {path}")
    return rows


def load_run(stage):
    original = read_history(ARTIFACTS / "runs" / stage / "history.csv")
    if stage not in EXTENDED:
        return original, original
    current = read_history(OUT / stage / "history.csv")
    if len(current) <= len(original):
        raise ValueError(f"{stage} continuation must include new training epochs")
    for a, b in zip(original, current):
        if a.keys() != b.keys() or not all(math.isclose(a[k], b[k], abs_tol=1e-6) for k in a):
            raise ValueError(f"{stage} changed original history at epoch {a['epoch']}")
    return original, current


def best(rows):
    # Same rule as training.train.select_best, without importing PyTorch.
    val = [r for r in rows if "ssim" in r]
    limit = max(r["ssim"] for r in val) - 0.001
    return min((r for r in val if r["ssim"] >= limit),
               key=lambda r: (r["mae"], -r["psnr"], r["epoch"]))


def plot_metric(ax, rows, boundary, key, color, selected):
    n = len(rows)
    x, y = zip(*[(r["epoch"], r[key]) for r in rows if key in r])
    if n > boundary:
        ax.axvspan(boundary + 0.5, n + 0.6, color=SHADE, linewidth=0, zorder=0)
        ax.axvline(boundary + 0.5, color=ORANGE, lw=1.1, ls=(0, (3, 3)), zorder=2)
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.7, color=GRID)
    ax.plot(x, y, lw=1.9, color=color, marker="o", markersize=3.3 if key == "ssim" else 2.2,
            markeredgewidth=0, solid_capstyle="round", zorder=3)
    if key == "ssim":
        ax.plot(selected["epoch"], selected["ssim"], "D", color=ORANGE,
                markeredgecolor="white", markeredgewidth=1.1, markersize=8.2, zorder=4)
    ax.set_xlim(0.5, n + 0.6)
    pad = max((max(y) - min(y)) * 0.17, 0.0008)
    ax.set_ylim(min(y) - pad, max(y) + pad)
    step = next(s for s in (2, 4, 5, 6, 8, 10, 12, 15, 20, 25, 40, 50, 100, 200)
                if s >= n / 6.5)
    ticks = [t for t in range(step, n, step) if t < n - 0.5 * step]
    ax.set_xticks([1, *[t for t in ticks if t > 1 + 0.45 * step], n])
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3, min_n_ticks=2))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f" if key == "ssim" else "%.2f"))
    ax.tick_params(axis="both", length=0, pad=5, labelcolor=MUTED, labelsize=9.5)
    for side, spine in ax.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color(GRID)


def main():
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans CN",
                             "SimHei", "WenQuanYi Zen Hei", "PingFang SC") if f in available), None)
    if font is None:
        raise RuntimeError("A Chinese font is required, for example Microsoft YaHei")
    plt.rcParams.update({"font.family": font, "axes.unicode_minus": False, "text.color": INK})
    runs = {stage: load_run(stage) for stage in LABELS}
    fig = plt.figure(figsize=(15.6, 12.8), facecolor="white")

    def text(x, y, message, size=11, color=INK, weight="normal", **kwargs):
        fig.text(x, y, message, fontsize=size, color=color, weight=weight,
                 va="center", **kwargs)

    def rule(y):
        fig.add_artist(Line2D([0.030, 0.971], [y, y], transform=fig.transFigure,
                              color=GRID, lw=0.9))

    text(.030, .962, "跨场强脑 MRI 生成模型的收敛检查", 23, weight="bold")
    text(.031, .924, "KCL  0.064 T 至 3 T     /     验证集 3 人等权平均     /     横轴为各阶段训练轮次", 11, MUTED)
    fig.add_artist(Rectangle((.692, .949), .021, .019, transform=fig.transFigure,
                             facecolor=SHADE, edgecolor=ORANGE, linewidth=.7))
    text(.720, .959, "续训区间", 10.5)
    fig.add_artist(Line2D([.819], [.959], transform=fig.transFigure, marker="D",
                          markersize=7, color=ORANGE, linestyle="None"))
    text(.830, .959, "验证集选中轮次", 10.5)
    text(.692, .924, "A、D、T2 继续训练，W、B、C 保持原样", 10.5, MUTED)
    rule(.901)
    text(.031, .877, "训练阶段", 12, weight="bold")
    text(.214, .877, "生成器训练总损失", 12, BLUE, "bold")
    text(.551, .877, "验证集 SSIM", 12, GREEN, "bold")
    text(.841, .877, "验证集选中结果", 12, weight="bold")
    for i, (stage, title) in enumerate(LABELS.items()):
        original, rows = runs[stage]
        ref, pick = best(original), best(rows)
        n, n0 = len(rows), len(original)
        mid = .798 - .127 * i
        if i:
            rule(mid + .062)
        text(.031, mid + .027, stage, 15, weight="bold")
        text(.031, mid + .002, title, 11)
        label = (f"原 {n0} 轮  +  续训 {n-n0} 轮" if n > n0 else f"原 {n0} 轮  ·  未续训")
        text(.031, mid - .024, label, 10, ORANGE if n > n0 else MUTED)
        for left, key, color in ((.214, "loss", BLUE), (.551, "ssim", GREEN)):
            axis = fig.add_axes([left, mid - .033, .256, .081])
            plot_metric(axis, rows, n0, key, color, pick)
        text(.841, mid + .026, f"第 {pick['epoch']} 轮", 11.4, weight="bold")
        text(.841, mid, f"SSIM   {pick['ssim']:.4f}", 11.5, GREEN, "bold")
        note = f"较原选中值  {pick['ssim']-ref['ssim']:+.4f}" if n > n0 else "保留原结果"
        text(.841, mid - .025, note, 10, MUTED)
    rule(.099)
    text(.031, .073, "读图说明", 11, weight="bold")
    text(.107, .073, "各图纵轴独立缩放。损失函数随分支变化，仅比较同一分支内的走势。虚线分隔原训练与续训，曲线连接实测值。", 10.5, MUTED)
    text(.031, .044, "选取规则", 11, weight="bold")
    text(.107, .044, "在距最高验证 SSIM 不超过 0.001 的轮次中，优先选 MAE 较低者，再比较 PSNR。训练损失下降本身不能证明泛化改善。", 10.5, MUTED)
    path = OUT / "收敛检查.png"
    fig.savefig(path, dpi=190, facecolor="white")
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
