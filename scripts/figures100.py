"""Render the 100-epoch study figures offline from the five CSVs and panels.npz."""

import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image, ImageDraw, ImageFont


BASE = Path(__file__).resolve().parents[1] / "artifacts" / "epoch100"
RESULTS = BASE / "results"
OUT = RESULTS / "figures"
METHODS = {"A": "L1 重建", "B": "条件对抗", "C": "感知约束", "D": "结构约束",
           "T2": "迁移微调"}
INK, SECONDARY, RULE = "#102C44", "#496276", "#D4E0E8"
TEAL, BLUE, PURPLE, MARK = "#00796D", "#215AAA", "#6B51A1", "#BB5108"


def fonts():
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans CN",
                               "SimHei", "WenQuanYi Zen Hei", "PingFang SC") if f in available), None)
    if family is None:
        raise RuntimeError("Install a Chinese font such as Microsoft YaHei")
    plt.rcParams.update({"font.family": family, "axes.unicode_minus": False,
                         "text.color": INK, "figure.facecolor": "white"})
    return {weight: font_manager.findfont(font_manager.FontProperties(family=family, weight=weight))
            for weight in ("normal", "bold")}


def panels(path):
    keys = ["x_T1", "y_T1", "mask_T1", "x_T2", "y_T2", "mask_T2", *METHODS]
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: np.asarray(data[k], dtype=np.float32) for k in keys}
    for key, a in arrays.items():
        if a.shape != (4, 256, 256) or not np.isfinite(a).all():
            raise ValueError(f"{key} requires four finite 256×256 slices")
        if key.startswith("mask_"):
            arrays[key] = a > 0
            if not arrays[key].any(axis=(1, 2)).all():
                raise ValueError(f"Empty foreground in {key}")
        elif a.min() < -1e-5 or a.max() > 1.00001:
            raise ValueError(f"{key} must already be normalized to [0,1]")
    return arrays


def common_crop(images, seq):
    """One square over all four foreground unions, including true image boundaries."""
    foreground = (images["mask_" + seq] | (images["x_" + seq] > .02)
                  | (images["y_" + seq] > .02)).any(axis=0)
    yy, xx = np.where(foreground)
    edge = min(256, int(max(np.ptp(xx), np.ptp(yy))) + 1 + 12)

    def bounds(coords):
        start = int(np.clip((coords.min() + coords.max() + 1 - edge) // 2, 0, 256 - edge))
        return slice(start, start + edge)
    return bounds(yy), bounds(xx)


def grid(images, font_paths, seq, error=False):
    """Pillow raster layout. Both T1 figures use the same crop and subject order."""
    models = ["A", "B", "C", "D"] if seq == "T1" else ["T2"]
    keys = ["x_" + seq, *models]
    labels = ["0.064 T 低场", *(METHODS[k] for k in models)]
    if not error:
        keys.append("y_" + seq)
        labels.append("3 T 参照")
    crop = common_crop(images, seq)
    n = len(keys)
    size = 458 if seq == "T2" else 390
    left, right, top, gap = 179, 42, 236, 10
    end = left + n * (size + gap) - gap
    width = end + right + (190 if error else 0)
    bottom = top + 4 * (size + gap) - gap
    canvas = Image.new("RGB", (width, bottom + 42), "white")
    draw = ImageDraw.Draw(canvas)
    font_cache = {}

    def text(x, y, message, pts, color=INK, bold=False, anchor="lm"):
        key = (pts, bold)
        if key not in font_cache:
            font_cache[key] = ImageFont.truetype(font_paths["bold" if bold else "normal"], pts)
        draw.text((x, y), message, font=font_cache[key], fill=color, anchor=anchor)

    title = "T1 加权影像的绝对误差" if error else f"{seq} 加权影像的跨场强重建"
    text(40, 57, title, 51, bold=True)
    subtitle = ("4 名测试受试者的中间轴位层    /    前景内与 3 T 参照的绝对差值"
                if error else "4 名测试受试者的中间轴位层    /    统一灰度范围 0 至 1")
    text(43, 122, subtitle, 31, SECONDARY)
    draw.line((41, 162, width - right, 162), fill=RULE, width=3)
    for j, label in enumerate(labels):
        text(left + j * (size + gap) + size // 2, 199, label, 34, bold=True, anchor="mm")
    ramp = plt.get_cmap("inferno")
    scale = .40
    for i in range(4):
        y = top + i * (size + gap)
        text(88, y + size // 2, f"受试者 {i+1}", 31, SECONDARY, bold=True, anchor="mm")
        for j, key in enumerate(keys):
            a = images[key][i][crop]
            if error:
                abs_err = np.abs(a - images["y_" + seq][i][crop])
                rgb = ramp(np.clip(abs_err / scale, 0, 1), bytes=True)[..., :3].copy()
                rgb[~images["mask_" + seq][i][crop]] = 0
                tile = Image.fromarray(rgb)
            else:
                tile = Image.fromarray(np.rint(a.clip(0, 1) * 255).astype(np.uint8)).convert("RGB")
            canvas.paste(tile.resize((size, size), Image.Resampling.BILINEAR),
                         (left + j * (size + gap), y))
    if error:
        bar_x, bar_width = end + 38, 39
        bar_top, bar_bottom = top + 32, bottom - 32
        values = np.linspace(1, 0, bar_bottom - bar_top)
        pixels = np.repeat(ramp(values, bytes=True)[:, None, :3], bar_width, axis=1)
        canvas.paste(Image.fromarray(pixels), (bar_x, bar_top))
        text(bar_x + 67, 199, "绝对误差", 30, SECONDARY, bold=True, anchor="mm")
        for index in range(9):
            value = index * scale / 8
            pos = round(bar_bottom - value / scale * (bar_bottom - bar_top))
            draw.line((bar_x + bar_width, pos, bar_x + bar_width + 10, pos), fill=SECONDARY, width=2)
            text(bar_x + bar_width + 17, pos, ("≥" if index == 8 else "") + f"{value:.2f}", 29)
    target = OUT / (f"{seq}_error.png" if error else f"{seq}_grid.png")
    canvas.save(target, dpi=(200, 200))
    print(target, canvas.size)


def history(stage):
    path = BASE / stage / "history.csv"
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for item in csv.DictReader(f):
            row = dict(epoch=int(item["epoch"]), loss=float(item["loss"]))
            if item["ssim"].strip().lower() not in ("", "nan", "none"):
                row.update({k: float(item[k]) for k in ("ssim", "mae", "psnr")})
            if not all(map(math.isfinite, row.values())):
                raise ValueError(f"Nonfinite data in {path}")
            rows.append(row)
    if [r["epoch"] for r in rows] != list(range(1, 101)):
        raise ValueError(f"Expected 100 complete epochs in {path}")
    val = [r for r in rows if "ssim" in r]
    if not val:
        raise ValueError(f"No validation epochs in {path}")
    limit = max(r["ssim"] for r in val) - .001
    pick = min((r for r in val if r["ssim"] >= limit),
               key=lambda r: (r["mae"], -r["psnr"], r["epoch"]))
    return rows, pick


def line_plot(ax, rows, chosen, key, color):
    x, y = zip(*[(r["epoch"], r[key]) for r in rows if key in r])
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=.7, color=RULE)
    ax.axvline(chosen["epoch"], lw=1.0, color=MARK, ls=(0, (3, 3)), zorder=1)
    ax.plot(x, y, lw=1.6, color=color, marker="o" if key != "loss" else None,
            markersize=2.5, markeredgewidth=0, solid_capstyle="round", zorder=2)
    ax.plot(chosen["epoch"], chosen[key], "D", markersize=7.2, color=MARK,
            markeredgecolor="white", markeredgewidth=1., zorder=3)
    ax.set_xlim(-1, 102)
    ax.set_xticks([1, 20, 40, 60, 80, 100])
    margin = max(.13 * (max(y) - min(y)), .0004)
    ax.set_ylim(min(y) - margin, max(y) + margin)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4, min_n_ticks=3))
    digits = 2 if key == "loss" else 4 if max(y) - min(y) < .006 else 3
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter(f"%.{digits}f"))
    ax.tick_params(axis="both", length=0, pad=4.8, labelcolor=SECONDARY, labelsize=9.6)
    for name, spine in ax.spines.items():
        spine.set_visible(name == "bottom")
        spine.set_color(RULE)


def convergence(records):
    fig = plt.figure(figsize=(16, 11.5))

    def text(x, y, label, size=11, color=INK, weight="normal"):
        fig.text(x, y, label, fontsize=size, color=color, weight=weight, va="center")

    def rule(y):
        fig.add_artist(Line2D([.028, .973], [y, y], transform=fig.transFigure,
                              color=RULE, lw=.85))

    text(.028, .958, "跨场强脑 MRI 重建的训练与验证曲线", 22, weight="bold")
    text(.029, .918, "每种方法训练 100 轮    /    验证集 3 人等权平均    /    横轴为训练轮次", 11, SECONDARY)
    fig.add_artist(Line2D([.789], [.958], transform=fig.transFigure,
                          marker="D", markersize=7.5, color=MARK, ls="None"))
    text(.802, .958, "验证集选定的最佳轮次", 11.5)
    rule(.897)
    cols = [(.218, "loss", "生成器训练总损失", BLUE),
            (.487, "ssim", "验证集结构相似性  SSIM", TEAL),
            (.754, "mae", "验证集平均绝对误差  MAE", PURPLE)]
    text(.029, .870, "序列与方法", 12, weight="bold")
    for left, _, header, color in cols:
        text(left, .870, header, 12, color, "bold")
    for i, (stage, label) in enumerate(METHODS.items()):
        rows, pick = records[stage]
        mid = .776 - .151 * i
        if i:
            rule(mid + .073)
        seq = "T2" if stage == "T2" else "T1"
        text(.029, mid + .039, f"{seq}  {label}", 12.1, weight="bold")
        text(.029, mid + .012, f"最佳轮次   {pick['epoch']}", 10.8, MARK)
        text(.029, mid - .014, f"SSIM   {pick['ssim']:.4f}", 10.5, TEAL)
        text(.029, mid - .039, f"MAE    {pick['mae']:.4f}", 10.5, PURPLE)
        for left, key, _, color in cols:
            line_plot(fig.add_axes([left, mid - .044, .216, .102]), rows, pick, key, color)
    rule(.089)
    text(.029, .063, "各图纵轴独立缩放。各方法的损失项不同，训练总损失仅用于观察同一方法的变化。", 10.6, SECONDARY)
    text(.029, .035, "最佳轮次按验证集选取。在距最高 SSIM 不超过 0.001 的轮次中优先选 MAE 较低者，再比较峰值信噪比。", 10.6, SECONDARY)
    target = OUT / "loss100.png"
    fig.savefig(target, dpi=195)
    plt.close(fig)
    print(target)


def main():
    font_paths = fonts()
    images = panels(RESULTS / "panels.npz")
    records = {stage: history(stage) for stage in METHODS}
    OUT.mkdir(parents=True, exist_ok=True)
    grid(images, font_paths, "T1")
    grid(images, font_paths, "T2")
    grid(images, font_paths, "T1", error=True)
    convergence(records)


if __name__ == "__main__":
    main()
