"""Build the course report from measured QC, training and held-out evaluations.

Run from code/ using Python 3.10+ and a full XeLaTeX installation. This program
uses no training environment and does not invoke training or inference.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
from statistics import mean, stdev, median
import subprocess

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ART = BASE / "artifacts"
TEMPLATE = HERE / "report.tex.in"
PDFNAME = "KCL-MRI-report.pdf"
NAMES = {"I": "低场插值", "A": "A　重建", "B": "B　对抗", "C": "C　感知", "D": "D　结构", "T2": "T2 微调"}
METRICS = ("psnr", "ssim", "mae")
DIMS = {
    "cover_fig": 58,
    "qc_fig": 31,
    "pre_fig": 36,
    "curves": 60,
    "person_plot": 51,
    "mosaic": 125,
    "mosaic2": 115,
    "failure": 47,
    "t2_fig": 56,
}
MAIN = "ABCD"


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def read_csv(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def escape(t):
    return re.sub(r"[&%$#_{}]", lambda m: "\\" + m.group(0), str(t))


def line(*a):
    return " & ".join(str(i) for i in a) + r"\\"


def fig(path, key, *, override=None):
    check(path.is_file(), f"Missing figure {path}")
    return r"\fig{" + path.resolve().as_posix() + "}{" + str(override or DIMS[key]) + "mm}"


def tex_summary(fields):
    def render_title(h):
        if h not in fields:
            raise KeyError(f"Missing report field {h}")
        return str(fields[h])

    return re.sub(r"<<(\w+)>>", lambda m: render_title(m[1]), TEMPLATE.read_text(encoding="utf-8"))


def norm_qc(qc):
    return {s: {r["subject"]: r for r in read_csv(qc / s / "summary.csv")} for s in ("T1", "T2")}


def static_fields():
    return {
        "registration": (
            r"先将 NIfTI 的方向统一为 RAS，按两幅体数据的几何中心初始化。以 3\,T 为固定图像，"
            r"估计三个旋转和三个位移。对不同对比度的图像，灰度值相等并非正确配准的必要条件，因此用互信息衡量对应关系。"
            r"先粗后细，分别选取 3 万和 6 万个采样位置，采用 Powell 法优化 32 级灰度的联合直方图互信息。"
            "\n\n"
            r"最终网格由低场图像决定，中心取低场前景质心的面内坐标，像素间距为 1\,mm，保留实际采得的轴位层中心。"
            r"通过变换找到对应的 3\,T 位置。灰度值采用线性插值，二值掩膜采用最近邻插值。"
        ),
        "denoise": (
            r"先按体数据第 1 和第 99.9 百分位截断并缩放强度，只对低场轴位切片进行非局部均值滤波。"
            r"滤波比较 $3\times3$ 邻域，搜索半径为 3 个像素，强度参数为 0.035。"
            r"随后对平滑体数据取第 98 百分位的 22\% 为阈值，保留最大连通分量，再逐层闭运算并填孔。"
            r"该方法得到的是头部前景，仍可能保留头皮与颅骨，不能视为精确的脑组织分割。"
        ),
        "normalization": (
            r"如果把每张切片的灰度单独拉伸，组织比例较低的边缘层可能显得异常明亮。"
            r"将每侧三维图像的前景视为一个整体，分别计算 Z 分数，截断后映射到 $[0,1]$。"
        ),
        "shield": (
            r"低场预处理只用自身的像素、体素间距和前景掩膜。低场前景占比至少为 6\% 的层才进入样本集，"
            r"其余层不用于训练或测试。3\,T 的作用是提供监督图像和评价所需的视野信息。"
            r"裁剪中心、保留层号和输入强度均不依赖配对的 3\,T 图像。"
        ),
        "augment": (
            r"按切片随机旋转 $\pm5^\circ$、水平和垂直平移各 $\pm4$ 像素、缩放至 0.97 至 1.03 倍。"
            r"输入、目标及掩膜共用同一几何变换。掩膜使用最近邻插值，验证与测试关闭随机增强。"
        ),
    }


def registration_plot(scores):
    """Draw paired aggregate distributions without including scan identifiers."""
    from statistics import quantiles

    out = [
        r"\par\noindent\makebox[\linewidth][c]{\begin{tikzpicture}[x=1mm,y=1mm,font=\sffamily\footnotesize]"
    ]
    for i, seq in enumerate(("T1", "T2")):
        for j, metric in enumerate(("mi_initial", "mi_final")):
            values = [float(r[metric]) for r in scores[seq].values()]
            q1, md, q3 = quantiles(values, n=4, method="inclusive")
            left, mid, right = [36 + 145 * v for v in (q1, md, q3)]
            low, high = [36 + 145 * v for v in (min(values), max(values))]
            y = 28 - 13 * i - 6 * j
            color = "teal" if j else "muted"
            subtitle = "配准后" if j else "配准前"
            out.extend(
                [
                    rf"\node[text={color},anchor=east] at (32,{y}) {{{seq}\enspace {subtitle}}};",
                    rf"\draw[{color},thick] ({low},{y}) -- ({high},{y});",
                    rf"\draw[{color},fill=paper,thick] ({left},{y-1.7}) rectangle ({right},{y+1.7});",
                    rf"\draw[{color},very thick] ({mid},{y-1.7}) -- ({mid},{y+1.7});",
                ]
            )
            for x in (low, high):
                out.append(rf"\draw[{color},thick] ({x},{y-1.0}) -- ({x},{y+1.0});")
    for n in range(1, 9):
        x = 36 + 14.5 * n
        out.append(rf"\node[text=muted] at ({x},2) {{{n/10:.1f}}};")
    out.append(r"\end{tikzpicture}}\par")
    return "\n".join(out)


def qc_fields(split):
    qc = ART / "qc"
    scores = norm_qc(qc)
    subjects = [s for subset in ("train", "val", "test") for s in split[subset]]
    check(len(subjects) == len(set(subjects)) == 23, "Subject overlap or missing participant")
    check(all(set(t) == set(subjects) for t in scores.values()), "Incomplete QC report")
    rows = []
    for title, ids, use in [
        ("训练集", split["train"], "更新模型参数"),
        ("验证集", split["val"], "选择轮次与权重"),
        ("测试集", split["test"], "冻结方案后评估"),
        ("合计", subjects, "两序列共享划分"),
    ]:
        rows.append(
            line(
                title, len(ids), *[sum(int(scores[q][s]["slices"]) for s in ids) for q in ("T1", "T2")], use
            )
        )
    available = [s for s in sorted(split["train"]) if (qc / "T1" / (s + "_stages.png")).is_file()]
    check(available, "Missing preprocessing illustration")
    sid = available[0]
    stat = list(scores["T1"].values())
    m0, m1, dice, cover = [
        median(float(r[k]) for r in stat) for k in ("mi_initial", "mi_final", "foreground_dice", "coverage")
    ]
    changed = sum(float(r["mi_initial"]) < float(r["mi_final"]) for r in stat)
    flagged = sum(r["status"] != "ok" for group in scores.values() for r in group.values())
    t2dice = median(float(r["foreground_dice"]) for r in scores["T2"].values())
    review = (
        r"初次估计的旋转向量长度若超过 $25^\circ$，就重新初始化，将三项旋转分量各限制在 "
        r"$\pm 20^\circ$，平移分量各限制在 $\pm40$\,mm。"
    )
    if all((ART / "qc_v1" / seq / "summary.csv").is_file() for seq in scores):
        v1 = norm_qc(ART / "qc_v1")
        flags = [(seq, s) for seq in v1 for s in sorted(v1[seq]) if v1[seq][s]["status"] == "review"]
        if flags:
            before = median(float(v1[q][s]["foreground_dice"]) for q, s in flags)
            after = median(float(scores[q][s]["foreground_dice"]) for q, s in flags)
            review += (
                f"首轮检查标出 {len(flags)} 对，重新估计后这部分数据的前景 Dice 中位数由"
                f" {before:.3f} 变为 {after:.3f}。"
            )
    return {
        "qc_fig": registration_plot(scores),
        "qc_cap": (
            "两种序列的配准前后互信息分布，每种序列包含 23 对影像。箱体表示四分位区间，"
            "箱内竖线表示中位数，横线两端表示最小值和最大值。"
        ),
        "qc_summary": (
            review + "\n\n"
            f"在相同精细尺度上，T1 配准前后互信息中位数由 {m0:.3f} 变为 {m1:.3f}，"
            f"23 对中有 {changed} 对上升。配准后 T1 和 T2 的前景 Dice 中位数分别为 {dice:.3f}、{t2dice:.3f}。"
            rf"T1 低场前景落在 3\,T 视野内的比例中位数为 {cover:.1%}。"
            + (f"最终仍有 {flagged} 对需复核。" if flagged else "")
            + "头部外轮廓重合不能保证脑室等内部结构完全对齐，仍需结合叠加图判断。"
        ).replace("%", r"\%"),
        "pre_fig": fig(qc / "T1" / (sid + "_stages.png"), "pre_fig"),
        "pre_cap": (
            "训练集 T1 影像的处理步骤。"
            r"从左至右为低场原图、去噪结果、头部前景、归一化的低场输入和对应的 3\,T 参考。"
        ),
        "split_rows": "\n".join(rows),
    }, scores


def records():
    records = {}
    ends = {}
    for k in ["W", *MAIN, "T2"]:
        p = ART / "runs" / k
        records[k] = read_csv(p / "history.csv")
        ends[k] = read_json(p / "complete.json")
        check(len(records[k]) == ends[k]["epochs"], f"Inconsistent training log for {k}")
        check(sum(int(r["steps"]) for r in records[k]) == ends[k]["steps"], f"Batch count mismatch for {k}")
        check(
            all(int(r["epoch"]) == i for i, r in enumerate(records[k], 1)),
            f"Missing or repeated epoch in {k}",
        )
    return records, ends


def curve(rows):
    # Curves and point plots are compiled as vectors directly in the article.
    out = [
        r"\par\noindent\makebox[\linewidth][c]{\begin{tikzpicture}[x=1mm,y=1mm,font=\sffamily\footnotesize]"
    ]
    colors = ["muted", "amber", "blue", "teal"]
    for shift, metric, title, dec in [(0, "l1", "训练 MAE", 4), (84, "ssim", "验证 SSIM", 3)]:
        pts = {k: [(int(r["epoch"]), float(r[metric])) for r in rows[k] if r[metric]] for k in MAIN}
        ymax = max(y for points in pts.values() for _, y in points)
        ymin = min(y for points in pts.values() for _, y in points)
        yrange = max(ymax - ymin, 1e-5)
        ymin -= 0.07 * yrange
        ymax += 0.07 * yrange
        xmax = max(x for points in pts.values() for x, _ in points)
        px = lambda v: 13 + v * 63 / xmax
        py = lambda v: 6 + (v - ymin) * 36 / (ymax - ymin)
        out.append(
            rf"\begin{{scope}}[xshift={shift}mm]\node[text=ink,font=\sffamily\bfseries\small] at (43,48) {{{title}}};"
        )
        for i in range(5):
            y = ymin + (ymax - ymin) * i / 4
            out.append(
                rf"\draw[line,thin] (13,{py(y):.3f}) -- (76,{py(y):.3f});\node[anchor=east,text=muted] at (13,{py(y):.3f}) {{{y:.{dec}f}}};"
            )
        for x in range(0, xmax + 1, 4):
            out.append(rf"\node[text=muted] at ({px(x):.3f},2) {{{x}}};")
        for k, color in zip(MAIN, colors):
            connectors = "--".join(f"({px(x):.3f},{py(y):.3f})" for x, y in pts[k])
            out.append(rf"\draw[{color},line width=.95pt] {connectors};")
            if metric == "ssim":
                out += [rf"\fill[{color}] ({px(x):.3f},{py(y):.3f}) circle (.53mm);" for x, y in pts[k]]
        out.append(r"\end{scope}")
    for i, (k, color) in enumerate(zip(MAIN, colors)):
        x = 30 + i * 27
        out.append(
            rf"\draw[{color},line width=1.4pt] ({x},-4) -- ({x+7},-4);\node[anchor=west,text={color}] at ({x+8},-4) {{{k} 组}};"
        )
    out.append(r"\end{tikzpicture}}\par")
    return "\n".join(out)


def run_fields(rows, ends, choice):
    table = []
    for key, title in [("W", "共用预热"), *[(m, m + " 组") for m in MAIN], ("T2", "T2 微调")]:
        st = rows[key]
        last = ends[key]
        epoch = last["best"]["epoch"] if key != "W" else last["epochs"]
        val = float(st[epoch - 1]["ssim"])
        peak = max(float(r["peak_mib"]) for r in st) / 1024
        table.append(
            line(
                title,
                last["epochs"],
                last["steps"],
                f"{sum(float(r['seconds']) for r in st):.1f}",
                f"{peak:.2f}",
                epoch,
                f"{val:.4f}",
            )
        )
    v = ends[choice]["best"]
    return {
        "run_rows": "\n".join(table),
        "curves": curve(rows),
        "selection": f"验证集选出的 T1 主模型为 {choice} 组第 {v['epoch']} 轮，平均 SSIM 为 {v['ssim']:.4f}。"
        "下文以该模型考察受试者间的差异，其他分支保留作对照。",
        "t2_epochs": f"实际微调 {ends['T2']['epochs']} 轮，按 T2 验证集选用第 {ends['T2']['best']['epoch']} 轮权重。",
    }


class Comparison:
    """One sequence and one checkpoint policy. Paired units are people."""

    def __init__(self, seq, checkpoint, subjects, qc, logs, scores, summaries):
        self.ids = subjects
        self.methods = ["I", *(MAIN if seq == "T1" else ["T2"])]
        self.epoch, self.data, self.samples = {}, {}, {}
        for method in self.methods:
            key = (seq, method, "best" if method == "I" else checkpoint)

            def matches(row):
                return (row["seq"], row["method"], row["checkpoint"]) == key

            rows = [r for r in scores if matches(r)]
            stats = [r for r in summaries if matches(r)]
            check(len(stats) == 1 and int(stats[0]["n"]) == len(subjects), f"Incorrect count for {key}")
            check(sorted(s["subject"] for s in rows) == sorted(subjects), f"Incorrect subjects for {key}")
            self.epoch[method] = (
                "--"
                if method == "I"
                else (12 if checkpoint == "epoch12" else int(logs[method]["best"]["epoch"]))
            )
            if method != "I":
                check(
                    all(int(r["epoch"]) == self.epoch[method] for r in rows + stats),
                    f"Epoch mismatch {key}",
                )
            for r in rows:
                sid = r["subject"]
                self.samples[sid] = int(qc[seq][sid]["slices"])
                check(self.samples[sid] == int(r["slices"]), f"Unexpected slice count for {sid} {key}")
                for metric in METRICS:
                    v = float(r[metric])
                    check(math.isfinite(v), f"Invalid value for {sid} {key} {metric}")
                    self.data[method, sid, metric] = v
            for metric in METRICS:
                values = self.vector(method, metric)
                for col, target in [(metric, mean(values)), (metric + "_sd", stdev(values))]:
                    check(abs(float(stats[0][col]) - target) < 0.000002, f"Check summary for {key} {col}")

    def vector(self, method, metric):
        return [self.data[method, s, metric] for s in self.ids]

    def avg(self, method, metric):
        return mean(self.vector(method, metric))

    def delta(self, a, b, metric):
        return self.avg(a, metric) - self.avg(b, metric)

    def improved(self, a, b, metric):
        sign = -1 if metric == "mae" else 1
        return sum(sign * (self.data[a, s, metric] - self.data[b, s, metric]) > 0 for s in self.ids)

    def winner(self, metric):
        return (min if metric == "mae" else max)(self.methods, key=lambda m: self.avg(m, metric))

    def table(self, with_epochs=False):
        table = []
        for method in self.methods:
            fields = [NAMES[method]]
            if with_epochs:
                fields.append(self.epoch[method])
            for metric, dec in zip(METRICS, [2, 4, 5]):
                val = f"{self.avg(method, metric):.{dec}f}"
                if self.avg(method, metric) == self.avg(self.winner(metric), metric):
                    val = r"\textbf{" + val + "}"
                fields.append(val + r"\,$\pm$\, " + f"{stdev(self.vector(method,metric)):.{dec}f}")
            table.append(line(*fields))
        return "\n".join(table)

    def contrasts(self):
        out = []
        for a, b in [("B", "A"), ("C", "B"), ("D", "A")]:
            out.append(
                line(
                    rf"$\mathrm{{{a}}}-\mathrm{{{b}}}$",
                    *(signed(self.delta(a, b, m), d) for m, d in zip(METRICS, [2, 4, 4])),
                    f"{self.improved(a,b,'ssim')}/{len(self.ids)}",
                )
            )
        return "\n".join(out)

    def paired(self, primary):
        out = []
        for sid in self.ids:

            def diff(m):
                return self.data[primary, sid, m] - self.data["I", sid, m]

            out.append(
                line(
                    f"{self.ids.index(sid)+1:02d}",
                    self.samples[sid],
                    f"{self.data['I',sid,'ssim']:.4f}",
                    f"{self.data[primary,sid,'ssim']:.4f}",
                    signed(diff("psnr"), 2),
                    signed(diff("mae")),
                )
            )
        return "\n".join(out)

    def plot(self):
        colors = ["muted", "amber", "blue", "teal"]
        delta = {
            (s, k): self.data[k, s, "ssim"] - self.data["I", s, "ssim"] for s in self.ids for k in MAIN
        }
        lower = min(delta.values())
        upper = max(delta.values())
        lo, hi = min(0, lower), max(0, upper)
        step = max(0.01, math.ceil((hi - lo) / 0.05) * 0.01)
        start, end = math.floor(lo / step), math.ceil(hi / step)
        lo, hi = start * step, max(start + 1, end) * step
        px = lambda x: 21 + 134 * (x - lo) / (hi - lo)
        out = [
            r"\par\noindent\makebox[\linewidth][c]{\begin{tikzpicture}[x=1mm,y=1mm,font=\sffamily\footnotesize]"
        ]
        for i in range(start, end + 1):
            tick = i * step
            style = "muted,thick" if i == 0 else "line"
            label = f"{tick:+.2f}" if i else "0"
            out.append(
                rf"\draw[{style}] ({px(tick):.3f},4) -- ++(0,36);\node[text=muted] at ({px(tick):.3f},0) {{{label}}};"
            )
        for j, s in enumerate(self.ids):
            y = 36 - 9 * j
            out.append(
                rf"\node[text=ink,anchor=east] at (20,{y}) {{{j+1:02d}}};\draw[line,thin,dotted] (21,{y}) -- (155,{y});"
            )
            for i, (method, col) in enumerate(zip(MAIN, colors)):
                out.append(rf"\fill[{col}] ({px(delta[s,method]):.3f},{y+2.7-1.8*i:.3f}) circle (.82mm);")
        for i, (method, col) in enumerate(zip(MAIN, colors)):
            x = 39 + i * 27
            out.append(
                rf"\fill[{col}] ({x},44.8) circle (.82mm);\node[anchor=west,text={col}] at ({x+1.5},44.8) {{{method} 组}};"
            )
        out.append(r"\end{tikzpicture}}\par")
        return "\n".join(out)


def signed(v, dec=4):
    return f"$ {v:+.{dec}f} $" if abs(v) >= 0.5 * 10 ** (-dec) else rf"$\approx 0$"


def value_difference(v, dec=4):
    if abs(v) < 0.5 * 10 ** (-dec):
        return "变化接近零"
    return ("上升" if v > 0 else "下降") + f" {abs(v):.{dec}f}"


def numeric_fields(choice, fixed, best, t2):
    psnr, ssim, mae = METRICS

    def pair(a, b, m):
        return value_difference(fixed.delta(a, b, m))

    ds = [best.data[choice, s, ssim] - best.data["I", s, ssim] for s in best.ids]
    n_good = best.improved(choice, "I", ssim)
    fixed_story = (
        f"以 A 组为参照，加入对抗项后，平均 SSIM {pair('B','A',ssim)}，"
        f"MAE {pair('B','A',mae)}。再加入感知损失，SSIM {pair('C','B',ssim)}。"
        f"D 相对 A 的 SSIM {pair('D','A',ssim)}，"
        f"MAE {pair('D','A',mae)}。"
    )
    person_story = (
        f"相对插值，{choice} 组有 {n_good} 人的 SSIM 提高，"
        f"有 {best.improved(choice,'I',mae)} 人的 MAE 降低。"
        f"每人 SSIM 变化量从 {signed(min(ds))} 到 {signed(max(ds))}，"
        "编号按测试集顺序排列。"
    )
    abstract = (
        f"依据验证集，选定 {choice} 组第 {best.epoch[choice]} 轮作为主要模型。在 T1 测试集 4 人中，"
        f"预处理后的插值基线和该模型的平均 SSIM 分别为 {best.avg('I',ssim):.4f}、{best.avg(choice,ssim):.4f}，"
        f"平均 PSNR 分别为 {best.avg('I',psnr):.2f}、{best.avg(choice,psnr):.2f} dB。"
        f"T2 微调后，相对插值的平均 SSIM {value_difference(t2.delta('T2','I',ssim))}。"
        "固定轮数比较时，加入结构项的模型取得最高 SSIM。按验证集选出的对抗分支在部分图像上出现规则条纹。"
        "结论限于本次公开数据的配对重建，尚未评价病变检出能力。"
    )
    t2_story = (
        f"与低场插值比较，T2 微调后有 {t2.improved('T2','I',ssim)} 人 SSIM 提高，"
        f"平均 MAE {value_difference(t2.delta('T2','I',mae))}。"
        "图 9 右侧的合成轮廓明显偏窄，误差集中在外围，说明平均改善仍可能伴随局部形状偏差。"
    )
    conclusion = (
        f"固定续训 12 轮时，{fixed.winner(ssim)} 组的平均 SSIM 最高，"
        f"{fixed.winner(mae)} 组的平均 MAE 最低。"
        f"按验证集选出的 {choice} 组相对插值，测试 SSIM {value_difference(mean(ds))}，"
        f"MAE {value_difference(best.delta(choice,'I',mae))}。"
        f"在各自验证选定的轮次，D 组相对 A 组的 SSIM {value_difference(best.delta('D','A',ssim))}，"
        f"但两者的 MAE 只相差 {abs(best.delta('D','A',mae)):.5f}。"
        "因而本次结构项的主要收益体现在局部相似度上，灰度误差的差异很小。"
    )
    return {
        "choice": choice,
        "fixed_rows": fixed.table(),
        "best_rows": best.table(True),
        "t2_rows": t2.table(),
        "delta_rows": fixed.contrasts(),
        "people_rows": best.paired(choice),
        "person_plot": best.plot(),
        "abstract": abstract,
        "fixed_story": fixed_story,
        "person_story": person_story,
        "t2_story": t2_story,
        "conclusion": conclusion,
    }


def gallery(subjects, choice):
    folder = ART / "results" / "figures"
    entries = {Path(r["file"]).name: r for r in read_csv(ART / "results" / "figures.csv")}
    t1 = [f"T1_{sid}.png" for sid in subjects]
    t2 = f"T2_{subjects[0]}.png"
    worst = entries["T1_worst.png"]
    check(
        worst["method"] == choice and worst["subject"] in subjects,
        "The error example must use the locked T1 model.",
    )

    def case(name):
        row = entries[name]
        return f"受试者 {subjects.index(row['subject'])+1:02d} 第 {row['z']} 层"

    def double(names, key):
        return "\n".join(fig(folder / name, key, override=DIMS[key] / 2) for name in names)

    # The evaluation script fixes subplot extents and figure aspect ratio.
    # Keep the source image unchanged and show three full upper-row panels.
    def cover():
        out = []
        width = 310
        step = 0.982 * width / (6 + 5 * 0.022)
        for i in (0, "IABCD".index(choice), 5):
            center = 0.009 * width + step * (0.5 + 1.022 * i)
            left, right = center - 25.5, width - center - 25.5
            crop = rf"{{{left:.3f}mm 50.97mm {right:.3f}mm 0mm}}"
            item = rf"\includegraphics[width={width}mm]{{{(folder/t1[0]).resolve().as_posix()}}}"
            out.append(r"\clipbox" + crop + "{" + item + "}")
        return r"\par\noindent" + r"\hfill".join(out) + r"\par"

    def two_t2():
        panels = [
            rf"\includegraphics[width=.493\linewidth]{{{(folder/name).resolve().as_posix()}}}"
            for name in (t2, "T2_worst.png")
        ]
        return r"\par\vspace{3mm}\noindent" + r"\hfill".join(panels) + r"\par"

    return {
        "cover_fig": cover(),
        "cover_cap": rf"测试集 {case(t1[0])}。从左至右为 T1 低场输入、{choice} 组合成图和配准后的 3\,T 参考。",
        "mosaic": double(t1[:2], "mosaic"),
        "mosaic2": double(t1[2:], "mosaic2"),
        "mosaic_cap": (
            rf"上为 {case(t1[0])}，下为 {case(t1[1])}。每例上排依次为输入、A、B、C、D 和实测 3\,T 参考，"
            r"下排为绝对误差。误差图只显示有效区域，颜色越亮表示误差越大，达到 0.4 后饱和。层号从 0 开始。各组均取验证集选定的权重。"
        ),
        "mosaic2_cap": f"上为 {case(t1[2])}，下为 {case(t1[3])}。列顺序、灰度显示范围与误差标尺沿用图 6。",
        "qualitative": (
            "在图 6 的两例中，A 和 D 组的轮廓较平滑，脑室周围的大块明暗关系接近参考图。"
            "但沿大脑外侧观察，参考图中细长的脑沟在合成图里仍显得浅而模糊。"
            "B 组可见规则的纵向条纹，C 组则出现较密的颗粒状纹理。"
            "C 组的局部边缘比 A 组更锐利，部分纹理难以在参考图中找到对应边界。"
            "这也解释了为什么仅看锐度会高估纹理重建的效果。"
        ),
        "failure": fig(folder / "T1_worst.png", "failure", override=54),
        "failure_cap": (
            f"{case('T1_worst.png')}。以 {choice} 组为准，"
            f"该层在全部 T1 测试层中有效区 MAE 最大，达到 {float(worst['mae']):.4f}。"
        ),
        "error_story": (
            "图 8 已接近头顶，前景明显缩小。D 组的高误差区域沿环形边缘分布。"
            "此时少量轮廓错位就会影响前景中的较大比例，需同时考虑厚层采样、配准残差与模型偏差。"
        ),
        "t2_fig": two_t2(),
        "t2_cap": (
            rf"左为 {case(t2)}，右为 T2 有效区 MAE 最大的 {case('T2_worst.png')}。"
            rf"每例上排为低场输入、合成图和 3\,T 参考，下排为绝对误差及色标。"
        ),
    }


def real_fields():
    split_path = BASE / "splits" / "kcl_v1.json"
    split = read_json(split_path)
    check([len(split[k]) for k in ("train", "val", "test")] == [16, 3, 4], "Unexpected split")
    fields = static_fields()
    qc_tex, qc = qc_fields(split)
    fields.update(qc_tex)
    rows, logs = records()
    folder = ART / "results"
    freeze = read_json(folder / "freeze.json")
    choice = freeze["winner"]
    # Windows may have a CRLF checkout of the same LF file sent to Linux.
    split_bytes = split_path.read_bytes().replace(b"\r\n", b"\n")
    check(
        freeze["split_sha256"]
        in {hashlib.sha256(s).hexdigest() for s in [split_bytes, split_bytes.replace(b"\n", b"\r\n")]},
        "The reported split differs from the frozen split.",
    )
    for stage in [*MAIN, "T2"]:
        check(
            all(logs[stage]["best"][key] == value for key, value in freeze["validation"][stage].items()),
            f"The validation metrics changed after freezing {stage}.",
        )
    check(choice in MAIN, "Invalid T1 model")
    threshold = max(logs[k]["best"]["ssim"] for k in MAIN) - 0.001
    check(
        choice
        == min(
            (k for k in MAIN if logs[k]["best"]["ssim"] >= threshold),
            key=lambda k: (logs[k]["best"]["mae"], -logs[k]["best"]["psnr"]),
        ),
        "The frozen T1 model differs from that chosen using the validation results.",
    )
    fields.update(run_fields(rows, logs, choice))
    scores = read_csv(folder / "subjects.csv")
    summaries = read_csv(folder / "summary.csv")
    groups = [
        Comparison(seq, cp, split["test"], qc, logs, scores, summaries)
        for seq, cp in [("T1", "epoch12"), ("T1", "best"), ("T2", "best")]
    ]
    fields.update(numeric_fields(choice, *groups))
    fields.update(gallery(split["test"], choice))
    return fields


def preview():
    """Print-test empty slots only; never synthesize any example observations."""
    vals = static_fields()
    for key, h in DIMS.items():
        vals[key] = (
            rf"\par\noindent\makebox[\linewidth][c]{{\fbox{{\parbox[c][{h}mm][c]{{.91\linewidth}}{{\centering\color{{muted}}{escape(key)}}}}}}}\par"
        )
    for k, (n_rows, n_cols) in {
        "run_rows": (6, 7),
        "split_rows": (4, 5),
        "fixed_rows": (5, 4),
        "best_rows": (5, 5),
        "people_rows": (4, 6),
        "delta_rows": (3, 5),
        "t2_rows": (2, 4),
    }.items():
        vals[k] = "\n".join([line(*["--"] * n_cols)] * n_rows)
    for k in re.findall(r"<<(\w+)>>", TEMPLATE.read_text(encoding="utf-8")):
        if k in vals:
            continue
        n = 5 if k in ["abstract", "fixed_story", "qc_summary"] else 3
        if k == "choice":
            vals[k] = "--"
        elif "cap" in k:
            vals[k] = r"预留图注位置。\par\vspace{4mm}"
        else:
            vals[k] = r"预留结果说明位置。\par\vspace{" + str(n * 5) + "mm}"
    return vals


def compile_report(tex, preview=False):
    if not shutil.which("xelatex"):
        raise SystemExit("XeLaTeX not found. Install TeX Live with ctex, Fandol and TeX Gyre.")
    build = ART / "report_build" / ("preview" if preview else "final")
    build.mkdir(parents=True, exist_ok=True)
    (build / "report.tex").write_text(tex, encoding="utf-8")
    env = {**os.environ, "SOURCE_DATE_EPOCH": "1798243200"}
    for _ in range(1 if preview else 2):
        proc = subprocess.run(
            ["xelatex", "-interaction=nonstopmode", "-halt-on-error", "-file-line-error", "report.tex"],
            cwd=build,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
        )
        (build / "compile.txt").write_bytes(proc.stdout)
        if proc.returncode:
            raise RuntimeError(proc.stdout.decode("utf-8", "replace")[-3200:])
    log = (build / "report.log").read_text(encoding="utf-8", errors="replace")
    warnings = [
        l
        for l in log.splitlines()
        if any(s in l for s in ("Overfull", "Missing character:", "LaTeX Error"))
    ]
    print("\n".join(warnings))
    pages = int(re.search(r"Output written on report\.pdf \((\d+) pages?", log)[1])
    print(f"Generated {pages} pages in {build}")
    if not preview:
        if pages != 13 or warnings:
            raise ValueError("Correct layout issues before exporting the final PDF")
        dst = ART / "submission" / PDFNAME
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(build / "report.pdf", dst)
        print(dst)


def main():
    global ART
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preview", action="store_true", help="Check template layout without inference artefacts"
    )
    parser.add_argument(
        "--artifacts", type=Path, default=ART, help="Directory containing qc/, runs/ and results/"
    )
    args = parser.parse_args()
    ART = args.artifacts.resolve()
    content = preview() if args.preview else real_fields()
    compile_report(tex_summary(content), args.preview)


if __name__ == "__main__":
    main()
