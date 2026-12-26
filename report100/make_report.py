"""Build the 100-epoch research report from measured QC, training and held-out evaluations.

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
PDFNAME = "KCL-MRI-report-100epochs.pdf"
# Experiment directory keys are internal. The printed names describe the models.
NAMES = {
    "I": "低场插值",
    "A": r"$L_1$ 重建 U-Net",
    "B": "条件生成对抗网络",
    "C": "感知约束条件生成对抗网络",
    "D": "结构相似性约束 U-Net",
    "T2": "T2 迁移微调",
}
SHORT = {
    "I": "低场插值",
    "A": r"$L_1$ 重建 U-Net",
    "B": "条件生成对抗网络",
    "C": "感知约束条件 GAN",
    "D": "结构约束 U-Net",
    "T2": "T2 迁移微调",
}
MAIN = ("A", "B", "C", "D")
ALL = (*MAIN, "T2")
METRICS = ("psnr", "ssim", "mae")
DIMS = {"curves": 77, "comparison": 139, "paired_plot": 43, "t2_grid": 121}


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


def cohort(split):
    qc = norm_qc(ART / "qc")
    subjects = sum((split[k] for k in ("train", "val", "test")), [])
    check(
        [len(split[k]) for k in ("train", "val", "test")] == [16, 3, 4] and len(set(subjects)) == 23,
        "Subject split differs from the study design.",
    )
    check(all(set(series) == set(subjects) for series in qc.values()), "Missing participants in QC")
    counts = []
    for title, ids in [
        ("训练集", split["train"]),
        ("验证集", split["val"]),
        ("测试集", split["test"]),
        ("合计", subjects),
    ]:
        counts.append(
            line(title, len(ids), *[sum(int(qc[q][s]["slices"]) for s in ids) for q in ("T1", "T2")])
        )
    summary = []
    for seq in ("T1", "T2"):
        med = lambda key: median(float(r[key]) for r in qc[seq].values())
        summary.append(
            line(
                seq,
                *[f"{med(k):.3f}" for k in ("mi_initial", "mi_final", "foreground_dice")],
                f"{med('coverage'):.1%}".replace("%", r"\%"),
            )
        )
    return {"split": "\n".join(counts), "qc": "\n".join(summary)}, qc


def logs100(path):
    histories = {}
    complete = {}
    for k in ALL:
        folder = path / k
        rows = read_csv(folder / "history.csv")
        end = read_json(folder / "complete.json")
        check(
            end["epochs"] == 100 and [int(r["epoch"]) for r in rows] == list(range(1, 101)),
            f"Incorrect epoch count for {k}",
        )
        check(sum(int(r["steps"]) for r in rows) == end["steps"], f"Step count mismatch {k}")
        check(all(math.isfinite(float(r[f])) for r in rows for f in ("loss", "l1")), f"Invalid loss {k}")
        val = [r for r in rows if r["ssim"]]
        check([int(r["epoch"]) for r in val] == list(range(2, 101, 2)), f"Missing validation data {k}")
        check(all(math.isfinite(float(r[m])) for r in val for m in METRICS), f"Invalid metrics {k}")
        high = max(float(r["ssim"]) for r in val)
        pick = min(
            (r for r in val if float(r["ssim"]) >= high - 0.001),
            key=lambda r: (float(r["mae"]), -float(r["psnr"]), int(r["epoch"])),
        )
        check(all(float(pick[f]) == end["best"][f] for f in (*METRICS, "epoch")), f"Selection mismatch {k}")
        histories[k] = rows
        complete[k] = end
    return histories, complete


def selected_method(root, split_path, complete):
    frozen = read_json(root / "freeze.json")
    choice = frozen["winner"]
    data = split_path.read_bytes().replace(b"\r\n", b"\n")
    check(
        frozen["split_sha256"]
        in {hashlib.sha256(s).hexdigest() for s in (data, data.replace(b"\n", b"\r\n"))},
        "Incorrect subject split",
    )
    for stage in ALL:
        check(
            all(frozen["validation"][stage][k] == complete[stage]["best"][k] for k in ("epoch", *METRICS)),
            "Frozen model does not agree with validation results",
        )
    high = max(complete[s]["best"]["ssim"] for s in MAIN)
    preferred = min(
        (s for s in MAIN if complete[s]["best"]["ssim"] >= high - 0.001),
        key=lambda s: (complete[s]["best"]["mae"], -complete[s]["best"]["psnr"], s),
    )
    check(preferred == choice, "Unexpected selected method for T1")
    return choice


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
                else (100 if checkpoint == "epoch100" else int(logs[method]["best"]["epoch"]))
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
            fields = [SHORT[method]]
            if with_epochs:
                fields.append(self.epoch[method])
            for metric, dec in zip(METRICS, [2, 4, 5]):
                val = f"{self.avg(method, metric):.{dec}f}"
                if self.avg(method, metric) == self.avg(self.winner(metric), metric):
                    val = r"\textbf{" + val + "}"
                fields.append(val + r"\,$\pm$\, " + f"{stdev(self.vector(method,metric)):.{dec}f}")
            table.append(line(*fields))
        return "\n".join(table)

    def contrast(self, models):
        return "\n".join(
            line(
                name,
                *(signed(self.delta(x, y, m), d) for m, d in zip(METRICS, (2, 4, 5))),
                f"{self.improved(x,y,'ssim')}/{len(self.ids)}",
            )
            for x, y, name in models
        )


def signed(v, dec=4):
    return f"$ {v:+.{dec}f} $" if abs(v) >= 0.5 * 10 ** (-dec) else rf"$\approx 0$"


def value_difference(v, dec=4):
    if abs(v) < 0.5 * 10 ** (-dec):
        return "变化接近零"
    return ("上升" if v > 0 else "下降") + f" {abs(v):.{dec}f}"


def curves(histories):
    # Plot a shared, comparable reconstruction term. Each method's full
    # objective is reported separately in the adjacent convergence table.
    out = [
        r"\par\noindent\makebox[\linewidth][c]{\begin{tikzpicture}[x=1mm,y=1mm,font=\sffamily\footnotesize]"
    ]
    styles = {"A": "teal", "B": "amber", "C": "blue", "D": "green", "T2": "muted,dashed"}
    for offset, kind, title, dec in [(0, "l1", "全图训练 MAE", 3), (83, "ssim", "验证集 SSIM", 3)]:
        values = {
            key: [(int(r["epoch"]), float(r[kind])) for r in histories[key] if r[kind]] for key in ALL
        }
        all_y = [y for m in values.values() for _, y in m]
        low, high = min(all_y), max(all_y)
        pad = max((high - low) * 0.07, 0.0001)
        low, high = low - pad, high + pad
        px = lambda x: 12 + 63 * x / 100
        py = lambda y: 7 + 43 * (y - low) / (high - low)
        out.append(
            rf"\begin{{scope}}[xshift={offset}mm]\node[font=\sffamily\bfseries\small,text=ink] at (43,55) {{{title}}};"
        )
        for i in range(5):
            v = low + i * (high - low) / 4
            h = py(v)
            out.append(
                rf"\draw[line,thin] (12,{h}) -- (75,{h});\node[anchor=east,text=muted] at (12,{h}) {{{v:.{dec}f}}};"
            )
        for x in range(0, 101, 20):
            out.append(rf"\node[text=muted] at ({px(x):.3f},3) {{{x}}};")
        for k, style in styles.items():
            points = "--".join(f"({px(x):.3f},{py(y):.3f})" for x, y in values[k])
            out.append(rf"\draw[{style},line width=.9pt,line join=round] {points};")
        out.append(r"\end{scope}")
    for k, (x, y) in zip(ALL, [(6, -4), (56, -4), (105, -4), (29, -11), (88, -11)]):
        out.append(
            rf"\draw[{styles[k]},line width=1.3pt] ({x},{y}) -- ({x+8},{y});"
            rf"\node[anchor=west,text=ink] at ({x+8.8},{y}) {{{SHORT[k]}}};"
        )
    out.append(r"\end{tikzpicture}}\par")
    return "\n".join(out)


def train_fields(histories, logs, choice):
    table = []
    late = {}
    for stage in ALL:
        history = histories[stage]
        chosen = logs[stage]["best"]
        stats = []
        for first, last in [(61, 80), (81, 100)]:
            segment = [r for r in history if first <= int(r["epoch"]) <= last]
            validation = [float(r["ssim"]) for r in segment if r["ssim"]]
            check(len(segment) == 20 and len(validation) == 10, "Incomplete late-training window")
            stats.append((mean(float(r["loss"]) for r in segment), mean(validation), stdev(validation)))
        late[stage] = stats
        a, b = stats
        table.append(
            line(
                SHORT[stage],
                f"{a[0]:.4f}",
                f"{b[0]:.4f}",
                f"{a[1]:.4f}",
                f"{b[1]:.4f}",
                chosen["epoch"],
                f"{chosen['ssim']:.4f}",
            )
        )
    a, b = late[choice]
    val_change = b[1] - a[1]
    statement = (
        f"验证集选定{NAMES[choice]}为 T1 主要模型。第 61 至 80 轮与第 81 至 100 轮的平均总损失"
        f"分别为 {a[0]:.4f} 和 {b[0]:.4f}，平均验证 SSIM 分别为 {a[1]:.4f} 和 {b[1]:.4f}。"
        f"两区间验证均值相差 {abs(val_change):.4f}，末 10 次验证的 SSIM 标准差为 {b[2]:.4f}。"
    )
    if b[0] < a[0] and abs(val_change) <= b[2]:
        statement += "训练损失仍在下降，验证均值的变化小于末期波动幅度，验证表现趋于平台。"
    elif b[0] < a[0] and val_change < 0:
        statement += "训练损失继续下降，验证均值反而降低，提示后期拟合改善未转化为更高的验证相似性。"
    elif b[0] < a[0] and val_change > 0:
        statement += "训练损失仍在下降，验证均值也有提高，仅凭末轮结果尚不足以判定训练已完全收敛。"
    else:
        statement += "区间均值用于描述训练趋势，验证结果的短期波动限制了对收敛状态的判断。"
    primary = logs[choice]["best"]
    peak = max((r for r in histories[choice] if r["ssim"]), key=lambda r: float(r["ssim"]))
    gap = float(peak["ssim"]) - primary["ssim"]
    if int(peak["epoch"]) != primary["epoch"]:
        selection = (
            f"{NAMES[choice]} 在第 {peak['epoch']} 轮取得最高验证 SSIM（{float(peak['ssim']):.5f}）。"
            f"第 {primary['epoch']} 轮的验证 SSIM 为 {primary['ssim']:.5f}，两者相差 {gap:.5f}，"
            f"在预设的 0.001 容差内。第 {primary['epoch']} 轮验证 MAE 为 {primary['mae']:.5f}，"
            f"低于第 {peak['epoch']} 轮的 {float(peak['mae']):.5f}，因此选定第 {primary['epoch']} 轮。"
        )
    else:
        selection = f"{NAMES[choice]} 在第 {primary['epoch']} 轮取得最高验证 SSIM，并在 0.001 的容差内取得最低的验证 MAE。"
    return {
        "curves": curves(histories),
        "loss_rows": "\n".join(table),
        "convergence": statement,
        "selection": selection,
    }


def paired_plot(best):
    """Mean ± sample standard deviation of four subject-wise paired differences."""
    data = {}
    for key in MAIN:
        diffs = [best.data[key, sid, "ssim"] - best.data["I", sid, "ssim"] for sid in best.ids]
        data[key] = (mean(diffs), stdev(diffs))
    low = min(0, min(m - s for m, s in data.values()))
    high = max(0, max(m + s for m, s in data.values()))
    step = max(0.01, math.ceil((high - low) / 0.05) * 0.01)
    start, end = math.floor(low / step), math.ceil(high / step)
    px = lambda x: 43 + (x / step - start) * 111 / max(end - start, 1)
    out = [
        r"\par\vspace{1mm}\noindent\makebox[\linewidth][c]{\begin{tikzpicture}[x=1mm,y=1mm,font=\sffamily\footnotesize]"
    ]
    for i in range(start, end + 1):
        style = "muted,thick" if i == 0 else "line,thin"
        tick = i * step
        label = f"{tick:+.2f}" if i else "0"
        out.append(
            rf"\draw[{style}] ({px(tick):.3f},4) -- ++(0,31);\node[text=muted] at ({px(tick):.3f},0) {{{label}}};"
        )
    for i, (model, col) in enumerate(zip(MAIN, ("teal", "amber", "blue", "green"))):
        y = 31 - i * 7.6
        m, s = data[model]
        left, right = px(m - s), px(m + s)
        out.append(rf"\node[anchor=east,text=ink] at (39,{y}) {{{SHORT[model]}}};")
        out.append(rf"\draw[{col},line width=1pt] ({left:.3f},{y}) -- ({right:.3f},{y});")
        for p in (left, right):
            out.append(rf"\draw[{col},line width=1pt] ({p:.3f},{y-1.1}) -- ({p:.3f},{y+1.1});")
        out.append(rf"\fill[{col}] ({px(m):.3f},{y}) circle (1.15mm);")
    out.append(r"\end{tikzpicture}}\par")
    return "\n".join(out)


def secondary_table(final, selected):
    rows = [
        ("低场插值", selected, "I"),
        ("T2 迁移微调（末轮）", final, "T2"),
        ("T2 迁移微调（验证选定）", selected, "T2"),
    ]
    output = []
    for title, comparison, key in rows:
        fields = [title, comparison.epoch[key]]
        for metric, precision in zip(METRICS, (2, 5, 5)):
            vals = comparison.vector(key, metric)
            best = (min if metric == "mae" else max)(c.avg(k, metric) for _, c, k in rows)
            value = f"{mean(vals):.{precision}f}"
            if mean(vals) == best:
                value = r"\textbf{" + value + "}"
            fields.append(value + r"\,$\pm$\, " + f"{stdev(vals):.{precision}f}")
        output.append(line(*fields))
    return "\n".join(output)


def test_fields(choice, fixed, best, t2fixed, t2best):
    peak = NAMES[fixed.winner("ssim")]
    winner = NAMES[choice]
    d = best.delta(choice, "I", "ssim")
    t = t2best.delta("T2", "I", "ssim")
    pair = [(s, "I", SHORT[s]) for s in MAIN]
    effects = [("B", "A", "条件对抗"), ("C", "B", "感知特征"), ("D", "A", "结构相似性")]
    common = best.avg(choice, "ssim")
    improvement = best.improved(choice, "I", "ssim")
    shift = common - fixed.avg(choice, "ssim")
    contrast = fixed.delta("D", "A", "ssim")
    mae_effect = best.delta("D", "A", "mae")
    t2delta = t2best.avg("T2", "ssim") - t2fixed.avg("T2", "ssim")
    t2end = (
        "验证集选定的轮次恰为第 100 轮，两种评价条件下的模型相同。"
        if t2best.epoch["T2"] == 100
        else f"验证集选定模型与末轮模型的平均 SSIM 仅相差 {abs(t2delta):.5f}。"
    )
    t1end = (
        "验证集选定的轮次恰为第 100 轮，两种评价条件下的模型相同。"
        if best.epoch[choice] == 100
        else f"与该方法第 100 轮的结果相比，SSIM {value_difference(shift,5)}，"
        f"MAE {value_difference(best.avg(choice,'mae')-fixed.avg(choice,'mae'),5)}。"
    )
    stats = {
        "t1fixed": fixed.table(),
        "t1best": best.table(True),
        "paired": best.contrast(pair),
        "paired_plot": paired_plot(best),
        "contrasts": fixed.contrast(effects),
        "t2test": secondary_table(t2fixed, t2best),
        "abstract": (
            f"T1 第 100 轮的最高平均 SSIM 为 {fixed.avg(fixed.winner('ssim'),'ssim'):.4f}，"
            f"对应{peak}。按验证集选定的主要模型为{winner}。"
            f"该模型与插值基线的测试集 SSIM 分别为 {common:.4f} 和 {best.avg('I','ssim'):.4f}，"
            f"平均 PSNR 分别为 {best.avg(choice,'psnr'):.2f} 和 {best.avg('I','psnr'):.2f} dB。"
            f"T2 迁移模型的平均 SSIM 相对插值{value_difference(t)}。"
        ),
        "abstract_conclusion": (
            f"在当前受试者队列中，{winner}相对低场插值的平均 SSIM {value_difference(d)}。"
            "不同损失项的作用需结合结构相似性、强度偏差及训练轮次综合评价。"
        ),
        "t1fixed_text": (
            f"第 100 轮，{peak} 的平均 SSIM 最高。"
            + (
                f"{NAMES[fixed.winner('psnr')]} 同时取得最高的平均 PSNR 和最低的平均 MAE。"
                if fixed.winner("psnr") == fixed.winner("mae")
                else f"{NAMES[fixed.winner('psnr')]} 的平均 PSNR 最高，{NAMES[fixed.winner('mae')]} 的平均 MAE 最低。"
            )
            + f"结构约束相对 $L_1$ 重建的平均 SSIM {value_difference(contrast)}。"
        ),
        "t1best_text": f"仅依据验证集选定的{winner}在测试集的平均 SSIM 为 {common:.4f}。" + t1end,
        "grid_observations": (
            r"图 3 中，$L_1$ 重建和结构约束模型的合成图像较平滑，残余误差主要沿头部外缘与组织交界处分布。"
            "两种对抗模型的颗粒状纹理较多，前景内部的高误差区域也更分散。"
            f"相对于低场插值，{winner} 在 {improvement} 名受试者中获得更高的 SSIM，平均变化量为 {signed(d)}。"
        ),
        "error_observations": (
            f"统一训练 100 轮时，加入条件对抗损失后平均 SSIM {value_difference(fixed.delta('B','A','ssim'))}，"
            f"在此基础上引入感知约束后{value_difference(fixed.delta('C','B','ssim'))}。"
            f"结构相似性约束相对重建模型的 MAE {value_difference(fixed.delta('D','A','mae'),5)}。"
        ),
        "t2text": (
            f"验证集选定的 T2 模型相对插值的平均 SSIM {value_difference(t)}，"
            f"平均 MAE {value_difference(t2best.delta('T2','I','mae'))}。"
            + (
                "4 名受试者的 SSIM 均高于低场插值。"
                if t2best.improved("T2", "I", "ssim") == 4
                else f"4 名受试者中有 {t2best.improved('T2','I','ssim')} 名的 SSIM 高于低场插值。"
            )
        )
        + t2end,
        "discussion": (
            f"以 $L_1$ 重建为参照，结构相似性约束对应的平均 SSIM 在第 100 轮{value_difference(contrast)}，"
            f"按各自验证集选定轮次后{value_difference(best.delta('D','A','ssim'))}。"
            f"后者对应的平均 MAE 差为 {signed(mae_effect,5)}。"
            f"两种对抗模型的验证集选定轮次均早于末轮，"
            f"相对各自的末轮结果，平均测试 SSIM 分别{value_difference(best.avg('B','ssim')-fixed.avg('B','ssim'))}"
            f"和{value_difference(best.avg('C','ssim')-fixed.avg('C','ssim'))}。"
        ),
        "conclusion": (
            f"T1 验证集选定的{winner}在 4 名受试者中取得平均 SSIM {common:.4f}。"
            f"T2 迁移微调后，按验证集选定轮次的平均 SSIM 为 {t2best.avg('T2','ssim'):.4f}。"
            "两种序列均在低场原有采样层面上评价，结论限于配准后的配对信号重建。"
        ),
    }
    return stats


def real_fields():
    split_path = BASE / "splits" / "kcl_v1.json"
    split = read_json(split_path)
    fields, qc = cohort(split)
    run = ART / "epoch100"
    histories, logs = logs100(run)
    root = run / "results"
    choice = selected_method(root, split_path, logs)
    fields.update(train_fields(histories, logs, choice))
    scores = read_csv(root / "subjects.csv")
    summaries = read_csv(root / "summary.csv")
    check(len(scores) == 48 and len(summaries) == 12, "Missing or unexpected evaluation rows.")
    groups = [
        Comparison(seq, policy, split["test"], qc, logs, scores, summaries)
        for seq in ("T1", "T2")
        for policy in ("epoch100", "best")
    ]
    fields.update(test_fields(choice, *groups))
    fields["comparison"] = fig(root / "figures" / "T1_comparison.png", "comparison")
    fields["t2_grid"] = fig(root / "figures" / "T2_grid.png", "t2_grid")
    return fields


def preview():
    # Only public cohort metadata are used here. No example scores or model
    # predictions are made, and preview pages are never exported for submission.
    values, _ = cohort(read_json(BASE / "splits" / "kcl_v1.json"))
    for key, h in DIMS.items():
        values[key] = (
            rf"\par\noindent\makebox[\linewidth][c]{{\fbox{{\parbox[c][{h}mm][c]{{.90\linewidth}}{{\centering\color{{muted}}{escape(key)}}}}}}}\par"
        )
    sizes = {
        "loss_rows": (5, 7),
        "t1fixed": (5, 4),
        "t1best": (5, 5),
        "paired": (4, 5),
        "contrasts": (3, 5),
        "t2test": (3, 5),
    }
    for key, (count, cols) in sizes.items():
        values[key] = "\n".join([line(*["--"] * cols)] * count)
    for key in re.findall(r"<<(\w+)>>", TEMPLATE.read_text(encoding="utf-8")):
        if key not in values:
            pad = {
                "abstract": 24,
                "abstract_conclusion": 11,
                "convergence": 31,
                "grid_observations": 15,
                "discussion": 18,
                "conclusion": 13,
            }.get(key, 14)
            values[key] = rf"\strut\par\vspace{{{pad}mm}}"
    return values


def compile_report(tex, preview=False):
    if not shutil.which("xelatex"):
        raise SystemExit("XeLaTeX not found. Install TeX Live with ctex, Fandol and TeX Gyre.")
    build = ART / "epoch100" / "report_build" / ("preview" if preview else "final")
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
        if pages != 12 or warnings:
            raise ValueError("Correct layout issues before exporting the final PDF")
        dst = ART / "epoch100" / "submission" / PDFNAME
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
        "--artifacts", type=Path, default=ART, help="Directory containing qc/ and epoch100/"
    )
    args = parser.parse_args()
    ART = args.artifacts.resolve()
    content = preview() if args.preview else real_fields()
    compile_report(tex_summary(content), args.preview)


if __name__ == "__main__":
    main()
