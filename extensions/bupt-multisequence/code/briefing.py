"""Build the group deck from the published aggregate tables. Needs only python-pptx."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR, MSO_AUTO_SIZE
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Pt

EXT = Path(__file__).resolve().parents[1]
TEAM = EXT.parent / "subject-fidelity"
ORIG = TEAM / "slides/briefing.pptx"
ARMS = "MABCDEF"
INK, TEXT, NOTE, MUTED = "#102E40", "#35546A", "#546E81", "#7892A7"
GRID, TEAL, BLUE = "#DCE6EC", "#007367", "#276299"
MINT, ICE, WARM, VIO = "#E5F4F1", "#DFEDF8", "#B24F27", "#6555A4"
COL = dict(zip(ARMS, ["#4D6475", "#7F91A0", BLUE, "#67A8A0", TEAL, "#8F612D", VIO]))


@lru_cache(maxsize=None)
def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def shown(method, metric="ssim"):
    # M is the group's published adapt row, never the separate training replay.
    values = {r["method"]: r for r in rows(EXT / "tables/report_summary.csv")}
    if method == "M":
        source = {r["method"]: r for r in rows(TEAM / "tables/transfer.csv")}
        assert float(values["M"][metric]) == float(source["adapt"][metric])
    return float(values[method][metric])


def measure(method, metric):
    values = {r["method"]: r for r in rows(EXT / "tables/means.csv")}
    if method == "M":
        raise ValueError("The group baseline has no per-edge or inter-slice estimates")
    return float(values[method][metric])


def delta(pair, metric="ssim"):
    return next(r for r in rows(EXT / "tables/contrasts.csv") if r["comparison"] == pair and r["metric"] == metric)


def signed(value, places=4):
    return f"{float(value):+.{places}f}".replace("-", "−")


def col(c):
    return RGBColor.from_string(c.strip("#"))


def txt(s, x, y, w, h, t, size=14, color=INK, bold=False, align="left", name=None):
    ob = s.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(h))
    ob.name = name or str(t)[:24]
    f = ob.text_frame
    f.auto_size = MSO_AUTO_SIZE.NONE
    f.word_wrap = False
    f.margin_top = f.margin_bottom = f.margin_left = f.margin_right = Pt(0)
    f.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = f.paragraphs[0]
    p.alignment = {"center": PP_ALIGN.CENTER, "left": PP_ALIGN.LEFT, "right": PP_ALIGN.RIGHT}[align]
    p.space_before = Pt(0)
    p.space_after = Pt(0)
    r = p.add_run()
    r.text = str(t)
    r.font.name = "Hiragino Sans GB"
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = col(color)
    rpr = r._r.get_or_add_rPr()
    ea = OxmlElement("a:ea")
    ea.set("typeface", "Hiragino Sans GB")
    rpr.append(ea)
    return ob


def patch(s, x, y, w, h, c, border=None, round=False, name="底色", wt=0.7):
    ob = s.shapes.add_shape(MSO_SHAPE.OVAL if round else MSO_SHAPE.RECTANGLE, Pt(x), Pt(y), Pt(w), Pt(h))
    ob.name = name
    if c:
        ob.fill.solid()
        ob.fill.fore_color.rgb = col(c)
    else:
        ob.fill.background()
    if border:
        ob.line.color.rgb = col(border)
        ob.line.width = Pt(wt)
    else:
        ob.line.fill.background()
    ob.shadow.inherit = False
    return ob


def line(s, x1, y1, x2, y2, c=GRID, w=1):
    ob = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Pt(x1), Pt(y1), Pt(x2), Pt(y2))
    ob.name = "标尺或分隔线"
    ob.line.width = Pt(w)
    ob.line.color.rgb = col(c)
    ob.shadow.inherit = False
    return ob


def shell(p, tag, title, desc, lead, foot, note):
    layout = p.slides[10].slide_layout
    s = p.slides.add_slide(layout)
    for idx, t in enumerate([title, tag, desc, lead, foot]):
        q = s.placeholders[idx]
        q.text = t
        q.name = {0: "结论", 1: "章节", 2: "研究说明", 3: "解读", 4: "资料来源"}[idx]
    s.notes_slide.notes_text_frame.text = note
    return s


def slide_design(p):
    note = (
        f"上一页的小组单层微调结果是 {shown('M'):.4f}，这里继续沿用这一基线。北邮的层中心间距是 9 毫米，与 KCL 不同。"
        "这次我们先把 T2 和 FLAIR 与 T1 配准，看看相邻三层之外，其他序列还能提供多少信息。"
        "A 和 C 重复中心层，B 和 D 取真实邻层。A 至 F 使用相同的九通道网络，共用按小组流程重新预训练的起点。"
        "比较 B 和 D 可以单独观察加入两种序列的效果。再看 E 和 F，分别回答只加一种序列时会怎样。"
    )
    s = shell(
        p,
        "07    北邮多序列实验",
        "同样看三层，再加 T2 和 FLAIR 有帮助吗？",
        "10 人各有 15 层低场扫描。三种序列对齐到 T1，所有模型都生成中心位置的 3 T T1。",
        "优先比较 B 和 D，再看 E、F 各自加入一种辅助序列的效果。",
        "M 沿用小组单层微调结果。A 至 F 共用新预训练起点，每折 9 人训练 40 轮，1 人留出。",
        note,
    )
    xs = [47, 123, 393, 573, 753]
    ww = [55, 250, 151, 151, 151]
    for j, label in enumerate(["组别", "输入方式", "低场 T1", "低场 T2", "低场 FLAIR"]):
        txt(s, xs[j], 142, ww[j], 26, label, 14, NOTE, True, "left" if j == 1 else "center")
    line(s, 43, 172, 916, 172, INK, 1)
    labs = ["小组单层基线", "T1 同层重复", "T1 真实邻层", "三序列同层重复", "三序列真实邻层", "只加入 T2", "只加入 FLAIR"]
    for i, m in enumerate(ARMS):
        y = 174 + i * 35.6
        if m in ["B", "D"]:
            patch(s, 43, y, 873, 34.6, ICE if m == "B" else MINT, name=m + " 行背景")
        txt(s, 47, y, 55, 33.5, m, 15, COL[m], True, "center")
        txt(s, 123, y, 251, 33.5, labs[i], 13.5, INK, m in "BD")
        for j, x in enumerate(xs[2:]):
            active = j == 0 or (j == 1 and m in "CDE") or (j == 2 and m in "CDF")
            if not active:
                txt(s, x, y, 151, 33.5, "未使用", 12, MUTED, False, "center")
                continue
            for q in range(3):
                if m == "M" and q != 1:
                    continue
                letter = ["前", "中", "后"][q] if m in "BDEF" else "中"
                xx = x + 13 + q * 43
                patch(s, xx, y + 6, 38, 22, COL[m] if letter == "中" else "#FFFFFF", COL[m], name=m + " 输入位置")
                txt(s, xx, y + 4.5, 38, 23, letter, 12, "#FFFFFF" if letter == "中" else COL[m], True, "center")
        line(s, 43, y + 35, 916, y + 35, GRID, 0.55)
    return s


def remove_slide(p, index):
    ids = p.slides._sldIdLst
    old = ids[index]
    p.part.drop_rel(old.rId)
    ids.remove(old)


def comparison(s, x, color, tag, sample, methods, scores, headline, detail, caveat):
    """Two matched columns compare values within each cohort, without a shared axis."""
    width = 405
    txt(s, x, 143, 266, 29, tag, 18, color, True)
    txt(s, x + 257, 144, 148, 28, sample, 13, NOTE, False, "right")
    line(s, x, 180, x + width, 180, color, 1.4)
    for j, (name, value) in enumerate(zip(methods, scores)):
        left = x + 224 * j
        txt(s, left, 192, 181, 28, name, 14, TEXT, False, "center")
        txt(s, left, 219, 181, 56, f"{value:.4f}", 34, color if j else INK, True, "center", name + " 平均 SSIM")
    # A native line and chevron keep the arrow independent of font fallback.
    line(s, x + 181, 249, x + 223, 249, color, 2.1)
    for offset in [-7, 7]:
        line(s, x + 215, 249 + offset, x + 223, 249, color, 2.1)
    txt(s, x, 282, width, 33, headline, 16.5, color, True, "center")
    line(s, x, 327, x + width, 327, GRID, 1)
    txt(s, x, 347, width, 28, detail, 14.5, INK)
    txt(s, x, 383, width, 28, caveat, 14.5, TEXT)


def replace_conclusion(p):
    """Retain the first 11 slides through the original transfer results."""
    assert len(p.slides) in (15, 16) and "结论" in p.slides[11].placeholders[1].text
    k = {r["arm"]: r for r in rows(TEAM / "tables/test.csv")}
    people = {(r["case"], r["arm"]): float(r["ssim"]) for r in rows(TEAM / "raw/test.csv")}
    cases = {subject for subject, arm in people if arm == "S3"}
    wins = sum(people[c, "S3"] > people[c, "C3"] for c in cases)
    assert wins == len(cases) == 4
    c3, s3, selected = [float(k[m]["ssim"]) for m in ("C3", "S3", "selected")]
    d, h2 = shown("D"), shown("H2")
    fusion, extra = delta("H2-D"), delta("D-B")
    amp1, amp2 = [measure(m, "adj_ratio") for m in ("D", "H2")]
    note = (
        "回到开头那张脑室图，轮廓看得更清楚，就能相信每一条边界吗？"
        f"KCL 用真实邻层替代重复中心层，{wins} 人的 SSIM 都提高了。再融合时只有 {k['selected']['ssim_wins']} 人继续提高。"
        f"北邮换成真实邻层，T1 的平均差为 {signed(delta('B-A')['mean'], 5)}，没有看到同样的收益。"
        f"在三层 T1 上加入 T2 和 FLAIR 后有 {extra['improved']} 人提高，区间跨零。"
        f"固定这三种输入，再把 U-Net 和残差网络的预测等权平均，平均 SSIM 提高 {signed(fusion['mean'])}，"
        f"相对 D 有 {fusion['improved']} 人提高。强边缘误差有 {delta('H2-D','edge_mae')['improved']} 人降低，但层间变化减弱。"
        f"小组原单层为 {shown('M'):.4f}，与 H2 相差 {h2-shown('M'):.4f}。两次预训练不同，只比较均值。"
        "所以我们能说整体结构更接近实测图。要判断细小边界是否属于本人，还需要在独立同人配对扫描上逐处核对。"
    )
    s = shell(
        p,
        "08    结论    /    KCL 与北邮",
        "低场 MRI 更清楚了，细节都属于本人吗？",
        "KCL 的邻层收益在北邮没有稳定复现。下方分别比较各自数据集内的平均 SSIM。",
        "整体结构更接近实测图，细小边界仍要逐处核对。下一步用独立的同人配对扫描验证。",
        "两组均为公开数据。北邮每人实测 15 层，尚未接入本组自采扫描。合成图仅供课程研究。",
        note,
    )
    remove_slide(p, 11)
    comparison(
        s,
        43,
        BLUE,
        "KCL    64 mT → 3 T",
        "4 人测试",
        ("重复中心层", "真实邻层"),
        (c3, s3),
        f"改用真实邻层，{wins} 人全部提高",
        f"再融合后，平均 SSIM 达到 {selected:.4f}。",
        f"与真实三层相比，只有 {k['selected']['ssim_wins']} 人继续提高。",
    )
    line(s, 480, 149, 480, 416, GRID, 1)
    comparison(
        s,
        512,
        TEAL,
        "北邮    0.2 T → 3 T",
        "10 人留一",
        ("三序列单模型 D", "双路融合 H2"),
        (d, h2),
        f"双路融合后，{fusion['improved']} 人全部提高",
        f"三层 T1 加入 T2 和 FLAIR，{extra['improved']} 人提高、{extra['decreased']} 人降低。",
        f"融合后，层间变化幅度比从 {amp1:.3f} 降至 {amp2:.3f}。",
    )
    check_conclusion(s)
    return s


def check_conclusion(s):
    text = " ".join(shape.text for shape in s.shapes if shape.has_text_frame)
    for key in ("KCL", "北邮", "0.5221", "0.5574", "0.5622", "0.5583", "0.5668", "0.838", "0.806", "10 人全部提高"):
        assert key in text, key
    assert "只比较均值" in s.notes_slide.notes_text_frame.text


def slide_inputs(p):
    main = delta("D-B")
    note = (
        "读图先看零线，再看每一行的圆点。横线给出按人重采样的描述区间。"
        "前两行只替换相邻层，平均差都接近零。中间一行保持真实三层不变，给模型补充 T2 和 FLAIR，"
        "有六人提高、四人降低，区间跨零。最后两行分别只加一种序列。"
        "单独加入 FLAIR 后均值更高，但直接比较 F 和 E 时区间仍跨零，不能认定哪一种序列普遍更好。"
    )
    s = shell(
        p,
        "07    北邮配对结果",
        f"加入 T2 和 FLAIR，{main['improved']} 人提高、{main['decreased']} 人降低",
        f"三层 T1 的平均 SSIM 为 {shown('B'):.4f}，三序列各取三层为 {shown('D'):.4f}。横线表示 95% 配对重采样描述区间。",
        "仅加入 FLAIR 的平均增幅较大，但它与仅加入 T2 的直接差值区间仍跨零。",
        "每行比较同一批人的两种预测。圆点在零线右侧表示平均 SSIM 提高。重采样 10,000 次。",
        note,
    )
    lines = [
        ("B-A", "T1 改用真实邻层"),
        ("D-C", "三序列改用真实邻层"),
        ("D-B", "加入 T2 和 FLAIR"),
        ("E-B", "只加 T2"),
        ("F-B", "只加 FLAIR"),
    ]
    for x, w, label in [
        (43, 230, "输入变化"),
        (267, 85, "比较"),
        (368, 308, "平均差与区间"),
        (697, 104, "SSIM 差"),
        (822, 95, "提高人数"),
    ]:
        txt(s, x, 140, w, 27, label, 13.5, NOTE, True, "left" if x == 43 else "center")
    line(s, 43, 177, 917, 177, INK)
    x_at = lambda u: 525 + float(u) * 14300
    patch(s, 43, 270, 874, 44, MINT, name="主比较 D 减 B")
    for value, label in [(-0.01, "−0.01"), (0, "0"), (0.01, "+0.01")]:
        x = x_at(value)
        line(s, x, 178, x, 406, MUTED if not value else GRID, 1.1 if not value else 0.5)
        txt(s, x - 33, 408, 66, 19, label, 11, NOTE, False, "center")
    for j, (pair, label) in enumerate(lines):
        stats = delta(pair)
        y = 200 + 46 * j
        focus = pair == "D-B"
        color = TEAL if focus else BLUE if j < 2 else VIO
        txt(s, 48, y - 16, 213, 31, label, 14.5, INK, focus)
        txt(s, 267, y - 16, 85, 31, pair.replace("-", " − "), 14, color, True, "center")
        line(s, x_at(stats["ci_low"]), y, x_at(stats["ci_high"]), y, color, 2.2)
        for field in ("ci_low", "ci_high"):
            x = x_at(stats[field])
            line(s, x, y - 5, x, y + 5, color, 1.4)
        patch(s, x_at(stats["mean"]) - 5, y - 5, 10, 10, color, round=True, name=pair + " 平均差")
        txt(s, 697, y - 16, 104, 31, signed(stats["mean"]), 15, color, True, "center")
        txt(s, 822, y - 16, 95, 31, stats["improved"] + " / 10", 14.5, INK, focus, "center")
        line(s, 43, y + 23, 917, y + 23, GRID, 0.6)
    return s


def slide_edges(p):
    note = (
        "这一页固定比较 D 和 B。每行的色块只表示改善人数，不对应具体受试者。"
        "从整体平均误差看，加入辅助序列后误差略低。单独看实测图的强边缘，平均误差几乎不变，只有四人降低。"
        "相邻两层的差分误差有八人降低，但层间起伏的幅度比也降低了。"
        "如果把相邻层都变得更平滑，差分误差也可能变小，因此要同时看边缘和幅度。"
    )
    s = shell(
        p,
        "07    北邮结构复核",
        "平均误差略低，强边缘有几人改善？",
        "固定比较三层 T1（B）和三序列各三层（D）。下列三项误差越低越好，每个实心圆代表一人改善。",
        "强边缘误差几乎不变。层间差分误差下降，也可能伴随过度平滑。",
        "层间变化幅度比是预测与实测的层间变化幅度之比，越接近 1 越好。圆点只表示人数。",
        note,
    )
    for x, w, label in [
        (43, 185, "误差指标"),
        (236, 115, "B"),
        (368, 115, "D"),
        (496, 126, "平均差 D − B"),
        (641, 275, "误差降低人数"),
    ]:
        txt(s, x, 144, w, 28, label, 14, NOTE, True, "left" if x == 43 else "center")
    line(s, 43, 183, 917, 183, INK)
    for j, (field, label) in enumerate([("mae", "整体 MAE"), ("edge_mae", "强边缘 MAE"), ("adj_diff_mae", "层间差分 MAE")]):
        y = 215 + 61 * j
        stat = delta("D-B", field)
        count = int(stat["improved"])
        color = WARM if float(stat["mean"]) > 0 else TEAL
        txt(s, 44, y - 18, 180, 36, label, 15.5, INK, True)
        for x, m in [(236, "B"), (368, "D")]:
            txt(s, x, y - 18, 115, 36, f"{measure(m,field):.6f}", 15, TEXT, False, "center")
        txt(s, 496, y - 18, 126, 36, signed(stat["mean"], 6), 15.5, color, True, "center")
        for i in range(10):
            patch(
                s,
                656 + 19 * i,
                y - 6,
                12,
                12,
                color if i < count else None,
                color if i < count else MUTED,
                round=True,
                name=label + (" 降低" if i < count else " 未降低"),
            )
        txt(s, 850, y - 18, 66, 36, f"{count} / 10", 14.5, color, True, "right")
        line(s, 43, y + 30, 917, y + 30, GRID, 0.7)
    txt(
        s,
        43,
        382,
        875,
        40,
        f"层间变化幅度比从 {measure('B','adj_ratio'):.3f} 降至 {measure('D','adj_ratio'):.3f}，预测的层间变化比实测更弱。",
        15.5,
        INK,
        True,
    )
    return s


def slide_fusion(p):
    stat = delta("H2-D")
    note = (
        "我们把小组用过的残差网络移到北邮，D 和 R9 在同一留出折上分别预测。"
        "H2 直接平均两路预测。H4 再加入两路镜像后还原的预测。原先重点关注 H4，但本次观测中 H2 的均值最高。"
        "H2 相对 D 的十人都有提高，强边缘误差有九人下降，层间起伏则弱了一些。"
        "右表最后一列越接近 1 越好。和小组单层 M 仅比较两次实验的均值。后续还需要独立验证。"
    )
    s = shell(
        p,
        "07    补充实验  /  双路融合",
        "两路直接平均，10 人的 SSIM 都比 D 高",
        "H2 平均三序列 U-Net（D）与残差网络（R9）的预测。H4 另加入两路镜像还原结果。",
        f"小组单层 M 的平均 SSIM 为 {shown('M'):.4f}，H2 为 {shown('H2'):.4f}。两次实验仅比较均值，相差 {shown('H2')-shown('M'):.4f}。",
        "H4 为预先指定的增强候选，H2 为预列对照。幅度比越接近 1 越好。PSNR 单位为 dB。",
        note,
    )
    txt(s, 43, 147, 338, 27, "H2 相对 D 的平均 SSIM 变化", 15, INK, True)
    txt(s, 41, 179, 340, 72, signed(stat["mean"]), 42, TEAL, True)
    txt(s, 43, 258, 326, 26, "95% 配对重采样描述区间", 13, NOTE)
    txt(s, 43, 286, 324, 29, f"［{signed(stat['ci_low'])}，{signed(stat['ci_high'])}］", 16.5, TEXT, True)
    line(s, 43, 331, 342, 331, GRID)
    txt(s, 43, 346, 329, 29, "10 人的 SSIM 提高", 15.5, TEAL, True)
    txt(s, 43, 384, 329, 29, "9 人的强边缘 MAE 降低", 15.5, TEAL, True)
    line(s, 370, 150, 370, 418, GRID)
    fields = [(391, 77, "方法"), (466, 106, "SSIM ↑"), (584, 103, "PSNR ↑"), (698, 105, "MAE ↓"), (813, 99, "幅度比")]
    for j, (x, width, label) in enumerate(fields):
        txt(s, x, 146, width, 28, label, 13.5, NOTE, True, "left" if not j else "right")
    line(s, 389, 183, 917, 183, INK)
    for i, m in enumerate(("D", "R9", "H2", "H4")):
        y = 184 + i * 46
        if m == "H2":
            patch(s, 389, y, 528, 45, MINT, name="双路等权")
        values = (
            m,
            f"{shown(m):.4f}",
            f"{shown(m,'psnr'):.2f}",
            f"{shown(m,'mae'):.4f}",
            f"{measure(m,'adj_ratio'):.3f}",
        )
        for j, (x, width, _) in enumerate(fields):
            txt(
                s,
                x,
                y + 1,
                width,
                42,
                values[j],
                15,
                TEAL if m == "H2" else INK,
                m == "H2" or not j,
                "left" if not j else "right",
            )
        line(s, 389, y + 45, 917, y + 45, GRID, 0.7)
    txt(s, 390, 383, 530, 32, "加入镜像后，平均 SSIM 略降，层间变化也更弱。", 14.5, TEXT)
    return s


def save(p, path, count):
    p.save(path)
    saved = Presentation(path)
    assert len(saved.slides) == count
    check_conclusion(saved.slides[-1])
    for s in list(saved.slides)[-5:]:
        assert s.has_notes_slide and len(s.notes_slide.notes_text_frame.text) >= 100
        for shape in s.shapes:
            assert 0 <= shape.left <= shape.left + shape.width <= p.slide_width
            assert 0 <= shape.top <= shape.top + shape.height <= p.slide_height
    print(path)


def build(output):
    """Build the full group deck and its five-slide supplement without changing the original."""
    p = Presentation(ORIG)
    if len(p.slides) != 12 or "0.2 T" not in p.slides[10].shapes.title.text:
        raise ValueError("Expected the original twelve-slide subject-fidelity deck")
    output.mkdir(exist_ok=True, parents=True)
    slide_design(p)
    slide_inputs(p)
    slide_edges(p)
    slide_fusion(p)
    replace_conclusion(p)
    props = p.core_properties
    props.author = "智能医学影像技术实验小组"
    props.last_modified_by = "课程实验"
    props.title = "跨场强脑 MRI 合成 · KCL 与北邮实验"
    props.subject = "64 mT 与 0.2 T 到 3 T 的脑 MRI 合成"
    props.comments = ""
    props.language = "zh-CN"
    save(p, output / "group-16.pptx", 16)
    for index in range(10, -1, -1):
        remove_slide(p, index)
    props.title = "北邮多序列、双路融合与小组结论"
    save(p, output / "briefing.pptx", 5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=EXT / "work/briefing")
    build(parser.parse_args().output_dir)
