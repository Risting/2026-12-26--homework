"""Build the classroom deck with local cases and the shared group conclusion."""
import io
import hashlib
import zipfile

from pptx import Presentation
from pptx.util import Pt

from insights import *
from figures_cases import display_gain, gain, select_roi
from briefing import ORIG, line, txt, patch, shell, slide_design, replace_conclusion, check_conclusion


def image(s, x, y, w, h, im, name):
    f = io.BytesIO()
    im.save(f, format="PNG")
    f.seek(0)
    z = s.shapes.add_picture(f, Pt(x), Pt(y), Pt(w), Pt(h))
    z.name = name
    z._element.nvPicPr.cNvPr.set("descr", name)
    return z


def slide_result(p):
    title = f"三序列相比三层 T1，{win('D-B')} 人提高，平均差为 {signed(diff('D-B'))}"
    lead = f"只加 T2 的平均差为 {signed(diff('E-B'))}，只加 FLAIR 为 {signed(diff('F-B'))}。两者都与 B 比。"
    note = (
        f"右表第一行是小组单层结果。D 相对它的平均 SSIM 高 {vs_group('D'):.4f}。左图每行是一位受试者，比较的是同样读取三层的 D 和 B。SSIM 的平均差是 {signed(diff('D-B'))}，"
        f"有 {win('D-B')} 人方向为正。95% 配对重采样描述区间为 {ci()}。PSNR 相差 {signed(diff('D-B','psnr'),2)} 分贝，"
        f"MAE 相差 {signed(diff('D-B','mae'))}，强边缘 MAE 相差 {signed(diff('D-B','edge_mae'),6)}。"
        f"从只有 T1 的 A 到 B，邻层带来的变化是 {signed(diff('B-A'))}。从 C 到 D 则是 {signed(diff('D-C'))}。"
        f"交互项约为 {signed(diff('interaction'),5)}。实验四中只加 T2 有 {win('E-B')} 人提高，只加 FLAIR 有 {win('F-B')} 人提高。"
        "十折的训练集相互重叠，这些数字只能说明本批公开数据上的表现。"
    )
    s = shell(
        p,
        "07    北邮配对结果",
        title,
        f"三层 T1 的平均 SSIM 为 {avg('B'):.4f}，三序列三层为 {avg('D'):.4f}。左图正差表示加入辅助序列后提高。",
        lead,
        f"按人等权。D 减 B 的 95% 配对重采样描述区间为 {ci()}，共 10,000 次重采样。",
        note,
    )
    txt(s, 43, 143, 375, 23, "每人的 SSIM 变化   /   D − B", 14.5, INK, True)
    v = vector()
    mn = min(float(v.min()), -0.001)
    mx = max(float(v.max()), 0.001)
    left, right = 106, 367
    xx = lambda z: left + (z - mn) / (mx - mn) * (right - left)
    x0 = xx(0)
    line(s, x0, 181, x0, 417, MUTED, 1.15)
    for j, si in enumerate(IDS):
        y = 193 + j * 23.1
        u = v[j]
        c = TEAL if u >= 0 else WARM
        txt(s, 44, y - 11, 53, 20, short(si), 11.5, TEXT)
        line(s, x0, y, xx(u), y, c, 2.7)
        patch(s, xx(u) - 4.1, y - 4.1, 8.2, 8.2, c, round=True, name=short(si) + " 的差")
        txt(s, 373, y - 11, 69, 20, signed(u), 12, c, True, "right")
    txt(s, x0 - 10, 162, 20, 18, "0", 10.5, NOTE, False, "center")
    line(s, 461, 150, 461, 419, GRID, 0.9)
    hx = [477, 683, 802, 910]
    for j, k in enumerate(["方法", "SSIM ↑", "PSNR ↑", "MAE ↓"]):
        txt(
            s,
            hx[j] if not j else hx[j] - 86,
            146,
            112 if j == 0 else 86,
            24,
            k,
            12.5,
            NOTE,
            True,
            "left" if not j else "right",
        )
    line(s, 475, 180, 917, 180, INK, 0.85)
    for i, (m, name) in enumerate([("M", "小组单层"), ("B", "三层 T1"), ("D", "三序列"), ("E", "加 T2"), ("F", "加 FLAIR")]):
        y = 183 + 44 * i
        if m in "BD":
            patch(s, 474, y, 444, 43, ICE if m == "B" else MINT)
        for j, k in enumerate([m + "   " + name, *shown3(m)]):
            txt(
                s,
                hx[j] if not j else hx[j] - 88,
                y + 2,
                131 if not j else 88,
                38,
                k,
                13.5,
                COL[m] if not j else INK,
                not j or m in "BD",
                "left" if not j else "right",
            )
        line(s, 475, y + 43.5, 918, y + 43.5, GRID, 0.6)
    txt(s, 477, 408, 435, 20, "M 取自小组原表。各项按 10 人等权平均，PSNR 单位为 dB。", 10.5, NOTE)
    return s


def slide_case(p):
    h = examples["min"]
    sid = short(h)
    y, m, z = label(h)
    dg = pair(h)
    v = cut(h, "D", 8) - cut(h, "B", 8)
    vals = select_roi(h)
    improve = vals[0]["gain"]
    worse = vals[1]["gain"]
    note = (
        f"按事先确定的规则，选 D 减 B 的整人差值最小者 {sid}，统一取第 8 层。整人的 SSIM 差为 {signed(dg)}，"
        f"第 8 层差为 {signed(v)}。这两个值按各自的有效窗口计算。误差差值图中青色表示 D 更接近参考，橙色表示 B 更接近参考。"
        f"选取有效覆盖超过 99.5% 的 48 像素方窗，局部平均误差减少量最多是 {signed(improve)}，最少是 {signed(worse)}。局部窗口是事后的定位示例，不能代表整体。"
        f"在全部 10 人中，D 的强边缘 MAE 相对 B {verb('D-B','edge_mae')}，层间差分 MAE {verb('D-B','adj_diff_mae')}。"
        f"作为独立补充，我们复用了小组的残差网络，用 D 和 R9 各自原图与镜像还原结果等权融合。预先指定增强候选 H4 的平均 SSIM 为 {avg('H4'):.4f}，"
        f"PSNR 为 {avg('H4','psnr'):.2f} 分贝。仅原方向等权的 H2 为 0.5668，对比 D 的 10 人中有 10 人提高，整人强边缘误差有 9 人降低。增强结果不能单独归因于某种输入。最后仍要回到组内报告提出的个体结构问题。"
    )
    s = shell(
        p,
        "07    局部误差复核",
        f"回看 {sid}，哪些位置的误差反而变大了？",
        f"这位受试者的 D 减 B 差值最小。整人 SSIM 差为 {signed(dg)}，第 8 层为 {signed(v)}。",
        f"青色区域误差减小，橙色区域误差增大。强边缘 MAE 仅 {win('D-B','edge_mae')} 人降低。",
        "同一层面和显示范围。差值为 B 的绝对误差减 D 的绝对误差，色标截断至 ±0.15。仅在有效区比较。",
        note,
    )
    for j, (title, arr, c) in enumerate(
        [
            ("B   仅 T1", pred(h, "B")[7], BLUE),
            ("D   三序列", pred(h, "D")[7], TEAL),
            ("实测 3 T", y[7], INK),
            ("绝对误差差值", display_gain(gain(h, 7), m[7]), INK),
        ]
    ):
        x = 43 + 221 * j
        txt(s, x, 144, 210, 24, title, 15, c, True, "center")
        image(s, x, 177, 210, 210, normim(arr), sid + " 第 8 层 " + title)
    for i, k in enumerate(["B", "D"]):
        txt(s, 43 + 221 * i, 390, 210, 28, f"本层 SSIM   {cut(h,k,8):.4f}", 12.5, COL[k], True, "center")
    txt(s, 485, 390, 210, 28, "配准后的参考图", 12.5, NOTE, False, "center")
    from figures_cases import DIVERGE

    scale = DIVERGE(np.linspace(0, 1, 256))[None, :, :3]
    image(s, 713, 396, 195, 8, normim(scale.repeat(8, 0)), "绝对误差差值色标")
    for x, t in [(700, "−0.15"), (793, "0"), (876, "0.15")]:
        txt(s, x, 404, 38, 16, t, 10, NOTE, False, "center")
    return s


def blank_props(p):
    props = p.core_properties
    props.author = "智能医学影像技术实验小组"
    props.last_modified_by = "课程实验"
    props.title = "北邮 0.2 T 到 3 T 多序列对照"
    props.subject = "跨场强脑 MRI 合成"
    props.comments = ""
    props.keywords = "MRI, 0.2 T, 3 T, T1"
    props.language = "zh-CN"


def verify(path, count):
    p = Presentation(path)
    assert len(p.slides) == count
    subset = list(p.slides)[11:] if count >= 15 else list(p.slides)
    for s in subset:
        assert s.has_notes_slide and len(s.notes_slide.notes_text_frame.text) > 120
        for ob in s.shapes:
            assert -1 <= ob.left.pt <= 960 and -1 <= ob.top.pt <= 540
            assert ob.left.pt + ob.width.pt < 961 and ob.top.pt + ob.height.pt < 541, (
                ob.name,
                ob.left.pt,
                ob.width.pt,
            )
    if count >= 15:
        check_conclusion(p.slides[-1])

        def sig(slide):
            return [
                (
                    ob.name,
                    getattr(ob, "text", ""),
                    hashlib.sha256(ob.image.blob).hexdigest() if hasattr(ob, "image") else None,
                )
                for ob in slide.shapes
            ]

        old = list(Presentation(ORIG).slides)
        new = list(p.slides)
        for o, n in zip(old[:11], new[:11]):
            assert sig(o) == sig(n)
            assert o.notes_slide.notes_text_frame.text == n.notes_slide.notes_text_frame.text
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None and len(set(z.namelist())) == len(z.namelist())
        assert not any(b'TargetMode="External"' in z.read(x) for x in z.namelist() if x.endswith(".rels"))
    print(path.name, len(p.slides), "verified")


def main():
    p = Presentation(ORIG)
    assert len(p.slides) == 12
    slides = [slide_design(p), slide_result(p), slide_case(p)]
    notes = ["# 北邮扩展三页讲稿", ""]
    for i, s in enumerate(slides):
        notes += ["## 第 %d 页　%s" % (i + 1, s.placeholders[0].text), "", s.notes_slide.notes_text_frame.text, ""]
    (SLIDES / "三页讲稿.md").write_text("\n".join(notes))
    lst = p.slides._sldIdLst
    replace_conclusion(p)
    blank_props(p)
    p.core_properties.title = "跨场强脑 MRI 合成 · KCL 与北邮实验"
    (SLIDES / "共同结论_讲稿.md").write_text(
        "# KCL 与北邮共同结论\n\n" + p.slides[-1].notes_slide.notes_text_frame.text + "\n", encoding="utf-8"
    )
    merged = SLIDES / "小组汇报_合并版15页.pptx"
    p.save(merged)
    verify(merged, 15)
    for idx, el in enumerate(list(lst)):
        if not 11 <= idx <= 13:
            p.part.drop_rel(el.rId)
            lst.remove(el)
    part = SLIDES / "北邮补充_3页.pptx"
    p.save(part)
    verify(part, 3)


if __name__ == "__main__":
    main()
