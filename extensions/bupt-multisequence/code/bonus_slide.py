"""An optional fourth, editable slide documenting the extra fusion run and the cost in through-plane amplitude."""
from deck import *


def add(p):
    note = (
        "我们把小组在 KCL 尝试过的双路融合移到北邮，用同一折的三序列 U-Net 和残差网络 R9。"
        "H2 直接平均两路预测，H4 还加入两路镜像后翻回来的预测。评分前我们重点关注 H4，结果却是 H2 的平均 SSIM 最高。"
        f"看左图，刚才的 P05 也提高了 {pair('BUPT005','H2-D'):.4f}。这一次比较的基准是 D。"
        f"全部 {win('H2-D')} 人的 SSIM 都提高，{win('H2-D','edge_mae')} 人的强边缘误差降低。"
        f"如果看小组最初的单层基线，平均 SSIM 从 {shown('M'):.4f} 到 {avg('H2'):.4f}，差值约为 {signed(vs_group('H2'))}。"
        "看表格最后一列，预测层间变化幅度与参考的比值从 0.838 降至 0.806，说明层与层之间的变化更弱了。"
        "此外，背景残余信号增多。即使结构相似度提高了，个体边界是否和实测图一致，仍然要逐处核对。"
    )
    s = shell(
        p,
        "07    补充实验  /  双路融合",
        "两路直接平均，10 人的 SSIM 都比 D 高",
        "H2 是 D 与残差网络 R9 的等权平均。H4 还加入两路的镜像还原，平均 SSIM 反而略低。",
        f"与小组单层 M 相比，平均 SSIM 从 {shown('M'):.4f} 升至 {avg('H2'):.4f}，相差 {signed(vs_group('H2'))}。",
        "左图比较 H2 和 D。相对 D，9 人强边缘误差降低，但层间变化减弱。幅度比越接近 1 越好。",
        note,
    )
    vals = vector("H2-D")
    txt(s, 43, 140, 392, 26, "每人的 SSIM 变化   /   H2 − D", 14, INK, True)
    line(s, 104, 178, 104, 419, MUTED, 0.9)
    for j, si in enumerate(IDS):
        y = 190 + j * 24
        u = vals[j]
        xx = 104 + u / 0.02 * 254
        txt(s, 44, y - 11, 48, 20, short(si), 11.5, TEXT)
        line(s, 104, y, xx, y, TEAL, 2.7)
        patch(s, xx - 4, y - 4, 8, 8, TEAL, round=True, name=short(si) + " 的差")
        txt(s, 357, y - 11, 65, 20, signed(u), 12, TEAL, True, "right")
    line(s, 452, 151, 452, 427, GRID, 1)
    for j, label in enumerate(["方法", "SSIM ↑", "PSNR ↑", "MAE ↓", "幅度比"]):
        txt(
            s,
            [475, 554, 660, 759, 851][j],
            144,
            [67, 85, 76, 72, 68][j],
            27,
            label,
            12.5,
            NOTE,
            True,
            "left" if not j else "right",
        )
    line(s, 472, 179, 919, 179, INK)
    for i, m in enumerate(["D", "R9", "H2", "H4"]):
        y = 181 + 42 * i
        if m == "H2":
            patch(s, 472, y, 449, 41, MINT)
        for j, t in enumerate([m, *table3(m), f"{avg(m,'adj_ratio'):.3f}"]):
            txt(
                s,
                [475, 554, 660, 759, 851][j],
                y + 1,
                [67, 85, 76, 72, 68][j],
                37,
                t,
                13.5,
                TEAL if m == "H2" else INK,
                m == "H2" or j == 0,
                "left" if not j else "right",
            )
        line(s, 472, y + 41, 919, y + 41, GRID, 0.6)
    txt(s, 475, 360, 441, 25, "H2 比 D 平均提高 0.0085 SSIM", 15.5, TEAL, True)
    txt(s, 475, 391, 441, 24, "95% 配对重采样描述区间 " + ci("H2-D"), 12.5, TEXT)
    return s


def main():
    p = Presentation(SLIDES / "小组汇报_合并版15页.pptx")
    assert len(p.slides) == 15
    s = add(p)
    lst = p.slides._sldIdLst
    end = list(lst)[14]
    lst.remove(end)
    lst.append(end)
    # The three-slide version closes on its own. Here we hand off to the extra slide.
    notes = p.slides[13].notes_slide.notes_text_frame
    assert "作为独立补充" in notes.text
    notes.text = notes.text.split("作为独立补充")[0] + "这说明平均分会掩盖局部退步。接下来固定三种低场输入，换一个问题。把两种网络的预测取平均，能否减小这些误差？"
    path = SLIDES / "小组汇报_含增强16页.pptx"
    p.save(path)
    q = Presentation(path)
    assert len(q.slides) == 16 and "两路直接平均" in q.slides[14].shapes.title.text
    verify(path, 16)
    for n, el in enumerate(list(lst)):
        if n != 14:
            p.part.drop_rel(el.rId)
            lst.remove(el)
    path = SLIDES / "双路融合_备选1页.pptx"
    p.save(path)
    q = Presentation(path)
    assert (
        len(q.slides) == 1 and q.slides[0].notes_slide.notes_text_frame.text == s.notes_slide.notes_text_frame.text
    )
    (SLIDES / "双路融合_讲稿.md").write_text("# 双路融合补充页\n\n" + s.notes_slide.notes_text_frame.text + "\n")
    print("Verified 16-slide and single-slide decks.")


if __name__ == "__main__":
    main()
