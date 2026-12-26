"""Render a paired, publication-scale T1 comparison directly from the frozen test data."""
import csv
import json
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import colormaps

from figures100 import BASE, RESULTS, OUT, METHODS, common_crop, fonts, panels

INK = '#142533'
MUTED = '#4B6070'
TEAL = '#00695E'
LINE = '#A0B1BB'
SCALE = 0.40
MAP = colormaps['inferno']
COLUMNS = ('A', 'B', 'C', 'D')
CAPTIONS = ['低场输入', '3 T 参考', *(METHODS[m] for m in COLUMNS)]
SIZE, GAP = 390, 10
BLOCK = 6 * (SIZE + GAP) - GAP
ORIGINS = (114, 114 + BLOCK + 78)
WIDTH = ORIGINS[1] + BLOCK + 24
TOP, STRIDE = 197, 480
END = TOP + 4 * STRIDE - 6
HEIGHT = END + 165


def read_subjects():
    """The panels use exactly split['test'] order, as exported by run100.py."""
    ids = json.loads((BASE.parents[1] / 'splits/kcl_v1.json').read_text())['test']
    freeze = json.loads((RESULTS/'freeze.json').read_text())
    with (RESULTS/'subjects.csv').open(encoding='utf-8-sig', newline='') as f:
        data = [r for r in csv.DictReader(f) if r['seq'] == 'T1' and r['checkpoint'] == 'best']
    if len(data) != 20 or len(set(ids)) != 4:
        raise ValueError('Expected four test subjects and five estimates per subject')
    out = {}
    for method in ('I', *COLUMNS):
        subset = [r for r in data if r['method'] == method]
        epoch = 0 if method == 'I' else int(freeze['validation'][method]['epoch'])
        if [r['subject'] for r in subset] != ids or any(int(r['epoch']) != epoch for r in subset):
            raise ValueError(f'Inconsistent export for {method}')
        for i, row in enumerate(subset):
            out[i,method] = {k: float(row[k]) for k in ('ssim', 'mae')}
    if not all(np.isfinite(x) for pair in out.values() for x in pair.values()):
        raise ValueError('Non-finite metric')
    return out


def make_figure():
    images = panels(RESULTS/'panels.npz')
    scores = read_subjects()
    crop = common_crop(images, 'T1')
    paths = fonts()
    canvas = Image.new('RGB', (WIDTH, HEIGHT), 'white')
    draw = ImageDraw.Draw(canvas)

    @lru_cache(None)
    def face(pts, bold):
        return ImageFont.truetype(paths['bold' if bold else 'normal'], pts)

    def label(x, y, value, pts, color=INK, bold=False, max_width=None, anchor='mm'):
        font = face(pts, bold)
        if max_width and draw.textlength(value, font=font) > max_width:
            raise ValueError(f'Label wider than cell: {value}')
        draw.text((x, y), value, font=font, fill=color, anchor=anchor)

    label(ORIGINS[0] + BLOCK//2, 48, 'T1 加权图像与结构相似性', 60, bold=True)
    label(ORIGINS[1] + BLOCK//2, 48, '绝对误差分布与平均绝对误差', 60, bold=True)
    mid = ORIGINS[1]-39
    for yy in range(14, END - 10, 30):
        draw.line((mid, yy, mid, yy+15), fill=MUTED, width=4)
    for section, left in enumerate(ORIGINS):
        draw.line((left, 105, left + BLOCK, 105), fill=INK, width=4)
        headers = ['有效掩膜', '低场输入', *CAPTIONS[2:]] if section else CAPTIONS
        for j, title in enumerate(headers):
            label(left + j*(SIZE + GAP) + SIZE//2, 150, title, 49, bold=True, max_width=SIZE)
    for i in range(4):
        top = TOP + i * STRIDE
        label(52, top + SIZE//2, f'{i+1:02}', 50, MUTED, True)
        target = images['y_T1'][i][crop]
        foreground = images['mask_T1'][i][crop]
        for side, left in enumerate(ORIGINS):
            key, stat = ('mae', 'MAE') if side else ('ssim', 'SSIM')
            optimum = (min if side else max)(scores[i,m][key] for m in ('I', *COLUMNS))
            items = (('mask_T1', 'I') if side else ('I', 'y_T1')) + COLUMNS
            for j, method in enumerate(items):
                x = left + j*(SIZE + GAP)
                a = images['x_T1' if method == 'I' else method][i][crop]
                is_mask = method == 'mask_T1'
                if side and not is_mask:
                    pixels = MAP(np.minimum(np.abs(a - target)/SCALE, 1.), bytes=True)[..., :3].copy()
                    pixels[~foreground] = 0
                    tile = Image.fromarray(pixels)
                else:
                    tile = Image.fromarray(np.rint(a*255.).astype('uint8')).convert('RGB')
                resample = Image.Resampling.NEAREST if is_mask else Image.Resampling.BILINEAR
                canvas.paste(tile.resize((SIZE, SIZE), resample), (x, top))
                center, y = x + SIZE//2, top + SIZE + 39
                if (i, method) in scores:
                    val = scores[i,method][key]
                    best = (val == optimum)
                    label(center, y, f'{stat} {val:.4f}', 46, TEAL if best else INK, best, SIZE)
                else:
                    label(center, y, '评价区域' if is_mask else '实测影像', 43, MUTED, max_width=SIZE)
    draw.line((ORIGINS[0], END, WIDTH-24, END), fill=LINE, width=3)
    label(ORIGINS[0], END+47, '灰度范围 0 至 1。每行对应同一受试者的中间有效层。', 44,
          MUTED, anchor='lm')
    label(ORIGINS[0], END+113, '数值按全部有效层计算，绿色粗体标出该行最优值。', 44,
          TEAL, anchor='lm')
    x0 = ORIGINS[1]+472
    x1 = WIDTH-148
    label(ORIGINS[1]+5, END+56, '绝对误差', 48, INK, True, anchor='lm')
    ramp = MAP(np.linspace(0., 1., x1-x0+1), bytes=True)[None, :, :3]
    canvas.paste(Image.fromarray(np.repeat(ramp, 45, axis=0)), (x0, END+33))
    for index in range(5):
        x = x0 + (x1-x0)*index//4
        draw.line((x, END+78, x, END+90), fill=INK, width=3)
        label(x, END+123, ('≥' if index==4 else '') + f'{index*SCALE/4:.2f}', 43, MUTED)
    OUT.mkdir(exist_ok=True, parents=True)
    dest = OUT/'T1_comparison.png'
    canvas.save(dest, dpi=(470, 470), optimize=True)
    print(dest, canvas.size, 'Crop:', crop)


if __name__ == '__main__':
    make_figure()
