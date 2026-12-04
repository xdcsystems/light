# -*- coding: utf-8 -*-
# Usage: python3 tools/night_survey.py [--band] [--glob 'dataset_night/cal_*.ppm']
# Brightness survey of the night calibration frames (mean, p1, p50, p99 of luma), darkest first.
# --band: only the visible letterbox band, rows 140..500 (lb_top=140, lb_h=360), every 2nd row/column
# (the former tools/night_survey_band.py); without it the whole frame, every 4th row/column.
import argparse, glob
import numpy as np
from PIL import Image

BAND_TOP, BAND_BOT = 140, 500   # lb_top=140, lb_h=360 из ридми

p = argparse.ArgumentParser()
p.add_argument('--band', action='store_true', help='visible letterbox band only (rows 140..500)')
p.add_argument('--glob', default='dataset_night/cal_*.ppm')
a = p.parse_args()

stats = []
for path in sorted(glob.glob(a.glob)):
    l = np.asarray(Image.open(path).convert('L'), dtype=np.float32)
    # читаем с прореживанием (полоса: каждая 2-я строка/столбец, кадр: каждая 4-я), точности хватает
    g = l[BAND_TOP:BAND_BOT][::2, ::2] if a.band else l[::4, ::4]
    stats.append((path.split('/')[-1], g.mean(),
                  np.percentile(g, 1), np.percentile(g, 50), np.percentile(g, 99)))
assert stats, 'под паттерн ничего не нашлось: ' + a.glob

stats.sort(key=lambda s: s[1])
print('имя         средняя  p1   p50  p99   ' + ('(видимая полоса, 0..255)' if a.band else '(яркость 0..255)'))
for name, mean, p1, p50, p99 in stats:
    print(f'{name}  {mean:6.1f}  {p1:4.0f}  {p50:4.0f}  {p99:4.0f}')

m = np.array([s[1] for s in stats])
print()
print(f'средняя по {"полосе" if a.band else "набору"}: {m.mean():.1f}, min {m.min():.1f}, max {m.max():.1f}')
print('самые тёмные 10:', [s[0] for s in stats[:10]])
print('самые светлые 5:', [s[0] for s in stats[-5:]])
