# -*- coding: utf-8 -*-
# Usage: python3 tools/visualize.py --model M.rknn IMG [--out OUT.jpg]
# Draws the RKNNLite oracle detections (tools/postprocess.py decode) on one model-input frame.
# OUT defaults to build/visualize/pred_<IMG stem>.jpg (regenerable output, build/ is disposable).
# The former tools/visualize_n2.py is: IMG = dataset_mix/n2_cal_0040.ppm.
import argparse, os, sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, 'tools')
from postprocess import decode_outputs
from rknnlite.api import RKNNLite

p = argparse.ArgumentParser()
p.add_argument('--model', required=True, help='e.g. artifacts/archive_models/yolov5s_relu_int8_v2.rknn (the model these frames were checked with)')
p.add_argument('img', help='e.g. dataset_mix/n1_cal_0000.ppm')
p.add_argument('--out', help='default: build/visualize/pred_<IMG stem>.jpg')
a = p.parse_args()
out = a.out or os.path.join('build', 'visualize', 'pred_' + os.path.splitext(os.path.basename(a.img))[0] + '.jpg')
os.makedirs(os.path.dirname(out) or '.', exist_ok=True)

img = Image.open(a.img).convert('RGB')
arr = np.expand_dims(np.array(img), 0)
rk = RKNNLite(); rk.load_rknn(a.model); rk.init_runtime()
outs = rk.inference(inputs=[arr])
dets = decode_outputs([o[0] for o in outs])
d = ImageDraw.Draw(img)
for x1, y1, x2, y2, s, c in dets:
    d.rectangle([x1, y1, x2, y2], outline='red', width=3)
    d.text((x1, max(0, y1 - 14)), f'cls {int(c)} {s:.2f}', fill='red')
img.save(out, quality=90)
print('сохранено:', out + ', детекций:', len(dets))
