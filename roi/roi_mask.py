"""Data-driven static ROI mask on the 38x68 DINOv2 patch grid (952x532 input, 14 px patches).
Coverage = fraction of the 5000 synthetic frames in which any labelled instance (people, belts, phone, bottles,
suitcase, baby seat, ...) touches the patch. Writes runs/roi/cover.npy and overlays of candidate masks
(coverage > 0 dilated by d patches) on real photos and synthetic frames.
usage: roi_mask.py"""
import os
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation

P = Path(os.environ.get("ISU_ROOT", "."))
OUT = P / "runs/roi"; OUT.mkdir(parents=True, exist_ok=True)
GW, GH = 68, 38
segs = sorted((P / "data_ext/instance_seg").glob("sample_*_instance_seg.png"))
cmap = json.load(open(P / "data_ext/instance_seg/instance_seg_class_map.json"))
FG = [c["color_rgb"] for c in cmap if c["name"] not in ("background", "car_interior", "exterior")]
print("foreground classes", [c["name"] for c in cmap if c["color_rgb"] in FG], flush=True)
cover = np.zeros((GH, GW), np.float64)
for i, p in enumerate(segs):
    a = np.asarray(Image.open(p).convert("RGB").resize((952, 532), Image.NEAREST), dtype=np.int16)
    fg = np.zeros(a.shape[:2], bool)                           # labelled instances + seats (not interior/exterior)
    for c in FG:
        fg |= np.abs(a - np.array(c)).sum(-1) <= 6
    cover += fg.reshape(GH, 14, GW, 14).any(axis=(1, 3))
    if i % 1000 == 0:
        print("seg", i, flush=True)
cover /= len(segs)
np.save(OUT / "cover.npy", cover)
print("frames", len(segs), "patches with any coverage", int((cover > 0).sum()), "of", GH * GW, flush=True)
for thr in (0, 0.001, 0.005, 0.01):
    for d in (0, 1, 2, 3):
        m = binary_dilation(cover > thr, iterations=d) if d else cover > thr
        print(f"thr {thr} dilate {d}: keep {int(m.sum())} patches = {m.sum() / (GH * GW):.2f} -> tokens {int(m.sum()) + 1}",
              flush=True)
# rows/cols profile (where is nothing ever?)
print("row coverage max:", np.round(cover.max(1), 3).tolist(), flush=True)
print("col coverage max:", np.round(cover.max(0), 3).tolist(), flush=True)


def overlay(img_path, m, out):
    im = Image.open(img_path).convert("RGB").resize((952, 532), Image.BICUBIC)
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); dr = ImageDraw.Draw(ov)
    for y in range(GH):
        for x in range(GW):
            if not m[y, x]:
                dr.rectangle([x * 14, y * 14, x * 14 + 13, y * 14 + 13], fill=(255, 0, 255, 150))
    Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB").save(out, quality=85)


m = binary_dilation(cover > 0, iterations=1)
sel_real = [0, 4, 7, 12, 18, 24, 26, 29]
tiles = [P / f"data/real/sample_{i:05d}_real.jpg" for i in sel_real]
tiles += [P / f"data_ext/images/sample_{i:04d}_sim.png" for i in (0, 1, 2, 3)]
ims = []
for k, t in enumerate(tiles):
    overlay(t, m, OUT / f"ov_{k}.jpg"); ims.append(Image.open(OUT / f"ov_{k}.jpg").resize((476, 266)))
grid = Image.new("RGB", (476 * 4, 266 * 3))
for k, im in enumerate(ims):
    grid.paste(im, ((k % 4) * 476, (k // 4) * 266))
grid.save(OUT / "overlay_grid.jpg", quality=85)
# mean real photo (where is the content in the real rig?)
mean = np.mean([np.asarray(Image.open(P / f"data/real/sample_{i:05d}_real.jpg").convert("RGB").resize((952, 532)),
                           dtype=np.float32) for i in range(30)], 0)
Image.fromarray(mean.astype(np.uint8)).save(OUT / "real_mean.jpg")
print("DONE", flush=True)
