"""Static ROI token list from the coverage map of roi_mask.py.
Keeps every patch that a labelled instance or seat touches in any training render (coverage > 0), dilated by one
patch (4-neighbourhood), plus every patch that overlaps one of two boxes set on the published real photos, where the
real camera sees the driver higher and the baby seat (co-driver seat) lower. Box coordinates are normalised to the
image, origin top left. Writes runs/roi/roi_keep.json (token indices: 0 = CLS, 1 + row-major patch index).
usage: python roi/make_roi_keep.py   (after python roi/roi_mask.py)"""
import json
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

P = Path(os.environ.get("ISU_ROOT", "."))
GW, GH = 68, 38
BOXES = [(0.50, 0.92, 0.08, 1.0),   # driver: x0, x1, y0, y1
         (0.04, 0.50, 0.50, 1.0)]   # baby seat on the co-driver seat

cover = np.load(P / "runs/roi/cover.npy")
m = binary_dilation(cover > 0, iterations=1)
x0, x1 = np.arange(GW) / GW, (np.arange(GW) + 1) / GW
y0, y1 = np.arange(GH) / GH, (np.arange(GH) + 1) / GH
for bx0, bx1, by0, by1 in BOXES:
    m |= ((y1 > by0) & (y0 < by1))[:, None] & ((x1 > bx0) & (x0 < bx1))[None, :]
np.save(P / "runs/roi/keep.npy", m)  # patch mask used by eval/stress_roi.py
keep = [0] + [1 + int(i) for i in np.flatnonzero(m.ravel())]
out = P / "runs/roi/roi_keep.json"
json.dump({"grid": 2, "note": "CLS + patch indices (row-major 38x68 grid, 952x532 input) kept after the embeddings",
           "keep": keep}, open(out, "w"))
print(f"kept {len(keep) - 1} of {GW * GH} patches + CLS -> {out}")
