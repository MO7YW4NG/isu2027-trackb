"""Re-trace the SCRFD-10G detector (det_10g.onnx -> onnx2torch -> TorchScript) at the letterbox actually used by 16:9
frames: 1 x 3 x 608 x 1024 (576 filled rows + 32 letterbox rows). Parity vs onnxruntime (CPU) on the same inputs.
CPU only. Output runs/face_assets/scrfd_10g_608x1024.ts
Needs the InsightFace buffalo_l pack in ~/.insightface/models/buffalo_l/ (as face_convert.py).
usage: python face/face_retrace.py"""
import hashlib
import os
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx2torch import convert

P = Path(os.environ.get("ISU_ROOT", "."))
OUT = P / "runs/face_assets"
SRC = Path.home() / ".insightface/models/buffalo_l/det_10g.onnx"
print("det sha256", hashlib.sha256(SRC.read_bytes()).hexdigest(), flush=True)
import sys  # noqa: E402

# usage: face_retrace.py [D BH BW]: detector square D, traced on its top-left BH x BW (default 1024 608 1024)
D, BH, BW = (int(v) for v in sys.argv[1:4]) if len(sys.argv) > 3 else (1024, 608, 1024)


def blob(bgr):  # insightface preprocessing into a D square, then only the top-left BH x BW
    h, w = bgr.shape[:2]
    nw, nh = D, int(D * (h / w))
    det = np.zeros((D, D, 3), np.uint8)
    det[:nh, :nw] = cv2.resize(bgr, (nw, nh))
    b = cv2.dnn.blobFromImage(det, 1 / 128.0, (D, D), (127.5,) * 3, swapRB=True).astype(np.float32)
    return np.ascontiguousarray(b[:, :, :BH, :BW])


m = onnx.load(str(SRC))
net = convert(m).eval()
sess = ort.InferenceSession(str(SRC), providers=["CPUExecutionProvider"])
iname = sess.get_inputs()[0].name
imgs = [cv2.imread(str(P / f"data/real/sample_{i:05d}_real.jpg")) for i in (0, 4, 13, 22)]
syn = cv2.imread(str(P / "data/images/sample_00003_sim.png"))
imgs.append(cv2.resize(syn, (1920, 1080), interpolation=cv2.INTER_CUBIC))
xs = [blob(b) for b in imgs]
with torch.no_grad():
    ts = torch.jit.trace(net, torch.from_numpy(xs[0]), check_trace=False)
out = OUT / f"scrfd_10g_{BH}x{BW}.ts"
ts.save(str(out))
ts = torch.jit.load(str(out)).eval()
worst = 0.0
for x in xs:
    ref = sess.run(None, {iname: x})
    with torch.no_grad():
        o = ts(torch.from_numpy(x))
    for r, b in zip(ref, o):
        worst = max(worst, float(np.abs(r - b.numpy().reshape(r.shape)).max()))
print("shapes", [tuple(r.shape) for r in ref])
print("max |ort - torchscript|:", worst)
print("sha256", hashlib.sha256(out.read_bytes()).hexdigest(), out.stat().st_size)
print("DONE", flush=True)
