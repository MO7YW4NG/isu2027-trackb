"""Build the face-expert assets for the submission (no insightface / onnxruntime needed at inference):
1. InsightFace buffalo_l SCRFD-10G (det_10g.onnx) -> torch (onnx2torch) -> TorchScript traced at 1x3x1024x1024,
   with output parity against onnxruntime (CPU) on real + synthetic frames.
2. SigLIP2-So400m prompt-ensemble text embeddings (exactly as in face_expert*.py) -> JSON.
Outputs runs/face_assets/{scrfd_10g.ts,face_text.json}.
"""
import os
import hashlib, json
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx2torch import convert

P = Path(os.environ.get("ISU_ROOT", "."))
OUT = P / "runs/face_assets"
OUT.mkdir(parents=True, exist_ok=True)
SRC = Path.home() / ".insightface/models/buffalo_l/det_10g.onnx"
print("det sha256", hashlib.sha256(SRC.read_bytes()).hexdigest(), flush=True)


def blob(bgr, size=1024):  # insightface SCRFD preprocessing (resize, top-left pad, blobFromImage)
    h, w = bgr.shape[:2]
    if h / w > 1:
        nh, nw = size, int(size / (h / w))
    else:
        nw, nh = size, int(size * (h / w))
    det = np.zeros((size, size, 3), np.uint8)
    det[:nh, :nw] = cv2.resize(bgr, (nw, nh))
    return cv2.dnn.blobFromImage(det, 1 / 128.0, (size, size), (127.5,) * 3, swapRB=True).astype(np.float32)


m = onnx.load(str(SRC))
print("inputs", [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in m.graph.input])
print("outputs", [(o.name, [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim]) for o in m.graph.output])
net = convert(m).eval()
sess = ort.InferenceSession(str(SRC), providers=["CPUExecutionProvider"])
iname = sess.get_inputs()[0].name

imgs = [cv2.imread(str(P / f"data/real/sample_{i:05d}_real.jpg")) for i in (0, 4, 13, 22)]
syn = cv2.imread(str(P / "data/images/sample_00003_sim.png"))
imgs.append(cv2.resize(syn, (1920, 1080), interpolation=cv2.INTER_CUBIC))
xs = [blob(b) for b in imgs]

with torch.no_grad():
    ts = torch.jit.trace(net, torch.from_numpy(xs[0]), check_trace=False)
ts.save(str(OUT / "scrfd_10g.ts"))
ts = torch.jit.load(str(OUT / "scrfd_10g.ts"), map_location="cuda").eval()
worst = 0.0
for x in xs:
    ref = sess.run(None, {iname: x})
    with torch.no_grad():
        o1 = net(torch.from_numpy(x))
        o2 = ts(torch.from_numpy(x).cuda())
    for r, a, b in zip(ref, o1, o2):
        d1 = float(np.abs(r - a.numpy()).max())
        d2 = float(np.abs(r - b.cpu().numpy().reshape(r.shape)).max())
        worst = max(worst, d1, d2)
print("shapes", [tuple(r.shape) for r in ref])
print("max |ort - torch| over outputs/images:", worst, flush=True)

# text embeddings (identical to the validated face_expert*.py computation)
from transformers import AutoModel, AutoProcessor
MID, REV = "google/siglip2-so400m-patch14-384", "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"
model = AutoModel.from_pretrained(MID, revision=REV, dtype=torch.float16).cuda().eval()
proc = AutoProcessor.from_pretrained(MID, revision=REV)


def feat(o):
    return o if torch.is_tensor(o) else (o.pooler_output if getattr(o, "pooler_output", None) is not None else o[0])


def temb(ps):
    t = proc(text=ps, return_tensors="pt", padding="max_length", max_length=64).to("cuda")
    with torch.no_grad():
        e = feat(model.get_text_features(**t)).float()
    e = e / e.norm(dim=-1, keepdim=True)
    return e.mean(0)


PROMPTS = {"MALE": ["a photo of a man", "a photo of a male person", "a photo of a guy"],
           "FEMALE": ["a photo of a woman", "a photo of a female person", "a photo of a lady"],
           "HAPPY": ["a photo of a smiling person", "a photo of a person smiling", "a photo of a happy face"],
           "SERIOUS": ["a photo of a person with a neutral expression", "a photo of a serious face",
                       "a photo of a person not smiling"]}
emb = {k: temb(v).cpu().tolist() for k, v in PROMPTS.items()}
json.dump({"model": MID, "revision": REV, "prompts": PROMPTS, "emb": emb}, open(OUT / "face_text.json", "w"))
print("text emb dims", {k: len(v) for k, v in emb.items()}, "norms", {k: float(np.linalg.norm(v)) for k, v in emb.items()})
print("DONE", flush=True)
