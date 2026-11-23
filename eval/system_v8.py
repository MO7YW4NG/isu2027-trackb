"""ISU-Challenge Track B: DINOv2-L backbone + 31 attention-pooled classification heads (one forward pass),
plus a driver-face expert for driver_gender / driver_emotion:
  SCRFD-10G face detector (InsightFace buffalo_l det_10g, ONNX converted to TorchScript) -> driver face = largest
  face whose centre is in the right image half (the driver sits on the image right) -> SigLIP2-So400m zero-shot
  scores of square crops against prompt-ensemble text embeddings (precomputed, weights/face/face_text.json).
  When no driver face is found the classifier heads answer.

The frame is uploaded to the GPU once; all resizing / cropping / normalisation runs there. The detector outputs are
copied back asynchronously so that box decoding + NMS on the CPU overlap the backbone forward pass."""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from evaluator_cli import ISUSystem

# the frame array from PIL is read-only; it is only copied to the GPU, never written
warnings.filterwarnings("ignore", message="The given NumPy array is not writable")

HERE = Path(__file__).resolve().parent
WEIGHTS = [Path(os.environ.get("ISU_WEIGHTS", "/opt/weights")), HERE / "weights"]
SIGLIP = Path(os.environ.get("ISU_SIGLIP", "/opt/models/siglip2"))
# AOTInductor packages of the backbone, the heads and the SigLIP vision tower, compiled ahead of time from exactly
# these modules (tools/aoti_build.py): loading them takes ~2 s and nothing is compiled at run time.
AOTI = Path(os.environ.get("ISU_AOTI", "/opt/aoti"))
W, H = 960, 540      # canonical frame (synthetic size); real photos are resized to it first, as in training
RW, RH = 952, 532    # network input (multiple of the 14 px patch)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Net(nn.Module):
    def __init__(self, bb_config, feats, vocab):
        super().__init__()
        from transformers import Dinov2Config, Dinov2Model
        cfg = Dinov2Config.from_dict(bb_config)
        cfg._attn_implementation = "sdpa"
        self.bb = Dinov2Model(cfg)
        d = cfg.hidden_size
        self.q = nn.Parameter(torch.zeros(len(feats), d))
        self.norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, 8, batch_first=True)
        self.heads = nn.ModuleList(nn.Linear(d, len(vocab[k])) for k in feats)

        # optional static ROI: token indices (CLS + patches) kept after the embeddings (not in the state dict)
        self.register_buffer("keep", None, persistent=False)

    def set_keep(self, idx):
        self.keep = torch.as_tensor(idx, dtype=torch.long, device=self.q.device)

    def features(self, x):
        """Backbone last_hidden_state; with a ROI only the kept tokens (position-encoded at their place) go through
        the 24 layers: the patches outside the ROI (roof lining, windows) are never covered by any labelled object."""
        if self.keep is None:
            return self.bb(pixel_values=x).last_hidden_state
        h = self.bb.embeddings(x)[:, self.keep]
        for layer in self.bb.encoder.layer:
            o = layer(h)
            h = o[0] if isinstance(o, (tuple, list)) else o
        return self.bb.layernorm(h)

    def forward(self, x):
        h = self.norm(self.features(x))
        q = self.q.unsqueeze(0).expand(h.size(0), -1, -1)
        z, _ = self.attn(q, h, h, need_weights=False)
        z = z + q
        return [hd(z[:, i]) for i, hd in enumerate(self.heads)]


def _resize_aa(x, size):
    """PIL-style bicubic resize with antialiasing: horizontal pass, back to 8-bit values, then vertical pass (as
    Image.resize does). x: (1, 3, h, w) float 0..255."""
    h, w = x.shape[2:]
    if size[1] != w:
        x = F.interpolate(x, size=(h, size[1]), mode="bicubic", align_corners=False, antialias=True)
        x = x.round().clamp(0, 255)
    if size[0] != h:
        x = F.interpolate(x, size=size, mode="bicubic", align_corners=False, antialias=True).round().clamp(0, 255)
    return x


# ----------------------------------------------------------------------------------------------- driver-face expert
DET_SIZE, DET_THRESH, NMS_THRESH, STRIDES = 1024, 0.3, 0.4, (8, 16, 32)
REF_W = 1920  # frames narrower than the real photos (synthetic 960x540) are upscaled to this width first


def _nms(dets, thresh=NMS_THRESH):  # InsightFace SCRFD NMS; dets (N, 5) sorted by score
    x1, y1, x2, y2, sc = dets.T
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = np.argsort(-sc, kind="stable")
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1, yy1 = np.maximum(x1[i], x1[order[1:]]), np.maximum(y1[i], y1[order[1:]])
        xx2, yy2 = np.minimum(x2[i], x2[order[1:]]), np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= thresh)[0] + 1]
    return keep


class _AotiVis:
    """SigLIP vision tower from an AOTInductor package: (2, 3, 384, 384) fp16 -> .pooler_output."""
    def __init__(self, pkg):
        self.pkg = pkg

    def __call__(self, pixel_values):
        o = self.pkg(pixel_values.contiguous())
        return SimpleNamespace(pooler_output=o[0] if isinstance(o, (list, tuple)) else o)


class FaceExpert:
    def __init__(self, fdir: Path, siglip_dir: Path, device: str, vis=None):
        from transformers import AutoImageProcessor
        self.device = device
        self.det = torch.jit.load(str(fdir / "scrfd_10g.ts"), map_location=device).eval()
        self.det_dtype = torch.float32
        self.proc = AutoImageProcessor.from_pretrained(str(siglip_dir))
        if vis is None:
            from transformers import SiglipVisionModel
            vis = SiglipVisionModel.from_pretrained(str(siglip_dir), dtype=torch.float16).to(device).eval()
        self.vis = vis
        emb = json.loads((fdir / "face_text.json").read_text())["emb"]
        self.T = {k: torch.tensor(v, dtype=torch.float32, device=device) for k, v in emb.items()}
        centers = []
        for s in STRIDES:
            n = DET_SIZE // s
            yy, xx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            c = np.stack([xx, yy], -1).reshape(-1, 2).astype(np.float32) * s
            centers.append(np.repeat(c, 2, axis=0))  # 2 anchors per cell
        self.centers = np.concatenate(centers)
        self.strides = np.concatenate([np.full(len(c), s, np.float32) for c, s in zip(centers, STRIDES)])
        pin = str(device).startswith("cuda")
        self.host = torch.empty((len(self.centers), 5), dtype=torch.float32, pin_memory=pin)  # score, l, t, r, b
        self.event = torch.cuda.Event() if pin else None
        self.scale = 1.0

    def launch(self, x):
        """Start the detector on x (1, 3, H, W) float RGB 0..255 (device); returns the frame used for cropping."""
        H, W = x.shape[2:]
        if W < REF_W:  # synthetic 960x540 -> 1920x1080 (bicubic, like cv2.INTER_CUBIC)
            x = F.interpolate(x, size=(round(H * REF_W / W), REF_W), mode="bicubic", align_corners=False)
            x = x.clamp(0, 255).round()
            H, W = x.shape[2:]
        if H / W > 1:
            nh, nw = DET_SIZE, int(DET_SIZE / (H / W))
        else:
            nw, nh = DET_SIZE, int(DET_SIZE * (H / W))
        self.scale = nh / H
        d = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False).clamp(0, 255).round()
        blob = torch.zeros((1, 3, DET_SIZE, DET_SIZE), device=x.device)
        blob[:, :, :nh, :nw] = d
        outs = self.det(((blob - 127.5) / 128.0).to(self.det_dtype))
        k = len(STRIDES)
        res = torch.cat([torch.cat([o.reshape(-1, 1) for o in outs[:k]]),
                         torch.cat([o.reshape(-1, 4) for o in outs[k:2 * k]])], 1).float()
        self.host.copy_(res, non_blocking=self.event is not None)
        if self.event is not None:
            self.event.record()
        return x

    def driver_box(self, W):
        """Decode the launched detection (waits only for the detector) -> driver face box or None."""
        if self.event is not None:
            self.event.synchronize()
        r = self.host.numpy()
        k = r[:, 0] >= DET_THRESH
        if not k.any():
            return None
        c, bb, s = self.centers[k], r[k, 1:] * self.strides[k, None], r[k, 0]
        dets = np.concatenate([np.concatenate([c - bb[:, :2], c + bb[:, 2:]], 1) / self.scale, s[:, None]], 1)
        dets = dets[np.argsort(-dets[:, 4], kind="stable")]
        dets = dets[_nms(dets)]
        cand = dets[(dets[:, 0] + dets[:, 2]) / 2 > 0.5 * W]
        if not len(cand):
            return None
        return [float(v) for v in cand[int(np.argmax((cand[:, 2] - cand[:, 0]) * (cand[:, 3] - cand[:, 1])))][:4]]

    @staticmethod
    def crops(x, box):
        """Square [tight, loose] crops around the box from x (1, 3, H, W); zero padding outside; uint8 (3, h, w)."""
        x0, y0, x1, y1 = box
        H, W = x.shape[2:]
        cx, cy, side = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0)
        out = []
        for m in (1.25, 2.0):
            hs = side * m / 2
            l, t, r, b = int(cx - hs), int(cy - hs), int(cx + hs), int(cy + hs)
            c = torch.zeros((3, b - t, r - l), dtype=torch.uint8, device=x.device)
            sl, st, sr, sb = max(l, 0), max(t, 0), min(r, W), min(b, H)
            if sr > sl and sb > st:
                c[:, st - t:sb - t, sl - l:sr - l] = x[0, :, st:sb, sl:sr].to(torch.uint8)
            out.append(c)
        return out

    def scores(self, crops):
        """-> tensor [gender margin (loose crop), smile margin (mean of tight and loose crops)] on the device."""
        px = self.proc(images=crops, return_tensors="pt", device=self.device)["pixel_values"]
        f = self.vis(pixel_values=px.to(self.device, torch.float16)).pooler_output.float()
        f = f / f.norm(dim=-1, keepdim=True)
        sc = {k: f @ v for k, v in self.T.items()}  # (2,) = [tight, loose]
        return torch.stack([sc["MALE"][1] - sc["FEMALE"][1], (sc["HAPPY"] - sc["SERIOUS"]).mean()])


class ClsSystem(ISUSystem):
    def __init__(self, device: str):
        from safetensors.torch import load_file
        t0 = time.time()
        wdir = next(p for p in WEIGHTS if (p / "model.safetensors").exists())
        meta = json.loads((wdir / "meta.json").read_text())
        self.feats, self.vocab = meta["feats"], meta["vocab"]
        self.device = device
        self.net, avis = None, None
        if str(device).startswith("cuda") and os.environ.get("ISU_AOTI_OFF") != "1" and \
                all((AOTI / f"{n}.pt2").exists() for n in ("bb", "heads", "vis")):
            try:
                self.net, avis = self._load_aoti()
            except Exception as e:  # fall back to the eager modules (same weights)
                print(f"[isu] AOTI packages unusable ({e!r}); eager", file=sys.stderr, flush=True)
                self.net, avis = None, None
        if self.net is None:
            with torch.device(device):  # the random init is overwritten below; on the GPU it takes ms instead of ~5 s
                net = Net(meta["bb_config"], self.feats, self.vocab)
            net.load_state_dict(load_file(str(wdir / "model.safetensors"), device=str(device)), strict=True)
            if (wdir / "roi_keep.json").exists():
                net.set_keep(json.loads((wdir / "roi_keep.json").read_text())["keep"])
            self.net = net.to(device).eval()
            if str(device).startswith("cuda"):
                # bf16 copies of the backbone matmul / conv weights: exactly what autocast would cast on every call
                for m in self.net.bb.modules():
                    if isinstance(m, (nn.Linear, nn.Conv2d)):
                        m.to(torch.bfloat16)
        self.mean, self.std = MEAN.to(device), STD.to(device)
        self.no_dash = [v[0] == "-" and len(v) > 1 for v in (self.vocab[k] for k in self.feats)]
        # Face-expert fusion: head log-odds + LAMBDA * expert margin (the expert alone is fragile on small or
        # degraded faces, the heads alone on real faces; the sum keeps both strengths).
        self.fuse = [(self.feats.index(f), self.vocab[f].index(pos), self.vocab[f].index(neg), lam)
                     for f, pos, neg, lam in (("driver_gender", "MALE", "FEMALE", 500.0),
                                              ("driver_emotion", "HAPPY", "SERIOUS", 1000.0))]
        self.prompt = None
        self.side = torch.cuda.Stream() if str(device).startswith("cuda") else None  # face expert runs beside the backbone
        self.face = None
        if (wdir / "face" / "scrfd_10g.ts").exists() and SIGLIP.exists():
            self.face = FaceExpert(wdir / "face", SIGLIP, device, vis=avis)
        else:
            print("[isu] face expert assets missing; classifier heads only", file=sys.stderr, flush=True)
        for _ in range(2):  # warm-up belongs to load time
            self.predict(Image.new("RGB", (W, H), (90, 90, 90)))
            self.predict(Image.new("RGB", (2 * W, 2 * H), (90, 90, 90)))
            if self.face is not None:
                with torch.inference_mode(), torch.cuda.stream(self.side):
                    g = torch.full((1, 3, 300, 300), 90.0, device=device)
                    self.face.scores(self.face.crops(g, [100.0, 100.0, 200.0, 200.0])).tolist()
        print(f"[isu] loaded {wdir} ({'AOTI' if avis is not None else 'eager'}) in {time.time() - t0:.1f}s", flush=True)

    def _load_aoti(self):
        """-> (net callable returning the per-feature logits list, SigLIP vision callable); checked on a probe input."""
        bb, hd, vis = (torch._inductor.aoti_load_package(str(AOTI / f"{n}.pt2")) for n in ("bb", "heads", "vis"))
        sizes = [len(self.vocab[k]) for k in self.feats]

        def net(x):
            return list(torch.split(hd(bb(x.contiguous())), sizes, -1))

        with torch.inference_mode():
            lg = net(torch.zeros((1, 3, RH, RW), device=self.device))
            pv = _AotiVis(vis)(torch.zeros((2, 3, 384, 384), device=self.device, dtype=torch.float16)).pooler_output
        if len(lg) != len(self.feats) or any(l.shape != (1, n) for l, n in zip(lg, sizes)) or pv.shape[0] != 2 \
                or not all(torch.isfinite(l).all() for l in lg) or not torch.isfinite(pv).all():
            raise RuntimeError("AOTI probe output mismatch")
        return net, _AotiVis(vis)

    def set_prompt(self, prompt: str) -> None:
        self.prompt = prompt  # fixed feature set; the prompt is not needed

    def name(self) -> str:
        return "dinov2l-cls-face"

    def heads_input(self, x):
        """(1, 3, h, w) float 0..255 frame -> normalised backbone input (resize to 960x540, then 952x532)."""
        if tuple(x.shape[2:]) != (H, W):
            x = _resize_aa(x, (H, W))
        x = _resize_aa(x, (RH, RW))
        return (x / 255 - self.mean) / self.std

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> dict[str, Any]:
        full = image if image.mode == "RGB" else image.convert("RGB")
        x = torch.from_numpy(np.asarray(full, dtype=np.uint8)).to(self.device).permute(2, 0, 1).unsqueeze(0).float()
        fx = None
        if self.face is not None:
            try:
                fx = self.face.launch(x)
            except Exception as e:  # never lose a prediction to the expert
                print(f"[isu] face expert failed: {e!r}", file=sys.stderr, flush=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            logits = self.net(self.heads_input(x))
        margins = None
        if fx is not None:
            try:
                box = self.face.driver_box(fx.shape[3])
                if box is not None:
                    if self.side is not None:
                        self.side.wait_event(self.face.event)  # fx and the detector are done on the main stream
                        fx.record_stream(self.side)
                        with torch.cuda.stream(self.side):
                            margins = self.face.scores(self.face.crops(fx, box))
                        torch.cuda.current_stream().wait_stream(self.side)
                    else:
                        margins = self.face.scores(self.face.crops(fx, box))
            except Exception as e:
                print(f"[isu] face expert failed: {e!r}", file=sys.stderr, flush=True)
        # Never answer "-" (absent): features whose true value is null are not scored, so a concrete value is
        # free when the parent object is absent and can still be right when the parent is mispredicted.
        picks = []
        for l, nd in zip(logits, self.no_dash):
            l = l.float()[0]
            if nd:
                l = torch.cat([l.new_full((1,), float("-inf")), l[1:]])
            picks.append(l.argmax())
        out = {k: self.vocab[k][i] for k, i in zip(self.feats, torch.stack(picks).tolist())}
        if margins is not None:
            lp = [logits[i].float()[0].log_softmax(-1) for i, _, _, _ in self.fuse]
            z = torch.stack([l[p] - l[n] for l, (_, p, n, _) in zip(lp, self.fuse)])
            z = z + margins.float() * z.new_tensor([lam for _, _, _, lam in self.fuse])
            g, e = z.tolist()
            out["driver_gender"] = "MALE" if g > 0 else "FEMALE"
            out["driver_emotion"] = "HAPPY" if e > 0 else "SERIOUS"
        return out


def create_system(device: str) -> ClsSystem:
    return ClsSystem(device)
