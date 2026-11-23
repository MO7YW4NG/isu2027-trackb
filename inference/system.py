"""ISU-Challenge Track B: DINOv2-L backbone + 31 attention-pooled classification heads (one forward pass),
plus a driver-face expert for driver_gender / driver_emotion:
  SCRFD-10G face detector (InsightFace buffalo_l det_10g, ONNX converted to TorchScript) -> driver face = largest
  face whose centre is in the right image half (the driver sits on the image right) -> SigLIP2-So400m zero-shot
  scores of square crops against prompt-ensemble text embeddings (precomputed, weights/face/face_text.json).
  When no driver face is found the classifier heads answer.
The expert is a second stage: it runs only when the heads are not confident about both driver features, and the
second (tight) crop only when it can still change the emotion decision.

The frame is uploaded to the GPU once; all resizing / cropping / normalisation runs there.

Answers are restricted to the answer options the evaluator passes in the prompt (set_prompt), returned as written
there; without a readable prompt the training vocabulary is used."""

from __future__ import annotations

import difflib
import json
import os
import re
import sys
import threading
import time
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

HERE = Path(__file__).resolve().parent
WEIGHTS = [Path(os.environ.get("ISU_WEIGHTS", "/opt/weights")), HERE / "weights"]
SIGLIP = Path(os.environ.get("ISU_SIGLIP", "/opt/models/siglip2"))
# AOTInductor packages of the backbone, the heads and the SigLIP vision tower, compiled ahead of time from exactly
# these modules (tools/aoti_build.py): loading them takes ~2 s and nothing is compiled at run time.
AOTI = Path(os.environ.get("ISU_AOTI", "/opt/aoti"))
# The same packages unpacked at image build (<name>/data/aotinductor/model/*.so), loaded in place: nothing is unpacked
# into /tmp at load (aoti_load_package does that at every load, and a noexec /tmp makes it fail). The .pt2 files are
# the fallback.
AOTI_X = Path(os.environ.get("ISU_AOTI_X", "/opt/aoti_x"))


def _prefetch(paths):
    """Read files once so that they are in the page cache when they are loaded. Runs in a thread from import on: the
    reads release the GIL, so they overlap the torch import and the CUDA start-up instead of following them."""
    buf = bytearray(1 << 23)
    for p in paths:
        try:
            with open(p, "rb", buffering=0) as f:
                while f.readinto(buf):
                    pass
        except OSError:
            pass


# the AOTI shared objects hold the weights (1.5 GB); read in load order (bb, heads, vis_b1)
threading.Thread(target=_prefetch, args=(sorted(AOTI_X.glob("*/data/aotinductor/model/*.so")),), daemon=True).start()

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

# The starter kit's base class if the caller has imported it; importing evaluator_cli here would also import the
# Qwen2.5-VL baseline from transformers (~4 s), which this system does not use.
if hasattr(sys.modules.get("evaluator_cli"), "ISUSystem"):
    ISUSystem = sys.modules["evaluator_cli"].ISUSystem
else:
    class ISUSystem:  # evaluator_cli.ISUSystem's interface
        def predict(self, image: Image.Image) -> dict[str, Any]:
            raise NotImplementedError

        def name(self) -> str:
            raise NotImplementedError

# the frame array from PIL is read-only; it is only copied to the GPU, never written
warnings.filterwarnings("ignore", message="The given NumPy array is not writable")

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


# ----------------------------------------------------------------------------------------------------- answer options
# The evaluator builds the answer options from the labels of the evaluated scenes and passes them in the prompt
# (set_prompt). A value that is not an option can never be right, so each feature's argmax runs only over the classes
# that map to one of its options, and the option is returned exactly as written. Spelling variants (case, separators,
# booleans, a few synonyms) are matched. Without a readable prompt the fixed vocabulary is used unchanged.
_ABSENT = {"", "NONE", "NULL", "NA", "ABSENT", "EMPTY", "NOTPRESENT", "NOTAPPLICABLE", "NOTVISIBLE"}
_SYN = {
    "YES": {"TRUE", "Y", "1", "PRESENT", "OCCUPIED", "ON", "FASTENED", "WORN", "BUCKLED"},
    "NO": {"FALSE", "N", "0", "NONE", "ABSENT", "NOTPRESENT", "EMPTY", "OFF", "UNFASTENED", "NOTWORN", "UNBUCKLED",
           "UNOCCUPIED"},
    "MALE": {"M", "MAN", "BOY"},
    "FEMALE": {"F", "WOMAN", "GIRL"},
    "HAPPY": {"SMILING", "SMILE", "JOYFUL", "LAUGHING"},
    "SERIOUS": {"NEUTRAL", "NOTSMILING", "STERN", "CALM"},
    "BLACK": {"DARK", "BLK"},
    "WHITE": {"LIGHT", "WHT"},
    "ANTRACITE": {"ANTHRACITE", "DARKGREY", "DARKGRAY", "CHARCOAL", "GREY", "GRAY"},
    "YELLOW": {"GOLD", "GOLDEN"},
    "CODRIVERSEAT": {"CODRIVER", "PASSENGERSEAT", "FRONTPASSENGERSEAT", "FRONTSEAT", "FRONT", "FRONTRIGHT"},
    "REARSEAT": {"REARSEATS", "BACKSEAT", "BACKSEATS", "REAR", "BACK"},
    "UPWARDS": {"UPWARD", "UP", "UPRIGHT", "STANDING", "VERTICAL"},
    "FLAT": {"LYING", "LYINGFLAT", "HORIZONTAL", "DOWN"},
    "FRONTFACING": {"FORWARDFACING", "FORWARD", "FRONT"},
    "REARFACING": {"BACKWARDFACING", "REARWARDFACING", "BACKWARD", "REARWARD", "REAR", "BACK"},
}


def _canon(v) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(v).strip().upper())


def prompt_options(prompt) -> dict | None:
    """{feature: [option, ...]} from the evaluator prompt ("Questions and answer_options: {json}"), or None."""
    if not isinstance(prompt, str) or "{" not in prompt:
        return None
    dec = json.JSONDecoder()

    def as_opts(obj):
        if not isinstance(obj, dict):
            return {}
        out = {}
        for k, v in obj.items():
            if isinstance(v, dict):  # {"feature": {"answer_options": [...]}}
                v = next((u for u in v.values() if isinstance(u, (list, tuple))), None)
            if isinstance(v, (list, tuple)) and v and all(isinstance(o, (str, int, float, bool)) for o in v):
                out[str(k)] = list(v)
        return out

    def largest(starts):  # the object with the most option lists (an inner object never beats the outer one)
        best = {}
        for j in starts:
            try:
                opts = as_opts(dec.raw_decode(prompt[j:])[0])
            except ValueError:
                continue
            if len(opts) > len(best):
                best = opts
        return best

    marked = {prompt.find("{", m.end()) for m in re.finditer(r"answer_options", prompt, re.I)} - {-1}
    return largest(sorted(marked)) or largest(i for i, ch in enumerate(prompt) if ch == "{") or None


def plan_options(classes: list[str], options: list) -> tuple[dict[int, str], list[str]]:
    """Map a feature's class names (index 0 may be "-", absent) to its answer options.
    -> ({class index: option string}, options no class maps to)."""
    opts = [str(o) for o in options]
    norm, can = [o.strip().upper() for o in opts], [_canon(o) for o in opts]
    out, used = {}, set()

    def take(ci, oi):
        out[ci] = opts[oi]
        used.add(oi)

    real = [i for i, c in enumerate(classes) if c != "-"]
    for test in (lambda c, j: norm[j] == c.strip().upper(),           # exact (as the scorer compares)
                 lambda c, j: can[j] == _canon(c),                    # separators / spacing
                 lambda c, j: can[j] in _SYN.get(_canon(c), ()),      # synonyms, booleans
                 lambda c, j: difflib.SequenceMatcher(None, can[j], _canon(c)).ratio() >= 0.8):  # spelling
        for ci in real:
            if ci in out:
                continue
            j = next((j for j in range(len(opts)) if j not in used and test(classes[ci], j)), None)
            if j is not None:
                take(ci, j)
    if "-" in classes:  # an explicit "absent" option takes the absent class
        j = next((j for j in range(len(opts)) if j not in used and (norm[j] == "-" or can[j] in _ABSENT)), None)
        if j is not None:
            take(classes.index("-"), j)
    return out, [opts[j] for j in range(len(opts)) if j not in used]


# ----------------------------------------------------------------------------------------------- driver-face expert
DET_THRESH, NMS_THRESH, STRIDES = 0.3, 0.4, (8, 16, 32)
# Detector square side (SCRFD letterbox); scrfd_10g.ts is traced at 1024, other sides need scrfd_10g_<D>x<D>.ts.
DET_SIZE = int(os.environ.get("ISU_DET_SIZE", "1024"))
REF_W = 1920  # frames narrower than the real photos (synthetic 960x540) are upscaled to this width first
# The frame is letterboxed into the top-left of a DET_SIZE square; a 16:9 frame fills 576 of its 1024 rows. The
# detector is fully convolutional, so it runs on the filled part plus DET_PAD letterbox rows/columns (rounded up to the
# 32 px stride) instead of the whole square: 41% less work. None = the whole square.
_dp = os.environ.get("ISU_DET_PAD", "32")
DET_PAD = None if _dp == "full" else int(_dp)
# Square face crops scored by SigLIP (one crop per call), as multiples of the box side: gender uses the loose crop,
# emotion the mean over the tight and the loose crop.
LOOSE, TIGHT = 2.0, 1.25
VIS_PKG = "vis_b1.pt2"
# Two-stage expert. Stage 1: the heads. The expert (detector + SigLIP) runs only when |head log-odds| <= GATE_T for
# driver gender or emotion: above it the expert never changed a decision over the 32-condition stress rows (real
# out-of-fold and synthetic validation), and no wrong head answer was that confident. Stage 2: the loose crop; the
# tight crop only when |s| <= TIGHT_TAU, s = emotion log-odds + lambda * loose margin. The fused emotion score is
# s + lambda / 2 * (tight - loose margin), and that second term stayed below 22 in absolute value on the same rows.
_g = os.environ.get("ISU_GATE_T", "12")
GATE_T = None if _g == "off" else float(_g)
TIGHT_TAU = float(os.environ.get("ISU_TIGHT_TAU", "30"))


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


class _Unpacked:
    """An AOTInductor package unpacked ahead of time: the runner aoti_load_package would build, on the same shared
    object and cubins, with the same call convention (flat tensor inputs, current CUDA stream, outputs unflattened)."""
    def __init__(self, d: Path, device: str):
        import torch.utils._pytree as pytree
        so = next((d / "data" / "aotinductor" / "model").glob("*.so"))
        self.runner = torch._C._aoti.AOTIModelContainerRunnerCuda(str(so), 1, str(device), str(so.parent))
        self.out_spec = pytree.treespec_loads(self.runner.get_call_spec()[1])
        self.unflatten = pytree.tree_unflatten

    def __call__(self, *args):
        return self.unflatten(self.runner.run(list(args)), self.out_spec)


def _aoti_load(name: str, device: str):
    """AOTI module `name`: the unpacked copy if present and loadable, else the .pt2 package."""
    if (AOTI_X / name).is_dir():
        try:
            return _Unpacked(AOTI_X / name, device)
        except Exception as e:
            print(f"[isu] unpacked AOTI {name} unusable ({e!r}); package", file=sys.stderr, flush=True)
    return torch._inductor.aoti_load_package(str(AOTI / f"{name}.pt2"))


def _det_load(p: Path, device: str):
    """TorchScript detector, frozen: the shape arithmetic left by the ONNX conversion (18 device->host reads per call)
    is folded into constants, so the forward no longer stalls the CPU."""
    m = torch.jit.load(str(p), map_location=device).eval()
    try:
        return torch.jit.freeze(m)
    except Exception as e:
        print(f"[isu] detector {p.name} not frozen ({e!r})", file=sys.stderr, flush=True)
        return m


class _AotiVis:
    """SigLIP vision tower from an AOTInductor package: (1, 3, 384, 384) fp16 -> .pooler_output."""
    def __init__(self, pkg):
        self.pkg = pkg

    def __call__(self, pixel_values):
        o = self.pkg(pixel_values.contiguous())
        return SimpleNamespace(pooler_output=o[0] if isinstance(o, (list, tuple)) else o)


def _siglip_pixels_fn(siglip_dir: Path, device: str):
    """-> function: uint8 (3, h, w) crop on the device -> (1, 3, S, S) float32 pixel values, bit-identical to the
    model's image processor (transformers 5.22 SiglipImageProcessor, torchvision backend): bilinear resize with
    antialiasing in float32, rounded back to uint8, then (x - 255 m) / (255 s) with tensor division. Computed here so
    that transformers is not imported; the processor itself is used if its configuration differs from that."""
    c = json.loads((siglip_dir / "preprocessor_config.json").read_text())
    S = c.get("size", {}).get("height")
    if c.get("image_processor_type") == "SiglipImageProcessor" and c.get("resample") == 2 and S and \
            c.get("size", {}).get("width") == S and c.get("do_resize") and c.get("do_rescale") and \
            c.get("do_normalize") and abs(c.get("rescale_factor", 0) * 255 - 1) < 1e-12 and \
            c.get("image_mean") == [0.5] * 3 and c.get("image_std") == [0.5] * 3:
        ms = torch.full((3, 1, 1), 127.5, device=device)

        def pixels(crop):
            x = F.interpolate(crop[None].float(), size=(S, S), mode="bilinear", align_corners=False, antialias=True)
            return x.round_().to(torch.uint8).float().sub_(ms).div_(ms)
        return pixels
    from transformers import AutoImageProcessor
    proc = AutoImageProcessor.from_pretrained(str(siglip_dir))
    return lambda crop: proc(images=[crop], return_tensors="pt", device=device)["pixel_values"].to(device)


class FaceExpert:
    def __init__(self, fdir: Path, siglip_dir: Path, device: str, vis=None, size: int = DET_SIZE):
        self.device = device
        # the detector traced at other input shapes (the TorchScript graph has fixed shapes): {(h, w): module}, for
        # the whole size x size square and the letterboxes (filled part + DET_PAD) of that square
        self.det_at = {}
        for p in sorted(fdir.glob("scrfd_10g_*x*.ts")):
            try:
                h, w = (int(v) for v in p.stem.rsplit("_", 1)[1].split("x"))
                if (h, w) == (size, size) or (DET_PAD is not None and max(h, w) == size):
                    self.det_at[(h, w)] = _det_load(p, device)
            except Exception as e:
                print(f"[isu] detector {p.name} unusable ({e!r})", file=sys.stderr, flush=True)
        self.det, self.size = self.det_at.pop((size, size), None), size
        if self.det is None:  # scrfd_10g.ts: traced at 1024 x 1024
            self.det, self.size = _det_load(fdir / "scrfd_10g.ts", device), 1024
            self.det_at = {hw: m for hw, m in self.det_at.items() if max(hw) == 1024}
        self.det_dtype = torch.float32
        self.pixels = _siglip_pixels_fn(siglip_dir, device)
        if vis is None:
            from transformers import SiglipVisionModel
            vis = SiglipVisionModel.from_pretrained(str(siglip_dir), dtype=torch.float16).to(device).eval()
        self.vis = vis
        emb = json.loads((fdir / "face_text.json").read_text())["emb"]
        self.T = {k: torch.tensor(v, dtype=torch.float32, device=device) for k, v in emb.items()}
        self.pin = str(device).startswith("cuda")
        self.grids = {}  # detector input (h, w) -> (anchor centres, strides, pinned host buffer)
        self.event = torch.cuda.Event() if self.pin else None
        self.scale = 1.0
        self.cur = None

    def grid(self, bh, bw):
        if (bh, bw) not in self.grids:
            centers = []
            for s in STRIDES:
                yy, xx = np.meshgrid(np.arange(bh // s), np.arange(bw // s), indexing="ij")
                c = np.stack([xx, yy], -1).reshape(-1, 2).astype(np.float32) * s
                centers.append(np.repeat(c, 2, axis=0))  # 2 anchors per cell
            strides = np.concatenate([np.full(len(c), s, np.float32) for c, s in zip(centers, STRIDES)])
            centers = np.concatenate(centers)
            host = torch.empty((len(centers), 5), dtype=torch.float32, pin_memory=self.pin)  # score, l, t, r, b
            self.grids[(bh, bw)] = (centers, strides, host)
        return self.grids[(bh, bw)]

    def launch(self, x):
        """Start the detector on x (1, 3, H, W) float RGB 0..255 (device); returns the frame used for cropping."""
        H, W = x.shape[2:]
        if W < REF_W:  # synthetic 960x540 -> 1920x1080 (bicubic, like cv2.INTER_CUBIC)
            x = F.interpolate(x, size=(round(H * REF_W / W), REF_W), mode="bicubic", align_corners=False)
            x = x.clamp(0, 255).round()
            H, W = x.shape[2:]
        D = self.size
        if H / W > 1:
            nh, nw = D, int(D / (H / W))
        else:
            nw, nh = D, int(D * (H / W))
        self.scale = nh / H
        d = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False).clamp(0, 255).round()
        det, bh, bw = self.det, D, D
        if DET_PAD is not None:
            hw = tuple(min(D, -(-(n + DET_PAD) // 32) * 32) for n in (nh, nw))
            if hw in self.det_at:
                det, (bh, bw) = self.det_at[hw], hw
        blob = torch.zeros((1, 3, bh, bw), device=x.device)
        blob[:, :, :nh, :nw] = d
        outs = det(((blob - 127.5) / 128.0).to(self.det_dtype))
        k = len(STRIDES)
        res = torch.cat([torch.cat([o.reshape(-1, 1) for o in outs[:k]]),
                         torch.cat([o.reshape(-1, 4) for o in outs[k:2 * k]])], 1).float()
        self.cur = self.grid(bh, bw)
        self.cur[2].copy_(res, non_blocking=self.event is not None)
        if self.event is not None:
            self.event.record()
        return x

    def driver_box(self, W):
        """Decode the launched detection (waits only for the detector) -> driver face box or None."""
        if self.event is not None:
            self.event.synchronize()
        centers, strides, host = self.cur
        r = host.numpy()
        k = r[:, 0] >= DET_THRESH
        if not k.any():
            return None
        c, bb, s = centers[k], r[k, 1:] * strides[k, None], r[k, 0]
        dets = np.concatenate([np.concatenate([c - bb[:, :2], c + bb[:, 2:]], 1) / self.scale, s[:, None]], 1)
        dets = dets[np.argsort(-dets[:, 4], kind="stable")]
        dets = dets[_nms(dets)]
        cand = dets[(dets[:, 0] + dets[:, 2]) / 2 > 0.5 * W]
        if not len(cand):
            return None
        return [float(v) for v in cand[int(np.argmax((cand[:, 2] - cand[:, 0]) * (cand[:, 3] - cand[:, 1])))][:4]]

    @staticmethod
    def crop(x, box, m):
        """Square crop of m x the box side around the box from x (1, 3, H, W); zero padding outside; uint8 (3, h, w)."""
        x0, y0, x1, y1 = box
        H, W = x.shape[2:]
        cx, cy, side = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0)
        hs = side * m / 2
        l, t, r, b = int(cx - hs), int(cy - hs), int(cx + hs), int(cy + hs)
        c = torch.zeros((3, b - t, r - l), dtype=torch.uint8, device=x.device)
        sl, st, sr, sb = max(l, 0), max(t, 0), min(r, W), min(b, H)
        if sr > sl and sb > st:
            c[:, st - t:sb - t, sl - l:sr - l] = x[0, :, st:sb, sl:sr].to(torch.uint8)
        return c

    def margins(self, crop):
        """-> tensor [gender margin, smile margin] of one crop on the device."""
        f = self.vis(pixel_values=self.pixels(crop).to(torch.float16)).pooler_output.float()
        f = f / f.norm(dim=-1, keepdim=True)
        sc = {k: f @ v for k, v in self.T.items()}
        return torch.stack([sc["MALE"][0] - sc["FEMALE"][0], sc["HAPPY"][0] - sc["SERIOUS"][0]])


class ClsSystem(ISUSystem):
    def __init__(self, device: str):
        from safetensors.torch import load_file
        t0 = time.time()
        wdir = next(p for p in WEIGHTS if (p / "model.safetensors").exists())
        meta = json.loads((wdir / "meta.json").read_text())
        self.feats, self.vocab = meta["feats"], meta["vocab"]
        self.device = device
        self.net, avis, self.aoti_unpacked = None, None, False
        if str(device).startswith("cuda") and os.environ.get("ISU_AOTI_OFF") != "1" and \
                all((AOTI / f"{n}.pt2").exists() or (AOTI_X / n).is_dir() for n in ("bb", "heads")):
            try:
                self.net, avis = self._load_aoti()
            except Exception as e:  # fall back to the eager modules (same weights)
                print(f"[isu] AOTI packages unusable ({e!r}); eager", file=sys.stderr, flush=True)
                self.net, avis = None, None
        self.aoti_net = self.net is not None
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
        sizes = [len(self.vocab[k]) for k in self.feats]
        self.ncls = max(sizes)
        # (feature, class) -> column of the side-by-side logits; padding (unused classes) points at column 0, masked
        off = np.cumsum([0] + sizes[:-1])
        self.cols = None if len(set(sizes)) == 1 else torch.tensor(
            [[o + min(c, n - 1) for c in range(self.ncls)] for o, n in zip(off, sizes)], device=device)
        self.fz_pos = torch.tensor([p for _, p, _, _ in self.fuse], device=device)
        self.fz_neg = torch.tensor([n for _, _, n, _ in self.fuse], device=device)
        self.fz_lam = torch.tensor([lam for _, _, _, lam in self.fuse], device=device)
        self.prompt = None
        self._set_options(None)
        self.face = None
        if (wdir / "face" / "scrfd_10g.ts").exists() and SIGLIP.exists():
            self.face = FaceExpert(wdir / "face", SIGLIP, device, vis=avis)
        else:
            print("[isu] face expert assets missing; classifier heads only", file=sys.stderr, flush=True)
        # warm-up belongs to load time: both frame sizes (synthetic, real photo), with the detector forced on and gated
        # (the detector's TorchScript executor optimises at its second call), then both crop sizes
        for size in ((W, H), (2 * W, 2 * H)):
            self._predict(Image.new("RGB", size, (90, 90, 90)), force=True)
            self._predict(Image.new("RGB", size, (90, 90, 90)))
        if self.face is not None:
            with torch.inference_mode():
                g = torch.full((1, 3, 300, 300), 90.0, device=device)
                for m in (LOOSE, TIGHT):
                    self.face.margins(self.face.crop(g, [100.0, 100.0, 200.0, 200.0], m)).tolist()
        ec = sys.modules.get("evaluator_cli")  # imported by the caller after this module: still an ISUSystem
        if hasattr(ec, "ISUSystem") and not isinstance(self, ec.ISUSystem) and hasattr(ec.ISUSystem, "register"):
            ec.ISUSystem.register(type(self))
        mode = "eager" if not self.aoti_net else "AOTI net" + (" + vis" if avis is not None else "") + \
            (", unpacked" if self.aoti_unpacked else ", from .pt2")
        print(f"[isu] loaded {wdir} ({mode}) in {time.time() - t0:.1f}s", flush=True)

    def _load_aoti(self):
        """-> (net callable returning the per-feature logits list, SigLIP vision callable or None when vis.pt2 is
        absent); each checked on a probe input."""
        bb, hd = (_aoti_load(n, self.device) for n in ("bb", "heads"))
        self.aoti_unpacked = isinstance(bb, _Unpacked) and isinstance(hd, _Unpacked)
        sizes = [len(self.vocab[k]) for k in self.feats]

        def net(x):  # -> (1, sum of class counts): the 31 features' logits side by side
            return hd(bb(x.contiguous()))

        with torch.inference_mode():
            lg = net(torch.zeros((1, 3, RH, RW), device=self.device))
        if not torch.is_tensor(lg) or lg.shape != (1, sum(sizes)) or not torch.isfinite(lg).all():
            raise RuntimeError("AOTI probe output mismatch")
        vis = None
        vname = VIS_PKG[:-len(".pt2")]
        if (AOTI / VIS_PKG).exists() or (AOTI_X / vname).is_dir():
            try:
                v = _AotiVis(_aoti_load(vname, self.device))
                with torch.inference_mode():
                    pv = v(torch.zeros((1, 3, 384, 384), device=self.device, dtype=torch.float16)).pooler_output
                if pv.shape[0] == 1 and torch.isfinite(pv).all():
                    vis = v
            except Exception as e:
                print(f"[isu] AOTI vis unusable ({e!r}); eager SigLIP", file=sys.stderr, flush=True)
        return net, vis

    def _set_options(self, opts):
        """Allowed classes and output strings per feature from the prompt's answer options; opts None (or a feature
        missing from it) = the fixed vocabulary, never "-" (null truths are not scored)."""
        mask = torch.full((len(self.feats), self.ncls), float("-inf"))
        names, fixed, notes = [], {}, []
        for i, k in enumerate(self.feats):
            v = self.vocab[k]
            if opts is None or k not in opts:
                m = {c: v[c] for c in range(len(v)) if not (self.no_dash[i] and c == 0)}
            else:
                m, new = plan_options(v, opts[k])
                if new:
                    notes.append(f"{k}: no class for {new}")
                if not m:  # nothing to choose from: a valid option still has a chance
                    fixed[k] = (new or [str(opts[k][0])])[0]
            for c in m:
                mask[i, c] = 0.0
            names.append(m)
        no = {"NO"} | _SYN["NO"]
        extra = {k: next((str(o) for o in o_ if _canon(o) in no), str(o_[0]))
                 for k, o_ in (opts or {}).items() if k not in self.feats}
        self.mask, self.names, self.fixed, self.extra = mask.to(self.device), names, fixed, extra
        if opts is not None:
            print(f"[isu] answer options: {sum(k in opts for k in self.feats)}/{len(self.feats)} features in the prompt"
                  f", {len(extra)} unknown" + "".join(f"; {n}" for n in notes), file=sys.stderr, flush=True)

    def set_prompt(self, prompt: str) -> None:
        self.prompt = prompt
        try:
            opts = prompt_options(prompt)
            if opts:
                self._set_options(opts)
        except Exception as e:  # the fixed vocabulary still answers
            print(f"[isu] answer options unreadable ({e!r}); fixed vocabulary", file=sys.stderr, flush=True)
            self._set_options(None)

    def name(self) -> str:
        return "dinov2l-cls-face"

    def heads_input(self, x):
        """(1, 3, h, w) float 0..255 frame -> normalised backbone input (resize to 960x540, then 952x532)."""
        if tuple(x.shape[2:]) != (H, W):
            x = _resize_aa(x, (H, W))
        x = _resize_aa(x, (RH, RW))
        return (x / 255 - self.mean) / self.std

    def face_margins(self, x, zh, force=False):
        """Expert margins [gender, smile] for the frame x given the head log-odds zh, or None (no driver face)."""
        fe = self.face
        fx = fe.launch(x)
        box = fe.driver_box(fx.shape[3])
        if box is None:
            return None
        loose = fe.margins(fe.crop(fx, box, LOOSE))
        if not force and float((zh[1] + self.fz_lam[1] * loose[1]).abs()) > TIGHT_TAU:
            return loose  # the tight crop cannot change the emotion decision
        tight = fe.margins(fe.crop(fx, box, TIGHT))
        return torch.stack([loose[0], (tight[1] + loose[1]) / 2])

    def predict(self, image: Image.Image) -> dict[str, Any]:
        return self._predict(image)

    @torch.inference_mode()
    def _predict(self, image: Image.Image, force: bool = False) -> dict[str, Any]:
        full = image if image.mode == "RGB" else image.convert("RGB")
        x = torch.from_numpy(np.asarray(full, dtype=np.uint8)).to(self.device).permute(2, 0, 1).unsqueeze(0).float()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            logits = self.net(self.heads_input(x))
        # Argmax over the allowed classes (self.mask): never "-" (absent) by default, since features whose true value
        # is null are not scored, so a concrete value is free when the parent object is absent and can still be right
        # when the parent is mispredicted.
        flat = (logits if torch.is_tensor(logits) else torch.cat(logits, -1)).float()
        L = flat.view(len(self.feats), self.ncls) if self.cols is None else flat[0, self.cols]
        picks = (L + self.mask).argmax(-1)
        lp = torch.stack([L[i].log_softmax(-1) for i, _, _, _ in self.fuse])
        zh = lp.gather(1, self.fz_pos[:, None])[:, 0] - lp.gather(1, self.fz_neg[:, None])[:, 0]  # head log-odds
        margins = None
        if self.face is not None:
            if not force and GATE_T is not None and float(zh.abs().min()) > GATE_T:
                margins = torch.zeros_like(zh)  # heads confident about both: the expert term would not change them
            else:
                try:
                    margins = self.face_margins(x, zh, force)
                except Exception as e:  # never lose a prediction to the expert
                    print(f"[isu] face expert failed: {e!r}", file=sys.stderr, flush=True)
        if margins is not None:
            z = zh + margins.float() * self.fz_lam
            picks = torch.cat([picks, torch.where(z > 0, self.fz_pos, self.fz_neg)])
        res = picks.tolist()
        for j, (i, p, n, _) in enumerate(self.fuse if margins is not None else ()):
            c = res[len(self.feats) + j]
            alt = n if c == p else p
            if c in self.names[i]:
                res[i] = c
            elif alt in self.names[i]:  # the fused choice is not an option here
                res[i] = alt
        out = {}
        for i, k in enumerate(self.feats):
            nm = self.names[i]
            out[k] = self.fixed[k] if k in self.fixed else nm[res[i]] if res[i] in nm else next(iter(nm.values()))
        out.update(self.extra)
        return out


def create_system(device: str) -> ClsSystem:
    return ClsSystem(device)
