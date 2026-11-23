"""AOTInductor packages of the GPU-heavy modules of the v6 system (prebuilt so that load time has no compile):
  bb.pt2    : DINOv2-L backbone (+ ROI token selection if the weights have roi_keep.json), input (1, 3, 532, 952) fp32
              normalised, bf16 autocast inside -> last_hidden_state
  heads.pt2 : final norm + attention pooling + 31 heads, bf16 autocast inside -> concatenated logits
  vis_b1.pt2: SigLIP2 vision tower, input (1, 3, 384, 384) fp16 (one face crop) -> pooler_output
(backbone + heads as ONE package segfaults in the torch 2.6 AOTI runtime; each part alone runs fine.)
The shipped bb/heads were built with ISU_MARCH=native on an RTX 3090, vis_b1 with ISU_MARCH=x86-64-v3 on an RTX 3070.
usage: aoti_build.py <system_dir> <out_dir> <tag: default|autotune> [weights_dir, default weights]"""
import os, sys, time
from pathlib import Path

os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/isu_aoti_ind")
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/isu_aoti_tri")
import torch
import torch.nn as nn
if not hasattr(torch.compiler, "is_exporting"):
    torch.compiler.is_exporting = lambda: False
# -march of the packages' C++ wrapper (inductor's default is native = the build machine's CPU)
MARCH = os.environ.get("ISU_MARCH", "native")
if MARCH != "native":
    import torch._inductor.cpp_builder as _cb
    _orig_flags = _cb._get_optimization_cflags
    _cb._get_optimization_cflags = lambda *a, **k: [f"march={MARCH}" if f == "march=native" else f
                                                    for f in _orig_flags(*a, **k)]

P = Path(os.environ.get("ISU_ROOT", "."))
SD, OUT, TAG = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
OUT.mkdir(parents=True, exist_ok=True)
os.environ["ISU_WEIGHTS"] = str(P / (sys.argv[4] if len(sys.argv) > 4 else "weights"))
os.environ.setdefault("ISU_SIGLIP", str(P / "models/siglip2"))  # SigLIP2 vision tower (see README, Setup)
os.environ["ISU_AOTI_OFF"] = "1"  # export the eager modules
sys.path[:0] = [str(SD), str(P / "starterkit_track_b")]
import system as S  # noqa: E402

M = S.create_system("cuda")


class BB(nn.Module):  # = Net.features (optional static ROI token selection after the embeddings)
    def __init__(self, net):
        super().__init__()
        self.bb = net.bb
        self.register_buffer("keep", None if net.keep is None else net.keep.clone(), persistent=False)

    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if self.keep is None:
                return self.bb(pixel_values=x).last_hidden_state
            h = self.bb.embeddings(x)[:, self.keep]
            for layer in self.bb.encoder.layer:
                o = layer(h)
                h = o[0] if isinstance(o, (tuple, list)) else o
            return self.bb.layernorm(h)


class Heads(nn.Module):  # = Net.forward after the backbone
    def __init__(self, n):
        super().__init__()
        self.norm, self.attn, self.heads, self.q = n.norm, n.attn, n.heads, n.q  # not the backbone

    def forward(self, h):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.norm(h)
            q = self.q.unsqueeze(0).expand(h.size(0), -1, -1)
            z, _ = self.attn(q, h, h, need_weights=False)
            z = z + q
            return torch.cat([hd(z[:, i]) for i, hd in enumerate(self.heads)], -1)


class Vis(nn.Module):
    def __init__(self, v):
        super().__init__()
        self.v = v

    def forward(self, px):
        return self.v(pixel_values=px).pooler_output


cfg = {} if TAG == "default" else {"max_autotune": True, "max_autotune_gemm_backends": "ATEN,TRITON"}
x = torch.randn(1, 3, S.RH, S.RW, device="cuda")
ntok = 1 + (S.RH // 14) * (S.RW // 14) if M.net.keep is None else len(M.net.keep)
h = torch.randn(1, ntok, M.net.norm.normalized_shape[0], device="cuda")  # not an inference tensor
print("backbone tokens", ntok, flush=True)
px = torch.randn(1, 3, 384, 384, device="cuda", dtype=torch.float16)
pk = {}
for name, mod, args in (("bb", BB(M.net), (x,)), ("heads", Heads(M.net), (h,)), ("vis_b1", Vis(M.face.vis), (px,))):
    mod.eval()
    t = time.time()
    ep = torch.export.export(mod, args, strict=False)
    te = time.time() - t
    pk[name] = torch._inductor.aoti_compile_and_package(ep, package_path=str(OUT / f"{name}_{TAG}.pt2"),
                                                        inductor_configs=cfg)
    print(f"{name} {TAG}: export {te:.1f}s compile {time.time() - t - te:.1f}s "
          f"size {Path(pk[name]).stat().st_size >> 20} MB", flush=True)
# chained check vs eager (fresh loads)
m = {k: torch._inductor.aoti_load_package(v) for k, v in pk.items()}
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    ref = torch.cat([o.float() for o in M.net(x)], -1)
with torch.inference_mode():
    y = m["heads"](m["bb"](x)).float()
    dv = float((m["vis_b1"](px).float() - M.face.vis(pixel_values=px).pooler_output.float()).abs().max())
print(f"chained net max logit diff {float((y - ref).abs().max()):.4g}  vis max diff {dv:.4g}", flush=True)
print("DONE", flush=True)
