"""AOTInductor packages of the GPU-heavy modules of the system (prebuilt so that load time has no compile):
  bb.pt2    : DINOv2-L backbone (static ROI token selection if the weights folder has roi_keep.json), input
              (1, 3, 532, 952) fp32 normalized, bf16 autocast inside -> last_hidden_state of the kept tokens
  heads.pt2 : final norm + attention pooling + 31 heads, bf16 autocast inside -> concatenated logits
  vis_b1.pt2: SigLIP2 vision tower, input (1, 3, 384, 384) fp16 (one face crop) -> pooler_output
(backbone + heads as ONE package segfaults in the torch 2.6 AOTI runtime; each part alone runs fine.)
With the static ROI, bb and heads are exported by default in a rewritten form that computes the same products in
fewer kernels: the patch embedding is a gather of the kept patches plus one GEMM (the convolution's stride equals its
kernel) with the interpolated position embedding as a constant, q/k/v are one GEMM per layer, GELU is fused into the
first MLP GEMM (benchmark_epilogue_fusion=False), and the 31 head GEMMs are one multiply-reduce kernel (operands
rounded to bf16 as the autocast Linear rounds them). ISU_AOTI_FORM=reference exports the modules as they are; Table III
was measured with that form, and the packages without the ROI always use it.
The submitted bb/heads were built in the rewritten form with ISU_MARCH=haswell on an RTX 3090 (g++ 9.4), vis_b1 with
ISU_MARCH=x86-64-v3 on an RTX 3070.
usage: aoti_build.py <system_dir> <out_dir> <tag: default|autotune> [weights_dir, default weights]
                     [modules, default bb,heads,vis_b1]"""
import copy, os, sys, time
from pathlib import Path

os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/isu_aoti_ind")
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/isu_aoti_tri")
import torch
import torch.nn as nn
import torch.nn.functional as F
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
MODS = (sys.argv[5] if len(sys.argv) > 5 else "bb,heads,vis_b1").split(",")
os.environ.setdefault("ISU_SIGLIP", str(P / "models/siglip2"))  # SigLIP2 vision tower (see README, Setup)
os.environ["ISU_AOTI_OFF"] = "1"  # export the eager modules
sys.path[:0] = [str(SD), str(P / "starterkit_track_b")]
import system as S  # noqa: E402

M = S.create_system("cuda")
REWRITE = os.environ.get("ISU_AOTI_FORM", "rewritten") != "reference" and M.net.keep is not None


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


class BBF(nn.Module):  # BB with the static ROI, the same arithmetic per token in fewer and larger kernels
    def __init__(self, net):
        super().__init__()
        bb, keep = net.bb, net.keep
        assert int(keep[0]) == 0 and int(keep[1:].min()) >= 1  # CLS first, then patch tokens
        self.layers, self.ln = copy.deepcopy(bb.encoder.layer), bb.layernorm
        E = bb.embeddings
        conv = E.patch_embeddings.projection
        assert conv.kernel_size == conv.stride == (14, 14) and conv.padding == (0, 0)
        self.ps, self.gh, self.gw = 14, S.RH // 14, S.RW // 14
        with torch.no_grad():
            pos = E.interpolate_pos_encoding(torch.zeros(1, 1 + self.gh * self.gw, 1024, device=keep.device), S.RH, S.RW)
            assert pos.dtype == torch.float32 and E.cls_token.dtype == torch.float32
            self.register_buffer("c0", (E.cls_token + pos[:, :1]).clone(), persistent=False)  # CLS + its position
            self.register_buffer("pk", pos[:, keep[1:]].clone(), persistent=False)  # kept patches' positions
            self.register_buffer("kp", (keep[1:] - 1).clone(), persistent=False)
            self.register_buffer("wc", conv.weight.reshape(conv.weight.shape[0], -1).clone(), persistent=False)
            self.register_buffer("bc", conv.bias.clone(), persistent=False)
        for i, L in enumerate(self.layers):
            A = L.attention
            self.register_buffer(f"wq{i}", torch.cat([A.q_proj.weight, A.k_proj.weight, A.v_proj.weight]).clone(),
                                 persistent=False)
            self.register_buffer(f"bq{i}", torch.cat([A.q_proj.bias, A.k_proj.bias, A.v_proj.bias]).clone(),
                                 persistent=False)
            del A.q_proj, A.k_proj, A.v_proj  # not packaged twice

    def embed(self, x):
        p = self.ps
        xb = x.to(self.wc.dtype)  # what the conv did to its input
        pt = xb.view(3, self.gh, p, self.gw, p).permute(1, 3, 0, 2, 4).reshape(self.gh * self.gw, 3 * p * p)[self.kp]
        e = F.linear(pt, self.wc, self.bc)  # (kept patches, 1024)
        return torch.cat([self.c0, e.float().unsqueeze(0) + self.pk], 1)

    def attn(self, i, L, y):
        A = L.attention
        n = y.shape[1]
        qkv = F.linear(y, getattr(self, f"wq{i}"), getattr(self, f"bq{i}"))
        q, k, v = qkv.view(1, n, 3, A.num_attention_heads, A.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, scale=A.scaling, is_causal=False)
        return A.o_proj(o.transpose(1, 2).reshape(1, n, -1).contiguous())

    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.embed(x)
            for i, L in enumerate(self.layers):
                h = L.layer_scale1(self.attn(i, L, L.norm1(h))) + h
                h = L.layer_scale2(L.mlp(L.norm2(h))) + h
            return self.ln(h)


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


class HeadsBatch(nn.Module):
    """Heads with the 31 head GEMMs as one kernel: logit j = <W[j], z[row(j)]> + b[j], operands rounded to bf16 as the
    autocast Linear rounds them, accumulated in fp32, result rounded to bf16 (as the GEMM returns it)."""
    def __init__(self, n):
        super().__init__()
        self.norm, self.attn, self.q = n.norm, n.attn, n.q
        W = torch.cat([hd.weight for hd in n.heads]).detach()
        b = torch.cat([hd.bias for hd in n.heads]).detach()
        rows = torch.cat([torch.full((hd.weight.shape[0],), i) for i, hd in enumerate(n.heads)]).to(W.device)
        self.register_buffer("W", W.to(torch.bfloat16).float().clone(), persistent=False)
        self.register_buffer("b", b.to(torch.bfloat16).float().clone(), persistent=False)
        self.register_buffer("rows", rows, persistent=False)

    def forward(self, h):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.norm(h)
            q = self.q.unsqueeze(0).expand(h.size(0), -1, -1)
            z, _ = self.attn(q, h, h, need_weights=False)
            z = z + q
        zr = z[0].to(torch.bfloat16).float()[self.rows]
        return ((zr * self.W).sum(-1) + self.b).to(torch.bfloat16).unsqueeze(0)


class Vis(nn.Module):
    def __init__(self, v):
        super().__init__()
        self.v = v

    def forward(self, px):
        return self.v(pixel_values=px).pooler_output


cfg = {} if TAG == "default" else {"max_autotune": True, "max_autotune_gemm_backends": "ATEN,TRITON"}
cfgs = {"bb": dict(cfg, benchmark_epilogue_fusion=False) if REWRITE else cfg, "heads": cfg, "vis_b1": cfg}
x = torch.randn(1, 3, S.RH, S.RW, device="cuda")
ntok = 1 + (S.RH // 14) * (S.RW // 14) if M.net.keep is None else len(M.net.keep)
h = torch.randn(1, ntok, M.net.norm.normalized_shape[0], device="cuda")  # not an inference tensor
print("backbone tokens", ntok, "form", "rewritten" if REWRITE else "reference", flush=True)
px = torch.randn(1, 3, 384, 384, device="cuda", dtype=torch.float16)
mods = {"bb": (lambda: (BBF if REWRITE else BB)(M.net), (x,)),
        "heads": (lambda: (HeadsBatch if REWRITE else Heads)(M.net), (h,)),
        "vis_b1": (lambda: Vis(M.face.vis), (px,))}
pk = {}
for name in MODS:
    make, args = mods[name]
    mod = make().eval()
    t = time.time()
    ep = torch.export.export(mod, args, strict=False)
    te = time.time() - t
    pk[name] = torch._inductor.aoti_compile_and_package(ep, package_path=str(OUT / f"{name}_{TAG}.pt2"),
                                                        inductor_configs=cfgs[name])
    print(f"{name} {TAG}: export {te:.1f}s compile {time.time() - t - te:.1f}s "
          f"size {Path(pk[name]).stat().st_size >> 20} MB", flush=True)
# checks vs the eager modules (fresh loads)
m = {k: torch._inductor.aoti_load_package(v) for k, v in pk.items()}
with torch.inference_mode():
    if "bb" in m and "heads" in m:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ref = torch.cat([o.float() for o in M.net(x)], -1)
        print(f"chained net max logit diff {float((m['heads'](m['bb'](x)).float() - ref).abs().max()):.4g}", flush=True)
    if "vis_b1" in m:
        dv = float((m["vis_b1"](px).float() - M.face.vis(pixel_values=px).pooler_output.float()).abs().max())
        print(f"vis max diff {dv:.4g}", flush=True)
print("DONE", flush=True)
