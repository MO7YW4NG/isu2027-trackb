"""AOTInductor package of the SigLIP2 vision tower only, at a given batch size (static shape), max-autotune, as
tools/aoti_build.py builds vis_b1.pt2. Checks the package against the eager module and times it.
march: -march of the package's C++ wrapper, x86-64-v3 by default (the shipped package); use native with compilers
that lack x86-64-v3 (g++ < 11), as for the RTX 3090 latency runs.
usage: aoti_build_vis.py <system_dir> <out_dir> <batch> [march]"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"/tmp/isu_aoti_ind_{os.getpid()}")
os.environ.setdefault("TRITON_CACHE_DIR", f"/tmp/isu_aoti_tri_{os.getpid()}")
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

if not hasattr(torch.compiler, "is_exporting"):
    torch.compiler.is_exporting = lambda: False
# The C++ wrapper is compiled with -march=native by default: tie it to a baseline every x86-64 runner since 2015 has
# (AVX2/FMA/BMI2; AMD Zen and Intel Haswell+), not to the build machine's CPU.
MARCH = sys.argv[4] if len(sys.argv) > 4 else os.environ.get("ISU_MARCH", "x86-64-v3")
if MARCH != "native":
    import torch._inductor.cpp_builder as _cb
    _orig_flags = _cb._get_optimization_cflags

    def _flags(*a, **k):
        return [f"march={MARCH}" if f == "march=native" else f for f in _orig_flags(*a, **k)]

    _cb._get_optimization_cflags = _flags

P = Path(os.environ.get("ISU_ROOT", "."))
SD, OUT, B = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("ISU_WEIGHTS", str(P / "weights"))
os.environ.setdefault("ISU_SIGLIP", str(P / "models/siglip2"))  # SigLIP2 vision tower (see README, Setup)
os.environ["ISU_AOTI_OFF"] = "1"
sys.path[:0] = [str(SD), str(P / "starterkit_track_b")]
import system as S  # noqa: E402

M = S.create_system("cuda")
vis = M.face.vis
print("eager vis", type(vis).__name__, next(vis.parameters()).dtype, flush=True)


class Vis(nn.Module):
    def __init__(self, v):
        super().__init__()
        self.v = v

    def forward(self, px):
        return self.v(pixel_values=px).pooler_output


cfg = {"max_autotune": True, "max_autotune_gemm_backends": "ATEN,TRITON"}
px = torch.randn(B, 3, 384, 384, device="cuda", dtype=torch.float16)
mod = Vis(vis).eval()
t = time.time()
ep = torch.export.export(mod, (px,), strict=False)
te = time.time() - t
path = torch._inductor.aoti_compile_and_package(ep, package_path=str(OUT / f"vis_b{B}_autotune.pt2"),
                                                inductor_configs=cfg)
print(f"vis b{B}: export {te:.1f}s compile {time.time() - t - te:.1f}s size {Path(path).stat().st_size >> 20} MB",
      flush=True)
pkg = torch._inductor.aoti_load_package(path)
with torch.inference_mode():
    for _ in range(3):
        a = pkg(px)
    a = a[0] if isinstance(a, (list, tuple)) else a
    ref = vis(pixel_values=px).pooler_output
    print(f"max |aoti - eager| {float((a.float() - ref.float()).abs().max()):.4g}", flush=True)
    for name, fn in (("aoti", lambda: pkg(px)), ("eager", lambda: vis(pixel_values=px))):
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        print(f"{name} b{B}: {1000 * (time.perf_counter() - t) / 20:.2f} ms", flush=True)
print("DONE", flush=True)
