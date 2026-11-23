"""Build-time: keep only the SigLIP2 vision tower, stored in fp16 (system.py loads it in fp16 and never uses the text
tower), so the run-time load reads ~0.8 GB instead of the full fp32 checkpoint. usage: siglip_fp16.py <model dir>"""
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

p = Path(sys.argv[1]) / "model.safetensors"
sd = load_file(str(p))
out = {k: (v.to(torch.float16) if v.is_floating_point() else v).contiguous()
       for k, v in sd.items() if k.startswith("vision_model.")}
assert out, "no vision_model.* tensors"
tmp = p.with_suffix(".tmp")
save_file(out, str(tmp), metadata={"format": "pt"})
tmp.replace(p)
print(f"siglip vision fp16: {len(out)} tensors, {p.stat().st_size >> 20} MB")
