"""Export a cls_train.py run to submission weights: model.safetensors (fp32) + meta.json."""
import os
import json, sys
import os
from pathlib import Path
import os
import torch
import os
from safetensors.torch import save_file
sys.path.insert(0, os.environ.get("ISU_ROOT", "."))
import os
from common import FEATS
import os
from transformers import AutoConfig
run, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
args = json.load(open(run / "args.json"))
sd = {k: v.contiguous() for k, v in torch.load(run / "model.pt", map_location="cpu").items()}
save_file(sd, str(dst / "model.safetensors"))
meta = {"feats": list(FEATS), "vocab": json.load(open(run / "vocab.json")),
        "bb_config": AutoConfig.from_pretrained(args["backbone"]).to_dict(), "run": str(run)}
json.dump(meta, open(dst / "meta.json", "w"), indent=1)
print("exported", len(sd), "tensors to", dst)
