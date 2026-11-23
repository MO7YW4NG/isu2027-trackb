"""Latency ablation of the final (two-stage) system, inference/system.py (Table III): one config per fresh process,
30 real + 100 held-out renders, warm-up on 10, two timed passes, CUDA-synchronised. Run each config three times.
usage: lat_rep.py <config>   config in eager_full | eager_roi | aot_full | aot_roi
Prints load time, mean predict() latency (ms) and how many frames ran the face expert / SigLIP."""
import json, os, shutil, sys, time
from collections import Counter
from pathlib import Path

P = Path(os.environ.get("ISU_ROOT", "."))
CFG = sys.argv[1]
roi = CFG.endswith("roi")
os.environ["ISU_WEIGHTS"] = str(P / ("weights" if roi else "weights_noroi"))
os.environ.setdefault("ISU_SIGLIP", str(P / "models/siglip2"))  # SigLIP2 vision tower (see README, Setup)
os.environ["ISU_AOTI_X"] = str(P / "runs/none")  # load the .pt2 packages (not unpacked copies as in the Docker image)
if CFG.startswith("eager"):
    os.environ["ISU_AOTI_OFF"] = "1"
else:
    src = P / "runs" / ("aoti_roi" if roi else "aoti_full")
    loc = Path(f"/tmp/isu_lat_{CFG}_{os.getpid()}")
    shutil.rmtree(loc, ignore_errors=True); loc.mkdir()
    shutil.copy2(src / "bb_autotune.pt2", loc / "bb.pt2")
    shutil.copy2(src / "heads_autotune.pt2", loc / "heads.pt2")
    shutil.copy2(P / "runs/aoti_roi/vis_b1_autotune.pt2", loc / "vis_b1.pt2")  # the same SigLIP package for both
    os.environ["ISU_AOTI"] = str(loc)

import importlib.util
import torch
from PIL import Image

spec = importlib.util.spec_from_file_location("sys_final", P / "inference/system.py")
M = importlib.util.module_from_spec(spec)
torch.zeros(1, device="cuda"); torch.cuda.synchronize()
t = time.time()
spec.loader.exec_module(M)
S = M.create_system("cuda")
t_load = time.time() - t
print("aoti_net", S.aoti_net, "keep", None if getattr(S.net, "keep", None) is None else len(S.net.keep),
      "det letterboxes", sorted(S.face.det_at), "vis", type(S.face.vis).__name__, flush=True)

split = json.load(open(P / "splits/split.json"))
imgs = [Image.open(P / f"data/real/sample_{i:05d}_real.jpg").convert("RGB") for i in range(30)]
imgs += [Image.open(P / f"data_ext/images/{s}.png").convert("RGB") for s in sorted(split["val_syn"])[:100]]
for im in imgs[:5] + imgs[-5:]:
    S.predict(im)
ST = Counter()
_fm, _mg = S.face_margins, S.face.margins
res, allts, stages = {}, {}, {}
for name, xs in (("real", imgs[:30]), ("syn", imgs[30:])):
    ts = []
    for rep in range(2):
        for im in xs:
            torch.cuda.synchronize(); t = time.perf_counter()
            S.predict(im)
            torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    res[name] = round(1000 * sum(ts) / len(ts), 2)
    allts[name] = ts
    # stage counts (untimed pass, wrapped methods)
    S.face_margins = lambda *a, **k: (ST.update(["expert"]), _fm(*a, **k))[1]
    S.face.margins = lambda *a, **k: (ST.update(["siglip"]), _mg(*a, **k))[1]
    ST.clear()
    for im in xs:
        S.predict(im)
    stages[name] = {"frames": len(xs), "expert": ST["expert"], "siglip_calls": ST["siglip"]}
    S.face_margins, S.face.margins = _fm, _mg
res["all"] = round((30 * res["real"] + 100 * res["syn"]) / 130, 2)
import statistics as st
w = [1000 * t for t in allts["real"] + allts["syn"]]
res["sd_all"] = round(st.pstdev(w), 2)
res["p95_all"] = round(sorted(w)[int(0.95 * len(w))], 2)
print(json.dumps({"cfg": CFG, "load_s": round(t_load, 2), "ms": res, "stages": stages}), flush=True)
