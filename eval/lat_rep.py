"""Repeat-run latency (adds per-image SD and p95) of the latency ablation of the submitted system (cand_v8): one config per fresh process.
usage: lat_abl.py <config>   config in eager_full | eager_roi | aot_full | aot_roi
Prints load time and mean predict() latency (ms) over 30 real + 100 val_syn images after warm-up."""
import json, os, shutil, sys, time
from pathlib import Path

P = Path(os.environ.get("ISU_ROOT", "."))
CFG = sys.argv[1]
roi = CFG.endswith("roi")
os.environ["ISU_WEIGHTS"] = str(P / ("weights_bf16_roi" if roi else "weights_bf16"))
if CFG.startswith("eager"):
    os.environ["ISU_AOTI_OFF"] = "1"
else:
    src, tag = (P / "aoti_v8", "autotune") if roi else (P / "aoti2", "autotune")
    loc = Path(f"/tmp/isu_lat_abl_{CFG}")
    shutil.rmtree(loc, ignore_errors=True); loc.mkdir()
    for n in ("bb", "heads", "vis"):
        shutil.copy2(src / f"{n}_{tag}.pt2", loc / f"{n}.pt2")
    os.environ["ISU_AOTI"] = str(loc)
sys.path[:0] = [str(P / "starterkit_track_b")]

import importlib.util
import torch
from PIL import Image

spec = importlib.util.spec_from_file_location("sys_v8", P / "cand_v8/system.py")
v8 = importlib.util.module_from_spec(spec)
torch.zeros(1, device="cuda"); torch.cuda.synchronize()
t = time.time()
spec.loader.exec_module(v8)
S = v8.create_system("cuda")
t_load = time.time() - t
print("aoti_net", getattr(S, "aoti_net", None) is not None, "keep",
      None if getattr(S, "net", None) is None or getattr(S.net, "keep", None) is None else len(S.net.keep), flush=True)

split = json.load(open(P / "runs/q35_9b_udora_r32_e2/split.json"))
imgs = [Image.open(P / f"data/real/sample_{i:05d}_real.jpg").convert("RGB") for i in range(30)]
imgs += [Image.open(P / f"data_ext/images/{s}.png").convert("RGB") for s in sorted(split["val_syn"])[:100]]
for im in imgs[:5] + imgs[-5:]:
    S.predict(im)
res, allts = {}, {}
for name, xs in (("real", imgs[:30]), ("syn", imgs[30:])):
    ts = []
    for _ in range(2):
        for im in xs:
            torch.cuda.synchronize(); t = time.perf_counter()
            S.predict(im)
            torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    res[name] = round(1000 * sum(ts) / len(ts), 2)
    allts[name] = ts
res["all"] = round((30 * res["real"] + 100 * res["syn"]) / 130, 2)
import statistics as st
w = [1000 * t for t in allts["real"] + allts["syn"]]  # pooled, same 30:100 weighting as "all"
res["sd_all"] = round(st.pstdev(w), 2)
res["p95_all"] = round(sorted(w)[int(0.95 * len(w))], 2)
print(json.dumps({"cfg": CFG, "load_s": round(t_load, 2), "ms": res}), flush=True)
