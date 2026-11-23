"""Component ablation under the 32-condition stress test (paper table).

One network pass per (image, condition); records the raw per-feature head logits, the face-expert margins and whether a
driver face was found. Decoding variants (heads argmax, no-"absent", expert override, log-odds fusion) are applied
offline from these records, so every ablation row comes from the same forward passes.

env ISU_WSET = d2l  -> runs/ft_d2l_f{k} (OOF real) + runs/ft_d2l_all (syn)     [two-stage recipe, aug v1]
               aug2 -> runs/ft_aug2_f{k}  (OOF real) + runs/ft_aug2_all (syn)   [aug v2 fine-tune]
System = eval/system_v7.py (eager, AOTI off, all tokens). Output runs/stress_abl_<wset>/rows.json
"""
import importlib.util, json, os, random, sys, time
from collections import Counter
from pathlib import Path

import torch
from PIL import Image

P = Path(os.environ.get("ISU_ROOT", "."))
sys.path[:0] = [str(P / "starterkit_track_b"), str(P / "remote")]
os.environ["ISU_WEIGHTS"] = str(P / "weights_noroi")
os.environ.setdefault("ISU_SIGLIP", str(P / "models/siglip2"))  # SigLIP2 vision tower (see README, Setup)
os.environ["ISU_AOTI_OFF"] = "1"
WSET = sys.argv[1] if len(sys.argv) > 1 else "aug2"  # aug2 = final recipe, d2l = Stage 2 with the milder augmentation
FOLD = {"d2l": "ft_d2l_f{k}", "aug2": "ft_aug2_f{k}"}[WSET]
ALL = {"d2l": "ft_d2l_all", "aug2": "ft_aug2_all"}[WSET]
OUT = P / f"runs/stress_abl_{WSET}"
OUT.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location("sys_v7", P / "eval/system_v7.py")
v7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v7)
S = v7.create_system("cuda")
assert S.face is not None and getattr(S.net, "keep", None) is None
meta = json.loads((P / "weights/meta.json").read_text())

# perturbations: identical to the earlier stress runs
spec2 = importlib.util.spec_from_file_location("stress_conds", P / "eval/stress_conds.py")
sc = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(sc)
CONDS = sc.CONDS

REC = {}
_fwd = S.net.forward


def fwd(x):
    out = _fwd(x)
    REC["logits"] = [[round(float(v), 4) for v in o.float()[0].tolist()] for o in out]
    return out


S.net.forward = fwd
_db, _sc = S.face.driver_box, S.face.scores


def driver_box(W):
    b = _db(W)
    REC["box"] = b
    return b


def scores(crops):
    m = _sc(crops)
    REC["m"] = m
    return m


S.face.driver_box, S.face.scores = driver_box, scores

split = json.load(open(P / "splits/split.json"))
real_ids = sorted(split["real"])
rng = random.Random(1234)
perm = real_ids[:]; rng.shuffle(perm)
fold_of = {r: k for k in range(5) for r in perm[k::5]}


def num(r):
    return int("".join(c for c in str(r).split("sample_")[-1][:5] if c.isdigit()))


norm = lambda v: None if v is None else str(v).strip().upper()
real = [(r, P / f"data/real/sample_{num(r):05d}_real.jpg", json.load(open(P / f"data/labels/sample_{num(r):05d}.json")))
        for r in real_ids]
syn = [(s, P / f"data_ext/images/{s}.png", json.load(open(P / f"data_ext/labels/{s[:-4]}.json")))
       for s in sorted(split["val_syn"])]
print("wset", WSET, "real", len(real), "syn", len(syn), "folds", Counter(fold_of.values()), flush=True)


def load_weights(run):
    voc = json.loads((P / f"runs/{run}/vocab.json").read_text())
    assert voc == meta["vocab"], f"vocab mismatch {run}"
    S.net.load_state_dict(torch.load(P / f"runs/{run}/model.pt", map_location="cpu"), strict=True)


def run_items(items, tag):
    rows = []
    for stem, ip, lab in items:
        base = Image.open(ip).convert("RGB")
        for name, fn in CONDS.items():
            REC.clear()
            out = S.predict(fn(base, stem))
            m = REC.get("m")
            rows.append({"tag": tag, "stem": stem, "cond": name, "out": out, "logits": REC["logits"],
                         "face": REC.get("box") is not None,
                         "m": None if m is None else [float(v) for v in m.tolist()],
                         "lab": {k: norm(v) for k, v in lab.items() if k in out}})
    return rows


t0 = time.time()
rows = []
for k in range(5):
    load_weights(FOLD.format(k=k))
    rows += run_items([x for x in real if fold_of[x[0]] == k], "real_oof")
    print(f"fold {k} done {time.time() - t0:.0f}s", flush=True)
load_weights(ALL)
rows += run_items(syn, "syn")
print(f"syn done {time.time() - t0:.0f}s", flush=True)
json.dump({"feats": S.feats, "vocab": {k: S.vocab[k] for k in S.feats}, "rows": rows}, open(OUT / "rows.json", "w"))
print(f"DONE {time.time() - t0:.0f}s", flush=True)
