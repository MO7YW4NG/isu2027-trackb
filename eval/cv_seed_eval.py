"""Multi-seed CV variant (env ISU_FOLDSEED, ISU_RUNPFX, ISU_REAL_ONLY=1) of the ROI token-drop variant of stress_aug2.py: env ISU_KEEP=<keep.npy> (or "none" = full tokens, same layer loop),
ISU_TAG names the output dir runs/stress_roi_<tag>. System = eval/system_v7.py (eager, AOTI off).
Robustness stress test under capture perturbations.

real: 30 public real photos, out-of-fold (fold-k classifier weights for fold-k photos; face expert is training-free)
      + in-sample with the submitted weights (flip analysis only).
syn:  400 val_syn scenes (excluded from training), submitted weights.
Per condition: scored errors vs labels, prediction flips vs the clean image, driver-face found rate, face-margin flips.
"""
import hashlib, importlib.util, io, json, os, random, sys, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter

P = Path(os.environ.get("ISU_ROOT", "."))
sys.path[:0] = [str(P / "starterkit_track_b")]
os.environ["ISU_WEIGHTS"] = str(P / "weights_noroi")
os.environ.setdefault("ISU_SIGLIP", str(P / "models/siglip2"))  # SigLIP2 vision tower (see README, Setup)
os.environ["ISU_AOTI_OFF"] = "1"
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--tag", default="roi")
_ap.add_argument("--keep", default=str(P / "runs/roi/keep.npy"), help="patch mask from roi/make_roi_keep.py, or none")
_ap.add_argument("--fold_seed", type=int, default=1234)
_ap.add_argument("--runpfx", default="ft_aug2_f")
_ap.add_argument("--real_only", action="store_true")
ARGS = _ap.parse_args()
OUT = P / f"runs/stress_roi_{ARGS.tag}_s{ARGS.fold_seed}"
OUT.mkdir(parents=True, exist_ok=True)
RUNPFX = ARGS.runpfx
REAL_ONLY = ARGS.real_only

spec = importlib.util.spec_from_file_location("sys_v3", P / "eval/system_v7.py")
v3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v3)
S = v3.create_system("cuda")
assert S.face is not None
meta = json.loads((P / "weights/meta.json").read_text())
_keep = ARGS.keep
_idx = None if _keep == "none" else torch.tensor(
    [0] + [1 + i for i in np.flatnonzero(np.load(_keep).reshape(-1))], device="cuda")
print("ROI keep", _keep, "tokens", "all" if _idx is None else len(_idx), flush=True)


def _roi_forward(x, net=S.net):
    bb = net.bb
    h = bb.embeddings(x)
    if _idx is not None:
        h = h[:, _idx]
    for l in bb.encoder.layer:
        o = l(h)
        h = o[0] if isinstance(o, (tuple, list)) else o
    h = net.norm(bb.layernorm(h))
    q = net.q.unsqueeze(0).expand(h.size(0), -1, -1)
    z, _ = net.attn(q, h, h, need_weights=False)
    z = z + q
    return [hd(z[:, i]) for i, hd in enumerate(net.heads)]


S.net.forward = _roi_forward

# ---- capture hooks: driver box found? face margins ----
REC = {}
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


# ---- perturbations (s = width / 960 so pixel-scale ops are resolution relative) ----
def _seed(stem, name):
    return int(hashlib.md5(f"{stem}|{name}".encode()).hexdigest()[:8], 16)


def resize(f):
    return lambda im, st: im.resize((round(im.width * f), round(im.height * f)), Image.BICUBIC)


def jpeg(q):
    def g(im, st):
        b = io.BytesIO(); im.save(b, "JPEG", quality=q); b.seek(0)
        return Image.open(b).convert("RGB")
    return g


def enh(cls, f):
    return lambda im, st: cls(im).enhance(f)


def wb(r, b):
    def g(im, st):
        a = np.asarray(im).astype(np.float32)
        a[..., 0] *= r; a[..., 2] *= b
        return Image.fromarray(a.clip(0, 255).round().astype(np.uint8))
    return g


def gamma(gm):
    def g(im, st):
        a = np.asarray(im).astype(np.float32) / 255
        return Image.fromarray((255 * a ** gm).clip(0, 255).round().astype(np.uint8))
    return g


def blur(r):
    return lambda im, st: im.filter(ImageFilter.GaussianBlur(r * im.width / 960))


def noise(sd):
    def g(im, st):
        rng = np.random.default_rng(_seed(st, f"noise{sd}"))
        a = np.asarray(im).astype(np.float32) + rng.normal(0, sd, (im.height, im.width, 3))
        return Image.fromarray(a.clip(0, 255).round().astype(np.uint8))
    return g


def sharpen(im, st):
    return im.filter(ImageFilter.UnsharpMask(radius=2 * im.width / 960, percent=150, threshold=2))


def rot(d):
    return lambda im, st: im.rotate(d, resample=Image.BICUBIC, fillcolor=(0, 0, 0))


def zoom(f):  # f > 0: crop f of each side (zoom in); f < 0: pad |f| black border (zoom out)
    def g(im, st):
        W, H = im.size
        if f > 0:
            dx, dy = round(W * f), round(H * f)
            return im.crop((dx, dy, W - dx, H - dy)).resize((W, H), Image.BICUBIC)
        dx, dy = round(W * -f), round(H * -f)
        c = Image.new("RGB", (W + 2 * dx, H + 2 * dy)); c.paste(im, (dx, dy))
        return c.resize((W, H), Image.BICUBIC)
    return g


def shift(fx):
    return lambda im, st: im.transform(im.size, Image.AFFINE, (1, 0, -fx * im.width, 0, 1, 0), Image.BICUBIC,
                                       fillcolor=(0, 0, 0))


def aspect43(im, st):  # same content, stored as 4:3 (horizontal squeeze)
    return im.resize((round(im.height * 4 / 3), im.height), Image.BICUBIC)


def phone(im, st):  # different camera: lower res + warm WB + sensor noise + JPEG
    im = resize(0.67)(im, st); im = wb(1.08, 0.92)(im, st); im = noise(5)(im, st)
    return jpeg(40)(im, st)


CONDS = {
    "clean": lambda im, st: im,
    "res_0.67": resize(0.67), "res_0.5": resize(0.5), "res_0.33": resize(0.33),
    "jpeg_50": jpeg(50), "jpeg_25": jpeg(25), "jpeg_10": jpeg(10),
    "bright_0.5": enh(ImageEnhance.Brightness, 0.5), "bright_0.7": enh(ImageEnhance.Brightness, 0.7),
    "bright_1.4": enh(ImageEnhance.Brightness, 1.4), "gamma_1.5": gamma(1.5), "gamma_0.67": gamma(0.67),
    "contrast_0.6": enh(ImageEnhance.Contrast, 0.6), "contrast_1.4": enh(ImageEnhance.Contrast, 1.4),
    "sat_0.5": enh(ImageEnhance.Color, 0.5), "sat_1.5": enh(ImageEnhance.Color, 1.5),
    "wb_warm": wb(1.12, 0.88), "wb_cool": wb(0.88, 1.12),
    "blur_1": blur(1), "blur_2": blur(2), "noise_8": noise(8), "noise_16": noise(16), "sharpen": sharpen,
    "rot_+3": rot(3), "rot_-3": rot(-3), "rot_+6": rot(6),
    "zoom_in_5": zoom(0.05), "zoom_out_5": zoom(-0.05), "shift_+4": shift(0.04), "shift_-4": shift(-0.04),
    "aspect_4x3": aspect43, "phone_combo": phone,
}

# ---- data ----
split = json.load(open(P / "splits/split.json"))
real_ids = sorted(split["real"])
rng = random.Random(ARGS.fold_seed)
perm = real_ids[:]; rng.shuffle(perm)
fold_of = {r: k for k in range(5) for r in perm[k::5]}


def num(r):
    return int("".join(c for c in str(r).split("sample_")[-1][:5] if c.isdigit()))


def load_lab(p):
    return json.load(open(p))


norm = lambda v: None if v is None else str(v).strip().upper()
real = [(r, P / f"data/real/sample_{num(r):05d}_real.jpg", load_lab(P / f"data/labels/sample_{num(r):05d}.json"))
        for r in real_ids]
syn = [(s, P / f"data_ext/images/{s}.png", load_lab(P / f"data_ext/labels/{s[:-4]}.json"))
       for s in sorted(split["val_syn"])]
print("real", len(real), "syn", len(syn), "folds", Counter(fold_of.values()), flush=True)


def load_weights(path):
    sd = torch.load(path, map_location="cpu") if str(path).endswith(".pt") else None
    if sd is None:
        from safetensors.torch import load_file
        sd = load_file(str(path))
    S.net.load_state_dict(sd, strict=True)


def check_vocab(run):
    voc = json.loads((P / f"runs/{run}/vocab.json").read_text())
    assert voc == meta["vocab"], f"vocab mismatch {run}"


def run_items(items, tag):
    rows = []
    for stem, ip, lab in items:
        base = Image.open(ip).convert("RGB")
        for name, fn in CONDS.items():
            im = fn(base, stem)
            REC.clear()
            out = S.predict(im)
            m = REC.get("m")
            rows.append({"tag": tag, "stem": stem, "cond": name, "size": im.size, "out": out,
                         "face": REC.get("box") is not None, "m": None if m is None else [float(v) for v in m.tolist()],
                         "lab": {k: norm(v) for k, v in lab.items() if k in out}})
    return rows


t0 = time.time()
rows = []
for k in range(5):
    check_vocab(f"{RUNPFX}{k}")
    load_weights(P / f"runs/{RUNPFX}{k}/model.pt")
    rows += run_items([x for x in real if fold_of[x[0]] == k], "real_oof")
    print(f"fold {k} done {time.time() - t0:.0f}s", flush=True)
if not REAL_ONLY:
    load_weights(P / "runs/ft_aug2_all/model.pt")
    rows += run_items(real, "real_ins")
    print(f"real_ins done {time.time() - t0:.0f}s", flush=True)
    rows += run_items(syn, "syn")
    print(f"syn done {time.time() - t0:.0f}s", flush=True)
json.dump(rows, open(OUT / "rows.json", "w"))

# ---- summary ----
clean = {(r["tag"], r["stem"]): r for r in rows if r["cond"] == "clean"}
summary = {}
for tag in ("real_oof", "real_ins", "syn"):
    print(f"\n== {tag}  (err = scored errors, flip = scored features changed vs clean, flipAll = any of 31,"
          f" scenes = scenes with any scored error, face = driver face found, mflip = gender/emotion margin sign flips)")
    for name in CONDS:
        rs = [r for r in rows if r["tag"] == tag and r["cond"] == name]
        err = flip = flip_all = scenes = face = mflip = 0
        ferr, fflip = Counter(), Counter()
        for r in rs:
            c = clean[(tag, r["stem"])]
            bad = False
            for f, y in r["lab"].items():
                if y is None:
                    continue
                if norm(r["out"][f]) != y:
                    err += 1; ferr[f] += 1; bad = True
                if r["out"][f] != c["out"][f]:
                    flip += 1; fflip[f] += 1
            flip_all += sum(r["out"][f] != c["out"][f] for f in r["out"])
            scenes += bad
            face += r["face"]
            if r["m"] is not None and c["m"] is not None:
                mflip += sum((a > 0) != (b > 0) for a, b in zip(r["m"], c["m"]))
        summary[(tag, name)] = dict(n=len(rs), err=err, flip=flip, flipAll=flip_all, scenes=scenes, face=face,
                                    mflip=mflip, ferr=dict(ferr.most_common(4)), fflip=dict(fflip.most_common(4)))
        s = summary[(tag, name)]
        print(f"{name:13s} n={s['n']:3d} err={err:3d} scenes={scenes:3d} flip={flip:3d} flipAll={flip_all:3d} "
              f"face={face:3d} mflip={mflip:2d} ferr={s['ferr']} fflip={s['fflip']}", flush=True)
json.dump({f"{a}|{b}": v for (a, b), v in summary.items()}, open(OUT / "summary.json", "w"), indent=1)
print(f"\nDONE {time.time() - t0:.0f}s", flush=True)
