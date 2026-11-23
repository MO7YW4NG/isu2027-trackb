"""ISU Track B: vision backbone + per-feature attention-pooled classification heads.

usage: python cls_train.py --exp NAME [--backbone facebook/dinov2-large] [--epochs 8] ...
Train on data_ext synthetic minus val_syn (split.json); evaluate on val_syn + 30 public real.
--real_folds K --fold i : also train on real images not in fold i (oversampled), eval on fold i.
--init CKPT : start from a checkpoint (e.g. short real fine-tune).
"""
import argparse, json, math, os, random, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

P = Path(os.environ.get("ISU_ROOT", "."))
sys.path.insert(0, str(P))
from common import FEATS, augment, augment_v2, load_image, score  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True)
ap.add_argument("--backbone", default="facebook/dinov2-large")
ap.add_argument("--res", default="952x532")
ap.add_argument("--epochs", type=float, default=8)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--head_lr", type=float, default=1e-3)
ap.add_argument("--wd", type=float, default=0.05)
ap.add_argument("--warmup", type=int, default=300)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--real_folds", type=int, default=0)
ap.add_argument("--real_all", type=int, default=0)
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--real_rep", type=int, default=40)
ap.add_argument("--no_syn", type=int, default=0)
ap.add_argument("--init", default="")
ap.add_argument("--real_ignore_null", type=int, default=1)
ap.add_argument("--gc", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--fold_seed", type=int, default=1234)  # shuffles the real photos into folds
ap.add_argument("--max_steps", type=int, default=0)
ap.add_argument("--aug", type=int, default=1)
args = ap.parse_args()
RW, RH = map(int, args.res.split("x"))
out = P / "runs" / args.exp
out.mkdir(parents=True, exist_ok=True)
json.dump(vars(args), open(out / "args.json", "w"), indent=1)
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(out / "log.txt", "a") as f:
        f.write(s + "\n")


# ---------------- data ----------------
def lab(path):
    return json.loads(Path(path).read_text())


split = json.load(open(P / "runs/q35_9b_udora_r32_e2/split.json"))
val_ids = set(split["val_syn"])
syn_all = sorted(p.stem for p in (P / "data_ext/images").glob("*_sim.png"))
syn_tr = [s for s in syn_all if s not in val_ids]
syn_va = sorted(val_ids)
real_ids = sorted(split["real"])
real_tr, real_va = [], real_ids
if args.real_folds:
    rng = random.Random(args.fold_seed)
    perm = real_ids[:]; rng.shuffle(perm)
    real_va = sorted(perm[args.fold::args.real_folds])
    real_tr = [r for r in real_ids if r not in real_va]
if args.real_all:
    real_tr = real_ids[:]  # final model: train on all 30 (real eval below is in-sample)


def item_syn(s):
    return (P / f"data_ext/images/{s}.png", lab(P / f"data_ext/labels/{s[:-4]}.json"))


def item_real(s):
    return (P / f"data/real/{s}_real.jpg", lab(P / f"data/labels/{s}.json"))


train_items = ([] if args.no_syn else [item_syn(s) for s in syn_tr]) + [item_real(s) for s in real_tr] * args.real_rep
val_sets = {"syn": [(s, *item_syn(s)) for s in syn_va], "real": [(s, *item_real(s)) for s in real_va]}

# class vocab: values seen in all synthetic labels (+ '-' for null)
VOCAB = {k: ["-"] for k in FEATS}
for s in syn_all:
    for k, v in lab(P / f"data_ext/labels/{s[:-4]}.json").items():
        if k in VOCAB and v is not None and str(v).strip().upper() not in VOCAB[k]:
            VOCAB[k].append(str(v).strip().upper())
for k in VOCAB:
    VOCAB[k] = ["-"] + sorted(VOCAB[k][1:])
json.dump(VOCAB, open(out / "vocab.json", "w"), indent=1)


def target(label, real=False):
    t = []
    for k in FEATS:
        v = label.get(k)
        if v is None and real and args.real_ignore_null:
            t.append(-100)  # real photos: learn only annotated values, never '-' for attribute heads
            continue
        v = "-" if v is None else str(v).strip().upper()
        t.append(VOCAB[k].index(v) if v in VOCAB[k] else -100)
    return torch.tensor(t)


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def to_tensor(im):
    im = im.resize((RW, RH), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255
    return (x - MEAN) / STD


class DS(torch.utils.data.Dataset):
    def __init__(self, items, train):
        self.items, self.train = items, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i][-2:]
        im = load_image(path)
        if self.train:
            im = (augment_v2 if args.aug == 2 else augment)(im, random.Random())
        return to_tensor(im), target(label, real=str(path).endswith("_real.jpg"))


# ---------------- model ----------------
class Net(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        from transformers import AutoModel
        self.bb = AutoModel.from_pretrained(backbone, attn_implementation="sdpa")
        d = self.bb.config.hidden_size
        self.q = nn.Parameter(torch.randn(len(FEATS), d) * 0.02)
        self.norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, 8, batch_first=True)
        self.heads = nn.ModuleList(nn.Linear(d, len(VOCAB[k])) for k in FEATS)

    def forward(self, x):
        h = self.bb(pixel_values=x).last_hidden_state
        h = self.norm(h)
        q = self.q.unsqueeze(0).expand(h.size(0), -1, -1)
        z, _ = self.attn(q, h, h, need_weights=False)
        z = z + q
        return [hd(z[:, i]) for i, hd in enumerate(self.heads)]


dev = "cuda"
net = Net(args.backbone).to(dev)
if args.gc:
    net.bb.gradient_checkpointing_enable()
if args.init:
    net.load_state_dict(torch.load(args.init, map_location="cpu"), strict=True)

bb_p = list(net.bb.parameters())
hd_p = [p for n, p in net.named_parameters() if not n.startswith("bb.")]
opt = torch.optim.AdamW([{"params": bb_p, "lr": args.lr}, {"params": hd_p, "lr": args.head_lr}], weight_decay=args.wd)
dl = torch.utils.data.DataLoader(DS(train_items, True), batch_size=args.bs, shuffle=True, num_workers=args.workers,
                                 drop_last=True, pin_memory=True, persistent_workers=True)
total = int(len(dl) * args.epochs) if not args.max_steps else args.max_steps
base_lrs = [g["lr"] for g in opt.param_groups]


def set_lr(step):
    w = min(1.0, (step + 1) / args.warmup)
    c = 0.5 * (1 + math.cos(math.pi * min(1.0, step / max(1, total))))
    for g, b in zip(opt.param_groups, base_lrs):
        g["lr"] = b * w * c


@torch.no_grad()
def evaluate(tag):
    net.eval()
    res = {}
    for name, items in val_sets.items():
        if not items:
            continue
        dlv = torch.utils.data.DataLoader(DS(items, False), batch_size=8, num_workers=4)
        preds, ok, n, exact, per = [], 0, 0, 0, {}
        idx = 0
        t0 = time.time()
        for x, _ in dlv:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(x.to(dev, non_blocking=True))
            am = [l.float().argmax(-1).cpu() for l in logits]
            for b in range(x.size(0)):
                sid, _, label = items[idx]; idx += 1
                pred = {k: VOCAB[k][am[i][b]] for i, k in enumerate(FEATS)}
                pred = {k: v for k, v in pred.items() if v != "-"}
                m = score(pred, label)
                ok += sum(m.values()); n += len(m); exact += all(m.values())
                for k, v in m.items():
                    per.setdefault(k, [0, 0]); per[k][0] += v; per[k][1] += 1
                errs = {k: [str(label[k]).upper(), pred.get(k)] for k, v in m.items() if not v}
                preds.append({"id": sid, "errors": errs})
        res[name] = {"acc": ok / max(1, n), "errors": n - ok, "n": n, "exact": exact / len(items),
                     "sec": (time.time() - t0) / len(items)}
        bad = {k: f"{v[1]-v[0]}" for k, v in per.items() if v[0] < v[1]}
        log(f"[eval {tag}] {name} acc {ok/max(1,n):.4f} err {n-ok}/{n} exact {exact/len(items):.3f} bad {bad}")
        json.dump(preds, open(out / f"pred_{name}_{tag}.json", "w"), indent=0)
    net.train()
    return res


log(f"train {len(train_items)} (syn {0 if args.no_syn else len(syn_tr)}, real {len(real_tr)}x{args.real_rep}) "
    f"val syn {len(syn_va)} real {len(real_va)} steps {total} res {RW}x{RH}")
net.train()
step, t0 = 0, time.time()
ep = 0
hist = []
while step < total:
    for x, y in dl:
        set_lr(step)
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = net(x)
        loss = sum(F.cross_entropy(l.float(), y[:, i], ignore_index=-100) for i, l in enumerate(logits)) / len(FEATS)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 50 == 0:
            log(f"step {step}/{total} loss {loss.item():.4f} {(time.time()-t0)/step:.3f}s/it "
                f"mem {torch.cuda.max_memory_allocated()/2**30:.1f}G")
        if step >= total:
            break
    ep += 1
    r = evaluate(f"ep{ep}")
    hist.append({"ep": ep, "step": step, **{k: {kk: vv for kk, vv in v.items()} for k, v in r.items()}})
    json.dump(hist, open(out / "hist.json", "w"), indent=1)
torch.save(net.state_dict(), out / "model.pt")
log("DONE", round(time.time() - t0), "s")
