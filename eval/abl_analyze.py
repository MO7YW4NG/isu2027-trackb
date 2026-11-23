"""Decode the stress_abl records under each ablation variant and count scored errors.
usage: python abl_analyze.py rows_d2l.json rows_aug2.json [roi_summary.json]"""
import json, math, sys
from collections import Counter

FUSE = (("driver_gender", "MALE", "FEMALE", 500.0), ("driver_emotion", "HAPPY", "SERIOUS", 1000.0))
norm = lambda v: None if v is None else str(v).strip().upper()


def lsm(l):
    mx = max(l); s = math.log(sum(math.exp(v - mx) for v in l)) + mx
    return [v - s for v in l]


def decode(r, feats, vocab, mode):
    out = {}
    for f, l in zip(feats, r["logits"]):
        v = vocab[f]
        cand = range(len(l))
        if mode != "heads" and v[0] == "-" and len(v) > 1:
            cand = range(1, len(l))
        out[f] = v[max(cand, key=lambda i: l[i])]
    m = r["m"]
    if m is not None and mode in ("override", "fusion"):
        for j, (f, pos, neg, lam) in enumerate(FUSE):
            if mode == "override":
                z = m[j]
            else:
                lp = lsm(r["logits"][feats.index(f)])
                z = lp[vocab[f].index(pos)] - lp[vocab[f].index(neg)] + lam * m[j]
            out[f] = pos if z > 0 else neg
    return out


def errors(rows, feats, vocab, mode, tag, cond=None):
    e = 0; per = Counter()
    for r in rows:
        if r["tag"] != tag or (cond is not None and r["cond"] != cond):
            continue
        o = decode(r, feats, vocab, mode)
        for f, y in r["lab"].items():
            if y is not None and norm(o[f]) != y:
                e += 1; per[f] += 1
    return e, per


def load(p):
    d = json.load(open(p))
    return d["feats"], d["vocab"], d["rows"]


res = {}
for p, wset in zip(sys.argv[1:3], ("d2l", "aug2")):
    feats, vocab, rows = load(p)
    # sanity: the live system output equals the fusion decode
    mism = sum(decode(r, feats, vocab, "fusion") != r["out"] for r in rows)
    print(f"[{wset}] rows {len(rows)}  fusion-decode != system output: {mism}")
    nfeat = sum(y is not None for r in rows if r["tag"] == "real_oof" and r["cond"] == "clean" for y in r["lab"].values())
    nsyn = sum(y is not None for r in rows if r["tag"] == "syn" and r["cond"] == "clean" for y in r["lab"].values())
    print(f"  scored features per condition: real {nfeat}, syn {nsyn}")
    for mode in ("heads", "nodash", "override", "fusion"):
        rc, rper = errors(rows, feats, vocab, mode, "real_oof", "clean")
        sc_, sper = errors(rows, feats, vocab, mode, "syn", "clean")
        ra, _ = errors(rows, feats, vocab, mode, "real_oof")
        sa, saper = errors(rows, feats, vocab, mode, "syn")
        res[(wset, mode)] = (rc, sc_, ra - rc, sa - sc_)
        print(f"  {mode:9s} real clean {rc:3d} {dict(rper)}  syn clean {sc_:3d}  "
              f"real stress(31 perturbed) {ra - rc:4d}  syn stress {sa - sc_:4d}  "
              f"[incl. clean: {ra} / {sa}]  syn top {dict(saper.most_common(3))}")
json.dump({f"{a}|{b}": v for (a, b), v in res.items()}, open("abl_summary.json", "w"), indent=1)
