"""Step 53 - port the checkpoint that actually performed the design.

The authors' saved_models/README states: "The model used for the genetic
algorithm: evolution_model.hdf5".  That network takes a 54-nucleotide input
(two valid-padded 40-filter convolutions of width 8, then dense 40 and dense 1),
so it reads the 50-nucleotide variable region plus four nucleotides of the
constant downstream flank.  This script ports it and its retrained counterpart,
selects the one-hot channel order and the flank on one subset of held-out
random sequences, and verifies on a disjoint subset.
Writes results/jbhi/evolution_port.json.
"""
import json
from itertools import permutations
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import h5py

ROOT = Path(__file__).resolve().parent.parent
SM = ROOT / "data/raw/repos/human_5utr_modeling/modeling/saved_models"
PROC, OUT = ROOT / "data/processed", ROOT / "results/jbhi"
torch.set_num_threads(4)
FLANK = "ATGGGCGAA"            # constant suffix carrying the start codon


def build(path):
    with h5py.File(path, "r") as f:
        cfg = f.attrs["model_config"]
        cfg = cfg.decode() if isinstance(cfg, bytes) else cfg
        lay = json.loads(cfg)["config"]
        lay = lay["layers"] if isinstance(lay, dict) else lay
        L_in = next(l["config"]["batch_input_shape"][1] for l in lay
                    if "batch_input_shape" in l["config"])
        W = {}
        f.visititems(lambda n, o: W.__setitem__(n, np.asarray(o))
                     if isinstance(o, h5py.Dataset) and n.startswith("model_weights") else None)
    conv, dense = [], []
    for k in sorted(W):
        if k.endswith("_W:0") or k.endswith("kernel:0"):
            (conv if W[k].ndim >= 3 else dense).append(k)
    conv.sort(); dense.sort()
    def bias(k):
        stem = k.rsplit("/", 1)[0]
        return next(torch.tensor(W[j], dtype=torch.float32) for j in W
                    if j.startswith(stem) and W[j].ndim == 1)
    cw = []
    for k in conv:
        a = W[k]
        a = a.squeeze(1) if a.ndim == 4 else a          # keras1 (k,1,in,out) -> (k,in,out)
        cw.append((torch.tensor(a, dtype=torch.float32).permute(2, 1, 0).contiguous(), bias(k)))
    dw = [(torch.tensor(W[k], dtype=torch.float32), bias(k)) for k in dense]

    def fwd(X):
        h = X
        for w, b in cw:
            h = F.relu(F.conv1d(h, w, b))
        h = h.transpose(1, 2).reshape(h.shape[0], -1)   # keras flattens (positions, channels)
        w, b = dw[0]
        h = F.relu(F.linear(h, w.t().contiguous(), b))
        w, b = dw[1]
        return F.linear(h, w.t().contiguous(), b).squeeze(-1)
    return fwd, int(L_in)


def encode(seqs, order, L, flank):
    idx = {c: i for i, c in enumerate(order)}
    X = np.zeros((len(seqs), 4, L), dtype=np.float32)
    for n, s in enumerate(seqs):
        full = (str(s)[:50] + flank)[:L]
        for j, ch in enumerate(full):
            if ch in idx:
                X[n, idx[ch], j] = 1.0
    return torch.tensor(X)


def main():
    sp = pd.read_parquet(PROC / "sample_splits_v2.parquet")
    sel = sp[sp.split == "test"].sample(6000, random_state=0)
    fit, ver = sel.iloc[:3000], sel.iloc[3000:]
    yf, yv = fit.mrl.to_numpy(), ver.mrl.to_numpy()
    res = {}
    for name in ("evolution_model", "retrained_evolution_model"):
        fwd, L = build(SM / f"{name}.hdf5")
        pad = L - 50
        cands = {"flank": FLANK[:pad] if pad > 0 else "", "zeros": "", "N" * pad: "N" * pad}
        best = None
        for tag, fl in cands.items():
            for order in ("".join(p) for p in permutations("ACGT")):
                with torch.no_grad():
                    p = fwd(encode(list(fit.sequence), order, L, fl)).numpy()
                r = float(np.corrcoef(p, yf)[0, 1])
                if best is None or r > best[2]:
                    best = (order, fl, r, tag)
        order, fl, r_fit, tag = best
        with torch.no_grad():
            pv = fwd(encode(list(ver.sequence), order, L, fl)).numpy()
            pf = fwd(encode(list(fit.sequence), order, L, fl)).numpy()
        r_ver = float(np.corrcoef(pv, yv)[0, 1])
        a, b = np.polyfit(pf, yf, 1)
        r2 = 1 - np.sum((a * pv + b - yv) ** 2) / np.sum((yv - yv.mean()) ** 2)
        print(f"{name}: input length {L}, channel order {order}, downstream context '{tag}'")
        print(f"    corr with measured MRL: selection {r_fit:.4f}, verification {r_ver:.4f}; "
              f"affine-calibrated R2 on verification {r2:.4f}")
        res[name] = dict(input_len=L, channel_order=order, context=tag,
                         corr_selection=r_fit, corr_verification=r_ver,
                         affine_slope=float(a), affine_intercept=float(b), r2_verification=float(r2),
                         comparison="against assay labels on held-out random sequences, "
                                    "not against outputs of the original implementation")
    json.dump(res, open(OUT / "evolution_port.json", "w"), indent=1)
    print("-> results/jbhi/evolution_port.json")


if __name__ == "__main__":
    main()
