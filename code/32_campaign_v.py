"""GOODHART_mrna, step 32 — Phase B: turn the verified Optimus port into the
campaign result. For each designed sub-library: model-claimed gain (predicted
mean minus the model's predicted mean on random library sequences) vs measured
gain (measured mean minus the filtered library's measured mean 6.113), and the
campaign vanishing fraction V = 1 - measured/claimed, with bootstrap CIs over
sequences. Robustness: the same table scored with the retrained checkpoint
(own channel order + own affine fit). step_worst_to_best arms started below
the random mean, so endpoint gaps are reported and V is flagged n/a there.
Tee: python3 code/32_campaign_v.py > results/run32.log 2>&1"""
import itertools, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import h5py

ROOT = Path(__file__).resolve().parent.parent
PROC, RES = ROOT / "data/processed", ROOT / "results"
SM = ROOT / "data/raw/repos/human_5utr_modeling/modeling/saved_models"
BASES = "ACGT"
LIB_MEAN, LIB_SD = 6.113, 1.433

def encode(seqs, perm):
    idx = {b: i for i, b in enumerate(perm)}
    X = np.zeros((len(seqs), 4, 50), dtype=np.float32)
    for n, s in enumerate(seqs):
        for j, ch in enumerate(str(s)[:50]):
            if ch in idx: X[n, idx[ch], j] = 1.0
    return torch.tensor(X)

def get_w(f, layer, what):
    found = []
    def visit(name, obj):
        if isinstance(obj, h5py.Dataset) and f"/{layer}/" in "/" + name and name.endswith(what):
            found.append(name)
    f.visititems(visit)
    assert len(found) == 1, f"{layer}/{what}: {found}"
    return np.asarray(f[found[0]])

def build_port(path):
    with h5py.File(path, "r") as f:
        cfg = f.attrs["model_config"]; cfg = cfg.decode() if isinstance(cfg, bytes) else cfg
        layers = json.loads(cfg)["config"]
        convs = [l["config"]["name"] for l in layers if l["class_name"] == "Conv1D"]
        dens = [l["config"]["name"] for l in layers if l["class_name"] == "Dense"]
        W = {}
        for ln in convs: W[ln] = (torch.tensor(get_w(f, ln, "kernel:0")).permute(2, 1, 0).contiguous(), torch.tensor(get_w(f, ln, "bias:0")))
        for ln in dens: W[ln] = (torch.tensor(get_w(f, ln, "kernel:0")).t().contiguous(), torch.tensor(get_w(f, ln, "bias:0")))
    def fwd(X):
        h = X
        for ln in convs:
            w, b = W[ln]; h = F.relu(F.conv1d(F.pad(h, (3, 4)), w, b))
        h = h.transpose(1, 2).reshape(h.shape[0], -1)
        for i, ln in enumerate(dens):
            w, b = W[ln]; h = F.linear(h, w, b)
            if i < len(dens) - 1: h = F.relu(h)
        return h.squeeze(-1)
    return fwd

def score(fwd, seqs, perm, batch=4096):
    out = []
    with torch.no_grad():
        for i in range(0, len(seqs), batch):
            out.append(fwd(encode(seqs[i:i + batch], perm)).numpy())
    return np.concatenate(out)

def calibrate(fwd, te_seqs, te_y):
    sub = np.random.default_rng(0).choice(len(te_seqs), size=3000, replace=False)
    ss = [te_seqs[i] for i in sub]
    best = None
    for perm in itertools.permutations(BASES):
        r = float(np.corrcoef(te_y[sub], score(fwd, ss, perm))[0, 1])
        if best is None or abs(r) > abs(best[1]): best = (perm, r)
    perm = best[0]
    p = score(fwd, te_seqs, perm)
    a, b = np.polyfit(p, te_y, 1)
    return perm, a, b

def campaign_table(fwd, perm, a, b, des, rand_seqs, rng):
    ref = a * score(fwd, rand_seqs, perm) + b
    rows = []
    for lib, grp in des.groupby("library"):
        pred = a * score(fwd, list(grp.sequence), perm) + b
        meas = grp.rl.to_numpy()
        claimed = pred.mean() - ref.mean(); realized = meas.mean() - LIB_MEAN
        bs = []
        for _ in range(300):
            pi = rng.integers(0, len(pred), len(pred)); mi = rng.integers(0, len(meas), len(meas))
            ri = rng.integers(0, len(ref), len(ref))
            cg = pred[pi].mean() - ref[ri].mean(); rg = meas[mi].mean() - LIB_MEAN
            if cg > 0.2: bs.append(1 - rg / cg)
        rows.append(dict(library=lib, n=len(grp), claimed_gain=claimed, realized_gain=realized,
                         V=(1 - realized / claimed) if claimed > 0.2 else np.nan,
                         V_lo=np.percentile(bs, 2.5) if bs else np.nan,
                         V_hi=np.percentile(bs, 97.5) if bs else np.nan,
                         endpoint_gap=pred.mean() - meas.mean()))
    return pd.DataFrame(rows)

def main():
    splits = pd.read_parquet(PROC / "sample_splits_v2.parquet")
    te = splits[splits.split == "test"]
    te_seqs, te_y = list(te.sequence), te.mrl.to_numpy()
    des = pd.read_parquet(PROC / "designed_libraries_v2.parquet")
    rand_seqs = list(splits.sample(5000, random_state=0).sequence)
    rng = np.random.default_rng(7)
    for fname in ("main_MRL_model.hdf5", "retrained_main_MRL_model.hdf5"):
        fwd = build_port(SM / fname)
        perm, a, b = calibrate(fwd, te_seqs, te_y)
        tab = campaign_table(fwd, perm, a, b, des, rand_seqs, rng)
        tag = "main" if fname.startswith("main") else "retrained"
        tab.to_csv(RES / f"campaign_v_{tag}.csv", index=False)
        print(f"\n===== {fname} (order={''.join(perm)}, a={a:.3f}, b={b:.3f}) =====", flush=True)
        print(tab.round(3).to_string(index=False), flush=True)
    print("\nNote: step_worst_to_best arms began from worst-ranked starts, so their")
    print("'realized gain vs random mean' understates campaign gain; read endpoint_gap there.")
    print("DONE")

if __name__ == "__main__":
    main()
