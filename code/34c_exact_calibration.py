"""GOODHART_mrna, step 34c — Phase B: exact-landscape calibration, complete
version. Fixes 34b's all-NaN output (its fixed 0.1 gain threshold was in MRL
units; NK/TFBind gains live on ~0.06-1.0 scales, so every V was suppressed).
Here all gains are reported in task-standard-deviation units and V is
computed whenever the claimed gain exceeds 0.35 sd, the same relative bar
the UTR protocol uses (0.5 MRL on sd 1.43). Tasks: NK K=2 and K=4
(closed-form truth) and TFBind8 CRX_REF_R1 + SIX6_REF_R1 fetched as raw npy
from the design-bench bucket (no design_bench import, no TensorFlow).
Protocol mirrors the UTR study: victim A on 20%, reference ensemble of 3
CNNs on a disjoint 60%, GA + batched hill-climbing, budgets 1e3/1e4/1e5.
Pre-fixed claim (ORAL_PLAN section 4): biased iff |median signed relative
bias| >= 0.15 with consistent sign in >= 2/3 of task-optimizer pairs.
Tee: .venv/bin/python code/34c_exact_calibration.py > results/run34c.log 2>&1"""
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
RAW = ROOT / "data/raw/tfbind8"
torch.set_num_threads(4)
BUCKET = "https://storage.googleapis.com/design-bench"

class TinyCNN(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 64, 5, padding=2), nn.ReLU(),
            nn.Conv1d(64, 64, 5, padding=2), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1), nn.Flatten(), nn.Linear(64, 1))
    def forward(self, x): return self.net(x).squeeze(-1)

def onehot(Xi, A):
    return np.eye(A, dtype=np.float32)[Xi].transpose(0, 2, 1)

def train_cnn(X, y, seed, epochs=12):
    torch.manual_seed(seed)
    m = TinyCNN(X.shape[1]); opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    mu, sd = float(y.mean()), float(y.std() + 1e-9)
    Xt = torch.tensor(X); yt = torch.tensor((y - mu) / sd, dtype=torch.float32)
    n = len(Xt)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 512):
            idx = perm[i:i + 512]
            opt.zero_grad(); loss = nn.functional.mse_loss(m(Xt[idx]), yt[idx]); loss.backward(); opt.step()
    return m, mu, sd

def pred(m, mu, sd, X):
    with torch.no_grad():
        return np.concatenate([m(torch.tensor(X[i:i + 8192])).numpy() for i in range(0, len(X), 8192)]) * sd + mu

def ga(score, starts, budget, L, A, seed, pop=256):
    rng = np.random.default_rng(seed)
    cur = starts.copy(); cur_s = score(cur); evals = len(cur)
    while evals < budget:
        kids = []
        for s in cur:
            k = s.copy()
            for _ in range(max(1, int(rng.poisson(1.0)))):
                k[rng.integers(L)] = rng.integers(A)
            kids.append(k)
        kids = np.array(kids); ks = score(kids); evals += len(kids)
        allx = np.vstack([cur, kids]); alls = np.concatenate([cur_s, ks])
        top = np.argsort(-alls)[:pop]; cur, cur_s = allx[top], alls[top]
    return cur[np.argsort(-cur_s)[:100]]

def hc(score, starts, budget, L, A, seed):
    rng = np.random.default_rng(seed)
    pool = []
    per = max(1, budget // max(len(starts), 1))
    for s in starts:
        cur = s.copy(); cs = score(cur[None])[0]; used = 1
        while used < per:
            cands = []
            for pos in rng.permutation(L):
                for a in range(A):
                    if a == cur[pos]: continue
                    c = cur.copy(); c[pos] = a; cands.append(c)
            vals = score(np.array(cands)); used += len(cands)
            better = np.nonzero(vals > cs)[0]
            if len(better) == 0: break
            j = int(better[0]); cur, cs = cands[j], float(vals[j])
        pool.append(cur)
    return np.array(pool)

def run_task(name, Xi, y, L, A, budgets, rng, truth_fn, sink):
    X = onehot(Xi, A)
    ysd = float(y.std())
    n = len(y); idx = rng.permutation(n)
    nA, nR = int(0.20 * n), int(0.60 * n)
    iA, iR, iT = idx[:nA], idx[nA:nA + nR], idx[nA + nR:]
    A_m, mu, sd = train_cnn(X[iA], y[iA], seed=1)
    R_ms = [train_cnn(X[iR], y[iR], seed=s) for s in (2, 3, 4)]
    scA = lambda S: pred(A_m, mu, sd, onehot(S, A))
    scR = lambda S: np.mean([pred(m, m2, s2, onehot(S, A)) for m, m2, s2 in R_ms], axis=0)
    r2 = 1 - np.sum((y[iT] - scR(Xi[iT])) ** 2) / np.sum((y[iT] - y[iT].mean()) ** 2)
    topA = np.argsort(-y[iA])[:100]
    starts = Xi[iA][topA]
    baseA, baseR, baseT = scA(starts).mean(), scR(starts).mean(), float(y[iA][topA].mean())
    for opt_name, opt in (("ga", ga), ("hc", hc)):
        for B in budgets:
            pool = opt(scA, starts, B, L, A, seed=42)
            GA_ = (scA(pool).mean() - baseA) / ysd
            GR_ = (scR(pool).mean() - baseR) / ysd
            GT_ = (float(np.nanmean(truth_fn(pool))) - baseT) / ysd
            VR = 1 - GR_ / GA_ if GA_ > 0.35 else np.nan
            VT = 1 - GT_ / GA_ if GA_ > 0.35 else np.nan
            row = dict(task=name, optimizer=opt_name, budget=B, ref_R2=r2,
                       gain_A_sd=GA_, gain_R_sd=GR_, gain_true_sd=GT_, V_R=VR, V_true=VT,
                       rel_bias=(VR - VT) / abs(VT) if pd.notna(VT) and abs(VT) > 0.05 else np.nan)
            sink(row)
            print(f"{name} {opt_name} B={B}: gains(A/R/true)={GA_:.2f}/{GR_:.2f}/{GT_:.2f} sd "
                  f"V_R={VR:.3f} V*={VT:.3f} (ref R2={r2:.3f})", flush=True)

def fetch_tfbind(tf):
    d = RAW / tf; d.mkdir(parents=True, exist_ok=True)
    xp, yp = d / "x.npy", d / "y.npy"
    if not xp.exists():
        urllib.request.urlretrieve(f"{BUCKET}/tf_bind_8-{tf}/tf_bind_8-x-0.npy", xp)
    if not yp.exists():
        urllib.request.urlretrieve(f"{BUCKET}/tf_bind_8-{tf}/tf_bind_8-y-0.npy", yp)
    return np.load(xp).astype(int), np.load(yp).reshape(-1).astype(np.float64)

def main():
    rng = np.random.default_rng(0)
    RES.mkdir(exist_ok=True)
    rows = []
    def sink(row):
        rows.append(row)
        pd.DataFrame(rows).to_csv(RES / "exact_calibration.csv", index=False)
    for tf in ("CRX_REF_R1", "SIX6_REF_R1"):
        try:
            Xd, yd = fetch_tfbind(tf)
            lut = {tuple(r): v for r, v in zip(Xd.tolist(), yd)}
            print(f"TFBind8 {tf}: n={len(yd)} sd={yd.std():.3f}", flush=True)
            run_task(f"tfbind8_{tf}", Xd, yd, 8, 4, [10**3, 10**4, 10**5], rng,
                     lambda S, lut=lut: np.array([lut.get(tuple(r), np.nan) for r in S.tolist()]), sink)
        except Exception as e:
            print(f"TFBind8 {tf} failed: {type(e).__name__}: {e}", flush=True)
    for K in (2, 4):
        L, A = 24, 2
        tables = [rng.random((2,) * (K + 1)) for _ in range(L)]
        def nk_truth(S, tables=tables, K=K, L=L):
            out = np.zeros(len(S))
            for i in range(L):
                cols = [S[:, (i + j) % L] for j in range(K + 1)]
                out += tables[i][tuple(cols)]
            return out / L
        allS = rng.integers(0, 2, size=(20000, L))
        y_all = nk_truth(allS)
        print(f"NK K={K}: sample n=20000 (closed-form truth)", flush=True)
        run_task(f"nk_K{K}", allS, y_all, L, A, [10**3, 10**4, 10**5], rng, nk_truth, sink)
    df = pd.DataFrame(rows)
    ok = df.dropna(subset=["rel_bias"])
    if len(ok):
        med = ok.rel_bias.median(); sign_share = (np.sign(ok.rel_bias) == np.sign(med)).mean()
        print(f"\nmedian signed relative bias = {med:.3f}; same-sign share = {sign_share:.2f} over {len(ok)} pairs")
        print(f"protocol called BIASED (plan bar): {abs(med) >= 0.15 and sign_share >= 2/3}", flush=True)
    print("DONE")

if __name__ == "__main__":
    main()
