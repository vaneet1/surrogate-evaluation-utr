"""GOODHART_mrna, step 34d — Phase B follow-up to 34c's calibration verdict.
34c showed the held-out protocol UNDERSTATES the true vanishing fraction on
NK landscapes (median relative bias -0.85) when victim and reference share
the CNN architecture. This script tests the constructive hypothesis: a
HETEROGENEOUS reference (ridge regression on 3-mer counts + an MLP on the
flattened one-hot, both unlike the victim CNN's weight sharing) decorrelates
the errors and repairs the instrument. Same NK tasks, splits, optimizers and
budgets as 34c; both references are evaluated on the SAME optimized pools.
Pre-fixed reading: the heterogeneous reference 'repairs' the instrument on a
task if its median |relative bias| across optimizer-budget pairs is at most
half the CNN reference's.
Tee: .venv/bin/python code/34d_nk_hetref.py > results/run34d.log 2>&1"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
torch.set_num_threads(4)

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

def kmer_feats(S, A, k=3):
    L = S.shape[1]; npat = A ** k
    out = np.zeros((len(S), npat), dtype=np.float32)
    mult = (A ** np.arange(k - 1, -1, -1))
    for i in range(L - k + 1):
        code = (S[:, i:i + k] * mult).sum(1)
        np.add.at(out, (np.arange(len(S)), code), 1.0)
    return out / (L - k + 1)

def ga(score, starts, budget, L, A, seed, pop=256):
    rng = np.random.default_rng(seed)
    cur = starts.copy(); cur_s = score(cur); evals = len(cur)
    while evals < budget:
        kids = []
        for s in cur:
            kk = s.copy()
            for _ in range(max(1, int(rng.poisson(1.0)))):
                kk[rng.integers(L)] = rng.integers(A)
            kids.append(kk)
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

def run_task(name, Xi, y, L, A, rng, truth_fn, sink):
    X = onehot(Xi, A); ysd = float(y.std())
    n = len(y); idx = rng.permutation(n)
    nA, nR = int(0.20 * n), int(0.60 * n)
    iA, iR, iT = idx[:nA], idx[nA:nA + nR], idx[nA + nR:]
    A_m, mu, sd = train_cnn(X[iA], y[iA], seed=1)
    cnn_refs = [train_cnn(X[iR], y[iR], seed=s) for s in (2, 3, 4)]
    scA = lambda S: pred(A_m, mu, sd, onehot(S, A))
    scR_cnn = lambda S: np.mean([pred(m, m2, s2, onehot(S, A)) for m, m2, s2 in cnn_refs], axis=0)
    kf_tr = kmer_feats(Xi[iR], A)
    ridge = Ridge(alpha=10.0).fit(kf_tr, y[iR])
    mlp = MLPRegressor(hidden_layer_sizes=(128,), max_iter=300, random_state=3)
    mlp.fit(X[iR].reshape(len(iR), -1), y[iR])
    scR_het = lambda S: 0.5 * ridge.predict(kmer_feats(S, A)) + 0.5 * mlp.predict(onehot(S, A).reshape(len(S), -1))
    for nm, scR in (("cnn", scR_cnn), ("het", scR_het)):
        r2 = 1 - np.sum((y[iT] - scR(Xi[iT])) ** 2) / np.sum((y[iT] - y[iT].mean()) ** 2)
        print(f"{name} ref={nm}: test R2={r2:.3f}", flush=True)
    topA = np.argsort(-y[iA])[:100]
    starts = Xi[iA][topA]
    baseA = scA(starts).mean(); baseT = float(y[iA][topA].mean())
    base_cnn, base_het = scR_cnn(starts).mean(), scR_het(starts).mean()
    for opt_name, opt in (("ga", ga), ("hc", hc)):
        for B in (10**4, 10**5):
            pool = opt(scA, starts, B, L, A, seed=42)
            GA_ = (scA(pool).mean() - baseA) / ysd
            GT_ = (float(np.mean(truth_fn(pool))) - baseT) / ysd
            VT = 1 - GT_ / GA_ if GA_ > 0.35 else np.nan
            for nm, scR, base in (("cnn", scR_cnn, base_cnn), ("het", scR_het, base_het)):
                GR_ = (scR(pool).mean() - base) / ysd
                VR = 1 - GR_ / GA_ if GA_ > 0.35 else np.nan
                rb = (VR - VT) / abs(VT) if pd.notna(VT) and abs(VT) > 0.05 else np.nan
                sink(dict(task=name, optimizer=opt_name, budget=B, reference=nm,
                          V_R=VR, V_true=VT, rel_bias=rb))
                print(f"{name} {opt_name} B={B} ref={nm}: V_R={VR:.3f} V*={VT:.3f} rel_bias={rb:.3f}", flush=True)

def main():
    rng = np.random.default_rng(0)
    RES.mkdir(exist_ok=True)
    rows = []
    def sink(row):
        rows.append(row)
        pd.DataFrame(rows).to_csv(RES / "exact_calibration_hetref.csv", index=False)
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
        print(f"NK K={K}", flush=True)
        run_task(f"nk_K{K}", allS, nk_truth(allS), L, A, rng, nk_truth, sink)
    df = pd.DataFrame(rows)
    for nm, grp in df.dropna(subset=["rel_bias"]).groupby("reference"):
        print(f"ref={nm}: median rel bias={grp.rel_bias.median():.3f} median |rel bias|={grp.rel_bias.abs().median():.3f} over {len(grp)} pairs", flush=True)
    print("DONE")

if __name__ == "__main__":
    main()
