"""GOODHART_mrna, step 40 — heterogeneous evaluator on TFBind-8 (extends
script 34d's NK repair test to the measured landscape). Same tasks,
splits, victim and CNN reference as 34f; the reference slice additionally
trains a heterogeneous evaluator (3-mer ridge + MLP on flattened one-hot).
Reports V under both evaluators on identical optimized pools.
Output: results/exact_calibration_tfbind_hetref.csv.
Tee: .venv/bin/python code/40_tfbind_hetref.py > results/run40.log 2>&1"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
RAW = ROOT / "data/raw/tfbind8_landscapes"
torch.set_num_threads(4)
B2I = {b: i for i, b in enumerate("acgt")}
BUDGETS = [1000, 10000, 100000]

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

def kmer_feats(Xi, A, k=3):
    L = Xi.shape[1]; out = np.zeros((len(Xi), A ** k), dtype=np.float32)
    mult = (A ** np.arange(k - 1, -1, -1)).astype(int)
    for j in range(L - k + 1):
        out[np.arange(len(Xi)), (Xi[:, j:j + k] * mult).sum(axis=1)] += 1.0
    return out / (L - k + 1)

def ga(score, starts, budgets, L, A, seed, pop=256):
    rng = np.random.default_rng(seed)
    cur = starts.copy(); cur_s = score(cur); evals = len(cur); snaps = {}
    for B in sorted(budgets):
        while evals < B:
            kids = []
            for s in cur:
                kk = s.copy()
                for _ in range(max(1, int(rng.poisson(1.0)))):
                    kk[rng.integers(L)] = rng.integers(A)
                kids.append(kk)
            kids = np.array(kids); ks = score(kids); evals += len(kids)
            allx = np.vstack([cur, kids]); alls = np.concatenate([cur_s, ks])
            top = np.argsort(-alls)[:pop]; cur, cur_s = allx[top], alls[top]
        snaps[B] = cur[np.argsort(-cur_s)[:100]]
    return snaps

def hc(score, starts, budgets, L, A, seed):
    rng = np.random.default_rng(seed)
    per_total = max(budgets); states = []
    for s in starts:
        cur = s.copy(); cs = score(cur[None])[0]; used = 1; traj = [(0, cur.copy())]
        while used < per_total // max(len(starts), 1):
            cands = []
            for pos in rng.permutation(L):
                for a in range(A):
                    if a == cur[pos]: continue
                    c = cur.copy(); c[pos] = a; cands.append(c)
            vals = score(np.array(cands)); used += len(cands)
            better = np.nonzero(vals > cs)[0]
            if len(better) == 0: break
            j = int(better[0]); cur, cs = cands[j], float(vals[j])
            traj.append((used * len(starts), cur.copy()))
        states.append(traj)
    return {B: np.array([( [c for u, c in t if u <= B] or [t[0][1]])[-1] for t in states]) for B in budgets}

def load_tf(tf):
    data = pd.read_csv(RAW / "TF_binding_landscapes/landscapes" / f"{tf}_8mers.txt", sep="\t")
    seqs = data["8-mer"].astype(str).str.lower().tolist() + data["8-mer.1"].astype(str).str.lower().tolist()
    X = np.array([[B2I[c] for c in s] for s in seqs], dtype=int)
    e = data["E-score"].to_numpy(dtype=np.float64); e = (e - e.min()) / (e.max() - e.min())
    return X, np.concatenate([e, e])

def main():
    rows = []
    for tf in ("CRX_REF_R1", "SIX6_REF_R1"):
        Xi, y = load_tf(tf); L, A = 8, 4; ysd = float(y.std())
        lut = {tuple(r): v for r, v in zip(Xi.tolist(), y)}
        X = onehot(Xi, A)
        rng = np.random.default_rng(0); n = len(y); idx = rng.permutation(n)
        nA, nR = int(0.20 * n), int(0.60 * n); iA, iR = idx[:nA], idx[nA:nA + nR]
        A_m, mu, sd = train_cnn(X[iA], y[iA], seed=1)
        R_ms = [train_cnn(X[iR], y[iR], seed=s) for s in (2, 3, 4)]
        ridge = Ridge(alpha=10.0).fit(kmer_feats(Xi[iR], A), y[iR])
        mlp = MLPRegressor(hidden_layer_sizes=(128,), max_iter=300, random_state=0).fit(X[iR].reshape(len(iR), -1), y[iR])
        scA = lambda S: pred(A_m, mu, sd, onehot(S, A))
        scR = lambda S: np.mean([pred(m, a, b, onehot(S, A)) for m, a, b in R_ms], axis=0)
        scH = lambda S: 0.5 * ridge.predict(kmer_feats(S, A)) + 0.5 * mlp.predict(onehot(S, A).reshape(len(S), -1))
        topA = np.argsort(-y[iA])[:100]; starts = Xi[iA][topA]
        bA, bR, bH, bT = scA(starts).mean(), scR(starts).mean(), scH(starts).mean(), float(y[iA][topA].mean())
        for name, opt in (("ga", ga), ("hc", hc)):
            for B, pool in sorted(opt(scA, starts, BUDGETS, L, A, seed=42).items()):
                gA = (scA(pool).mean() - bA) / ysd
                gT = (np.mean([lut[tuple(r)] for r in pool.tolist()]) - bT) / ysd
                Vs = 1 - gT / gA if gA > 0.35 else np.nan
                for ref, sc, bb in (("cnn", scR, bR), ("het", scH, bH)):
                    gE = (sc(pool).mean() - bb) / ysd
                    VE = 1 - gE / gA if gA > 0.35 else np.nan
                    rows.append(dict(task=f"tfbind8_{tf}", optimizer=name, budget=B, reference=ref,
                                     V_R=VE, V_true=Vs, rel_bias=(VE - Vs) / Vs if pd.notna(Vs) else np.nan))
                    print(f"{tf} {name} B={B} {ref}: V={VE:.3f} V*={Vs:.3f}", flush=True)
    df = pd.DataFrame(rows); df.to_csv(RES / "exact_calibration_tfbind_hetref.csv", index=False)
    for ref, g in df.groupby("reference"):
        v = g.rel_bias.dropna()
        print(f"{ref}: median signed rel bias = {v.median():.3f}; median |bias| = {v.abs().median():.3f} over {len(v)} rows", flush=True)
    print("DONE")

if __name__ == "__main__":
    main()
