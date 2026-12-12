"""GOODHART_mrna, step 34 (v2) — Phase B: exact-landscape calibration
(Pillar 1a). On tasks where ground truth is a lookup table or a closed-form
function, run the SAME protocol as the UTR study (victim oracle A on a 20%
slice, reference ensemble R on a disjoint 60%, GA + hill-climbing across
budgets) and compare the protocol's vanishing fraction V_R against the TRUE
vanishing fraction V* from exact values. Pre-fixed claim (ORAL_PLAN section
4): the protocol is called biased only if |median signed relative bias| >=
0.15 with a consistent sign in >= 2/3 of task-optimizer pairs.
Tasks: TFBind8 via design-bench if importable (fully enumerated 8-mers, 2
TFs); NK landscapes (length 24 binary, K=2 and K=4; closed-form truth),
always run. Results are appended to results/exact_calibration.csv after
EACH task, so a late failure never loses earlier tasks.
Tee: python3 code/34_exact_calibration.py > results/run34.log 2>&1"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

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
            improved = False
            for pos in rng.permutation(L):
                for a in range(A):
                    if a == cur[pos]: continue
                    cand = cur.copy(); cand[pos] = a
                    v = score(cand[None])[0]; used += 1
                    if v > cs: cur, cs, improved = cand, v, True
                    if used >= per: break
                if used >= per: break
            if not improved: break
        pool.append(cur)
    return np.array(pool)

def run_task(name, Xi, y, L, A, budgets, rng, truth_fn, sink):
    X = onehot(Xi, A)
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
            GA_ = scA(pool).mean() - baseA; GR_ = scR(pool).mean() - baseR
            GT_ = float(np.nanmean(truth_fn(pool))) - baseT
            VR = 1 - GR_ / GA_ if GA_ > 0.1 else np.nan
            VT = 1 - GT_ / GA_ if GA_ > 0.1 else np.nan
            row = dict(task=name, optimizer=opt_name, budget=B, ref_R2=r2, V_R=VR, V_true=VT,
                       rel_bias=(VR - VT) / abs(VT) if pd.notna(VT) and abs(VT) > 0.05 else np.nan)
            sink(row)
            print(f"{name} {opt_name} B={B}: V_R={VR:.3f} V*={VT:.3f} (ref R2={r2:.3f})", flush=True)

def main():
    rng = np.random.default_rng(0)
    RES.mkdir(exist_ok=True)
    out_path = RES / "exact_calibration.csv"
    rows = []
    def sink(row):
        rows.append(row)
        pd.DataFrame(rows).to_csv(out_path, index=False)
    try:
        import design_bench
        for tf in ("CRX_REF_R1", "HNF4A_REF_R1"):
            task = design_bench.make(f"tf-bind-8/oracle-{tf}")
            Xd = np.asarray(task.x).astype(int); yd = np.asarray(task.y).reshape(-1).astype(np.float64)
            lut = {tuple(r): v for r, v in zip(Xd.tolist(), yd)}
            def tf_truth(S, lut=lut):
                return np.array([lut.get(tuple(r), np.nan) for r in S.tolist()])
            print(f"TFBind8 {tf}: n={len(yd)}", flush=True)
            run_task(f"tfbind8_{tf}", Xd, yd, 8, 4, [10**3, 10**4, 10**5], rng, tf_truth, sink)
    except Exception as e:
        print(f"TFBind8 unavailable ({type(e).__name__}: {e}); NK tasks still run.", flush=True)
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
