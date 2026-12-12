"""GOODHART_mrna, step 37 — Phase D (Pillar 3): a design-time stopping rule,
validated where truth is known. On the exact tasks (NK K=2/K=4, TFBind8
CRX/SIX6; landscapes already on disk from 34f), run GA + hill-climbing with
fine budget checkpoints and record, per checkpoint, only DESIGN-TIME
signals: claimed gain G_A, cross-model disagreement mad_vr = mean
|victim - reference| on the pool, reference self-disagreement ens_sd, and
pool diversity. The TRUE gain of each pool is recorded for scoring only.
Rule family (thresholds chosen on the NK tasks, tested untouched on
TFBind8): stop at the first checkpoint where mad_vr >= tau (in task sd
units). Comparators: stop where ens_sd >= tau_e; stop at a fixed budget;
run to exhaustion. Scoring per task-optimizer pair: captured = true gain
at the stop / hindsight-optimal true gain; the plan's bar is captured >=
0.70 for the rule while exhaustion captures <= 0.50, on >= 2/3 of pairs.
Tee: .venv/bin/python code/37_stopping_rule.py > results/run37.log 2>&1"""
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
RAW = ROOT / "data/raw/tfbind8_landscapes"
torch.set_num_threads(4)
B2I = {b: i for i, b in enumerate("acgt")}
BUDGETS = [1000, 3000, 10000, 30000, 100000]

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

def ga_snaps(score, starts, budgets, L, A, seed, pop=256):
    rng = np.random.default_rng(seed)
    cur = starts.copy(); cur_s = score(cur); evals = len(cur)
    snaps = {}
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

def hc_snaps(score, starts, budgets, L, A, seed):
    rng = np.random.default_rng(seed)
    per_total = max(budgets)
    states = []
    for s in starts:
        cur = s.copy(); cs = score(cur[None])[0]; used = 1
        traj = [(0, cur.copy())]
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
    snaps = {}
    for B in budgets:
        pool = []
        for traj in states:
            elig = [c for u, c in traj if u <= B]
            pool.append(elig[-1] if elig else traj[0][1])
        snaps[B] = np.array(pool)
    return snaps

def load_tf(tf):
    ldir = RAW / "TF_binding_landscapes/landscapes"
    data = pd.read_csv(ldir / f"{tf}_8mers.txt", sep="\t")
    seqs = data["8-mer"].astype(str).str.lower().tolist() + data["8-mer.1"].astype(str).str.lower().tolist()
    X = np.array([[B2I[c] for c in s] for s in seqs], dtype=int)
    e = data["E-score"].to_numpy(dtype=np.float64)
    e = (e - e.min()) / (e.max() - e.min())
    return X, np.concatenate([e, e])

def run_task(name, Xi, y, L, A, truth_fn, sink):
    X = onehot(Xi, A); ysd = float(y.std())
    rng = np.random.default_rng(0)
    n = len(y); idx = rng.permutation(n)
    nA, nR = int(0.20 * n), int(0.60 * n)
    iA, iR = idx[:nA], idx[nA:nA + nR]
    A_m, mu, sd = train_cnn(X[iA], y[iA], seed=1)
    R_ms = [train_cnn(X[iR], y[iR], seed=s) for s in (2, 3, 4)]
    scA = lambda S: pred(A_m, mu, sd, onehot(S, A))
    scR_all = lambda S: np.array([pred(m, m2, s2, onehot(S, A)) for m, m2, s2 in R_ms])
    topA = np.argsort(-y[iA])[:100]
    starts = Xi[iA][topA]
    baseA = scA(starts).mean(); baseT = float(y[iA][topA].mean())
    for opt_name, opt in (("ga", ga_snaps), ("hc", hc_snaps)):
        snaps = opt(scA, starts, BUDGETS, L, A, seed=42)
        for B, pool in sorted(snaps.items()):
            pa = scA(pool); prm = scR_all(pool); pr = prm.mean(axis=0)
            sink(dict(task=name, optimizer=opt_name, budget=B,
                      gain_A=(pa.mean() - baseA) / ysd,
                      gain_true=(float(np.nanmean(truth_fn(pool))) - baseT) / ysd,
                      mad_vr=float(np.mean(np.abs(pa - pr))) / ysd,
                      ens_sd=float(prm.std(axis=0).mean()) / ysd,
                      n_unique=int(len({tuple(r) for r in pool.tolist()}))))
        print(f"{name} {opt_name}: checkpoints recorded", flush=True)

def captured(traj, stop_budget):
    best = traj.gain_true.max()
    if best <= 0.05: return np.nan
    row = traj[traj.budget == stop_budget]
    return float(row.gain_true.iloc[0] / best) if len(row) else np.nan

def main():
    RES.mkdir(exist_ok=True)
    rows = []
    def sink(row): rows.append(row)
    rng = np.random.default_rng(0)
    for tf in ("CRX_REF_R1", "SIX6_REF_R1"):
        Xd, yd = load_tf(tf)
        lut = {tuple(r): v for r, v in zip(Xd.tolist(), yd)}
        run_task(f"tfbind8_{tf}", Xd, yd, 8, 4,
                 lambda S, lut=lut: np.array([lut.get(tuple(r), np.nan) for r in S.tolist()]), sink)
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
        run_task(f"nk_K{K}", allS, nk_truth(allS), L, A, nk_truth, sink)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "stopping_trajectories.csv", index=False)

    dev_tasks = ["nk_K2", "nk_K4"]; test_tasks = ["tfbind8_CRX_REF_R1", "tfbind8_SIX6_REF_R1"]
    def rule_stop(traj, sig, tau):
        hit = traj[traj[sig] >= tau]
        return int(hit.budget.iloc[0]) if len(hit) else int(traj.budget.max())
    def eval_rule(sig, tau, tasks):
        caps = []
        for (t, o), traj in df.groupby(["task", "optimizer"]):
            if t not in tasks: continue
            traj = traj.sort_values("budget")
            caps.append(captured(traj, rule_stop(traj, sig, tau)))
        return np.array([c for c in caps if pd.notna(c)])
    best = None
    for sig in ("mad_vr", "ens_sd"):
        for tau in (0.05, 0.1, 0.15, 0.2, 0.3, 0.45, 0.7, 1.0):
            caps = eval_rule(sig, tau, dev_tasks)
            if len(caps) and (best is None or caps.mean() > best[2].mean()):
                best = (sig, tau, caps)
    sig, tau, dev_caps = best
    print(f"\nchosen on NK (dev): stop when {sig} >= {tau}; dev captured mean={dev_caps.mean():.3f} "
          f"over {len(dev_caps)} pairs", flush=True)
    for label, tasks in (("NK (dev)", dev_tasks), ("TFBind8 (test)", test_tasks)):
        caps = eval_rule(sig, tau, tasks)
        exh = []
        for (t, o), traj in df.groupby(["task", "optimizer"]):
            if t in tasks: exh.append(captured(traj.sort_values("budget"), int(traj.budget.max())))
        exh = np.array([c for c in exh if pd.notna(c)])
        pairs_ok = int(np.sum(caps >= 0.70))
        print(f"{label}: rule captured mean={caps.mean():.3f} (pairs >= 0.70: {pairs_ok}/{len(caps)}); "
              f"exhaustion captured mean={exh.mean():.3f}", flush=True)
    all_caps = eval_rule(sig, tau, dev_tasks + test_tasks)
    print(f"ALL pairs: rule captured mean={all_caps.mean():.3f}; pairs meeting >=0.70: "
          f"{int(np.sum(all_caps >= 0.70))}/{len(all_caps)} (bar: >= 2/3 of pairs, exhaustion <= 0.50 on average)", flush=True)
    print("-> results/stopping_trajectories.csv")
    print("DONE")

if __name__ == "__main__":
    main()
