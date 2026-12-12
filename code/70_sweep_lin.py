"""Step 40 - exact-landscape sweep for the shared-error bias theorem.

For each (landscape, split seed) this trains a victim and three evaluator
families, runs two optimizers at three budgets, and records for every
(evaluator, optimizer, budget) triple:
    V_R      protocol estimate of the vanishing fraction
    V_true   vanishing fraction under the exact landscape
    beta_test    shared-error coefficient on the held-out test slice
    beta_region  shared-error coefficient on the search region around the pool
Theorem 1 predicts rel_bias = (V_R - V_true)/V_true = -beta.

Run one landscape-seed per invocation:
    python3 code/40_shared_error_sweep.py --job <i>
Jobs are listed by --list. Results append to results/jbhi/sweep_exact.csv.
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results/jbhi"
RAW = ROOT / "data/raw/tfbind8_landscapes"
torch.set_num_threads(4)
BUDGETS = (10**3, 10**4, 10**5)
B2I = {b: i for i, b in enumerate("acgt")}


class TinyCNN(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 64, 5, padding=2), nn.ReLU(),
            nn.Conv1d(64, 64, 5, padding=2), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1), nn.Flatten(), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def onehot(Xi, A):
    return np.eye(A, dtype=np.float32)[Xi].transpose(0, 2, 1)


def train_cnn(X, y, seed, epochs=12):
    torch.manual_seed(seed)
    m = TinyCNN(X.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    mu, sd = float(y.mean()), float(y.std() + 1e-9)
    Xt = torch.tensor(X)
    yt = torch.tensor((y - mu) / sd, dtype=torch.float32)
    n = len(Xt)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 512):
            idx = perm[i:i + 512]
            opt.zero_grad()
            nn.functional.mse_loss(m(Xt[idx]), yt[idx]).backward()
            opt.step()
    return m, mu, sd


def pred(m, mu, sd, X):
    with torch.no_grad():
        out = [m(torch.tensor(X[i:i + 8192])).numpy() for i in range(0, len(X), 8192)]
    return np.concatenate(out) * sd + mu


def kmer_feats(S, A, k=3):
    L = S.shape[1]
    out = np.zeros((len(S), A ** k), dtype=np.float32)
    mult = A ** np.arange(k - 1, -1, -1)
    for i in range(L - k + 1):
        code = (S[:, i:i + k] * mult).sum(1)
        np.add.at(out, (np.arange(len(S)), code), 1.0)
    return out / (L - k + 1)


def ga(score, starts, budget, L, A, seed, pop=256):
    rng = np.random.default_rng(seed)
    cur = starts.copy()
    cur_s = score(cur)
    evals = len(cur)
    snaps = {}
    todo = sorted(b for b in BUDGETS if b <= budget)
    while evals < budget:
        kids = []
        for s in cur:
            kk = s.copy()
            for _ in range(max(1, int(rng.poisson(1.0)))):
                kk[rng.integers(L)] = rng.integers(A)
            kids.append(kk)
        kids = np.array(kids)
        ks = score(kids)
        evals += len(kids)
        allx = np.vstack([cur, kids])
        alls = np.concatenate([cur_s, ks])
        top = np.argsort(-alls)[:pop]
        cur, cur_s = allx[top], alls[top]
        while todo and evals >= todo[0]:
            snaps[todo.pop(0)] = cur[np.argsort(-cur_s)[:100]].copy()
    while todo:
        snaps[todo.pop(0)] = cur[np.argsort(-cur_s)[:100]].copy()
    return snaps


def hc(score, starts, budget, L, A, seed):
    rng = np.random.default_rng(seed)
    pool = [s.copy() for s in starts]
    scores = list(score(starts))
    evals = len(starts)
    snaps = {}
    todo = sorted(b for b in BUDGETS if b <= budget)
    order = list(range(len(starts)))
    active = {i: (starts[i].copy(), float(scores[i])) for i in order}
    while evals < budget and active:
        for i in list(active.keys()):
            cur, cs = active[i]
            cands = []
            for posn in rng.permutation(L):
                for a in range(A):
                    if a != cur[posn]:
                        c = cur.copy()
                        c[posn] = a
                        cands.append(c)
            cands = np.array(cands)
            vals = score(cands)
            evals += len(cands)
            j = int(np.argmax(vals))
            if vals[j] > cs:
                active[i] = (cands[j], float(vals[j]))
                pool.append(cands[j])
                scores.append(float(vals[j]))
            else:
                del active[i]
            while todo and evals >= todo[0]:
                b = todo.pop(0)
                top = np.argsort(-np.array(scores))[:100]
                snaps[b] = np.array(pool)[top].copy()
            if evals >= budget:
                break
    while todo:
        b = todo.pop(0)
        top = np.argsort(-np.array(scores))[:100]
        snaps[b] = np.array(pool)[top].copy()
    return snaps


def beta_of(eA, eR):
    """Least-squares fit eR = alpha + beta*eA + eta on a reference sample.
    Returns slope, correlation and intercept."""
    vA = float(np.var(eA))
    if vA < 1e-12:
        return np.nan, np.nan, np.nan
    cov = float(np.mean((eA - eA.mean()) * (eR - eR.mean())))
    sR = float(np.std(eR))
    sA = float(np.sqrt(vA))
    rho = cov / (sA * sR) if sR > 1e-12 else np.nan
    beta = cov / vA
    alpha = float(eR.mean() - beta * eA.mean())
    return beta, rho, alpha


def region_sample(pool, L, A, rng, n=2000, nmut=2):
    """Candidates the optimizer selects among: random few-mutant neighbours."""
    base = pool[rng.integers(0, len(pool), n)]
    out = base.copy()
    for r in range(n):
        for _ in range(nmut):
            out[r, rng.integers(L)] = rng.integers(A)
    return out


def nk_landscape(K, L, rng):
    tables = [rng.random((A_ALPH,) * (K + 1)) for _ in range(L)]

    def truth(S):
        acc = np.zeros(len(S))
        for i in range(L):
            cols = [S[:, (i + j) % L] for j in range(K + 1)]
            acc += tables[i][tuple(cols)]
        return acc / L
    return truth


A_ALPH = 2


def load_tf(tf):
    ldir = RAW / "TF_binding_landscapes/landscapes"
    data = pd.read_csv(ldir / f"{tf}_8mers.txt", sep="\t")
    seqs = data["8-mer"].astype(str).str.lower().tolist() + \
        data["8-mer.1"].astype(str).str.lower().tolist()
    X = np.array([[B2I[c] for c in s] for s in seqs], dtype=int)
    e = data["E-score"].to_numpy(dtype=np.float64)
    e = (e - e.min()) / (e.max() - e.min())
    return X, np.concatenate([e, e])


def jobs():
    out = []
    for K in (2, 4):
        for s in (0, 1, 2):
            out.append(dict(kind="nk", K=K, seed=s, name=f"NK-K{K}", L=24, A=2))
    for tf in ("CRX_REF_R1", "SIX6_REF_R1"):
        for s in (0, 1, 2):
            out.append(dict(kind="tf", tf=tf, seed=s, name=f"TFBind8-{tf.split('_')[0]}", L=8, A=4))
    return out


def run_job(job):
    rng = np.random.default_rng(1000 + job["seed"])
    L, A = job["L"], job["A"]
    if job["kind"] == "nk":
        truth = nk_landscape(job["K"], L, rng)
        Xi = rng.integers(0, A, size=(20000, L))
        y = truth(Xi)

        def truth_fn(S):
            return truth(S)
    else:
        Xi, y = load_tf(job["tf"])
        table = {tuple(r): v for r, v in zip(Xi, y)}

        def truth_fn(S):
            return np.array([table[tuple(r)] for r in S])
    X = onehot(Xi, A)
    ysd = float(y.std())
    n = len(y)
    idx = rng.permutation(n)
    nA, nR = int(0.20 * n), int(0.60 * n)
    iA, iR, iT = idx[:nA], idx[nA:nA + nR], idx[nA + nR:]

    vic, vmu, vsd = train_cnn(X[iA], y[iA], seed=10 + job["seed"])
    cnn_refs = [train_cnn(X[iR], y[iR], seed=20 + job["seed"] * 10 + k) for k in range(3)]
    ridge = Ridge(alpha=10.0).fit(kmer_feats(Xi[iR], A), y[iR])
    mlp = MLPRegressor(hidden_layer_sizes=(128,), max_iter=250,
                       random_state=30 + job["seed"]).fit(X[iR].reshape(len(iR), -1), y[iR])

    def scA(S):
        return pred(vic, vmu, vsd, onehot(S, A))

    def sc_cnn(S):
        return np.mean([pred(m, mu, sd, onehot(S, A)) for m, mu, sd in cnn_refs], axis=0)

    def sc_ridge(S):
        return ridge.predict(kmer_feats(S, A))

    def sc_het(S):
        return 0.5 * sc_ridge(S) + 0.5 * mlp.predict(onehot(S, A).reshape(len(S), -1))

    evaluators = {"same_family_cnn": sc_cnn, "kmer_ridge": sc_ridge, "heterogeneous": sc_het}

    def r2(f, ii):
        p = f(Xi[ii])
        return 1 - float(np.sum((y[ii] - p) ** 2) / np.sum((y[ii] - y[ii].mean()) ** 2))

    vic_r2 = r2(scA, iT)
    ref_r2 = {k: r2(f, iT) for k, f in evaluators.items()}
    eA_test = scA(Xi[iT]) - y[iT]
    beta_test = {}
    for k, f in evaluators.items():
        b, rho, al = beta_of(eA_test, f(Xi[iT]) - y[iT])
        beta_test[k] = (b, rho, al)

    topA = np.argsort(-y[iA])[:100]
    starts = Xi[iA][topA]
    baseA = float(scA(starts).mean())
    baseT = float(y[iA][topA].mean())
    base_ref = {k: float(f(starts).mean()) for k, f in evaluators.items()}

    rows = []
    for opt_name, opt in (("ga", ga), ("hillclimb", hc)):
        snaps = opt(scA, starts, max(BUDGETS), L, A, seed=42 + job["seed"])
        for B in sorted(snaps):
            pool = snaps[B]
            GA_ = (float(scA(pool).mean()) - baseA) / ysd
            GT_ = (float(truth_fn(pool).mean()) - baseT) / ysd
            if GA_ <= 0.35:
                continue
            Vt = 1 - GT_ / GA_
            reg = region_sample(pool, L, A, np.random.default_rng(7 + B), n=2000)
            if job["kind"] == "tf":
                reg = np.array([r for r in reg if tuple(r) in table])
            eA_reg = scA(reg) - truth_fn(reg)
            for k, f in evaluators.items():
                GR_ = (float(f(pool).mean()) - base_ref[k]) / ysd
                Vr = 1 - GR_ / GA_
                rel = (Vr - Vt) / abs(Vt) if abs(Vt) > 0.05 else np.nan
                b_reg, rho_reg, al_reg = beta_of(eA_reg, f(reg) - truth_fn(reg))
                b_tst, rho_tst, al_tst = beta_test[k]
                # residual shift H = mean eta over P_B minus over P_0, eta = eR - alpha - beta*eA
                eA_B = scA(pool) - truth_fn(pool)
                eR_B = f(pool) - truth_fn(pool)
                eA_0 = scA(starts) - y[iA][topA]
                eR_0 = f(starts) - y[iA][topA]
                H = {}
                for nm_, (bb, aa) in (("test", (b_tst, al_tst)), ("region", (b_reg, al_reg))):
                    etaB = (eR_B - aa - bb * eA_B).mean()
                    eta0 = (eR_0 - aa - bb * eA_0).mean()
                    H[nm_] = float(etaB - eta0) / ysd
                Dden = GA_ - GT_
                rows.append(dict(
                    task=job["name"], split_seed=job["seed"], optimizer=opt_name, budget=B,
                    evaluator=k, victim_r2=vic_r2, ref_r2=ref_r2[k],
                    gain_A_sd=GA_, gain_R_sd=GR_, gain_true_sd=GT_,
                    V_R=Vr, V_true=Vt, rel_bias=rel,
                    beta_test=b_tst, rho_test=rho_tst,
                    beta_region=b_reg, rho_region=rho_reg,
                    H_test=H["test"], H_region=H["region"],
                    H_test_over_GA=H["test"] / GA_, H_region_over_GA=H["region"] / GA_,
                    H_test_over_D=H["test"] / Dden if abs(Dden) > 1e-9 else np.nan,
                    H_region_over_D=H["region"] / Dden if abs(Dden) > 1e-9 else np.nan,
                    D_sd=Dden,
                    n_unique=len(np.unique(pool, axis=0)),
                    n_pool=len(pool)))
                print(f"{job['name']} s{job['seed']} {opt_name} B={B} {k}: "
                      f"V_R={Vr:.3f} V*={Vt:.3f} rel={rel:.3f} "
                      f"b_test={b_tst:.3f} b_reg={b_reg:.3f}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    J = jobs()
    if a.list:
        for i, j in enumerate(J):
            print(i, j["name"], "seed", j["seed"])
        return
    RES.mkdir(parents=True, exist_ok=True)
    out = RES / "sweep_exact_v2_lin.csv"
    rows = run_job(J[a.job])
    df = pd.DataFrame(rows)
    df.to_csv(out, mode="a", header=not out.exists(), index=False)
    print(f"appended {len(df)} rows -> {out}")


if __name__ == "__main__":
    main()
