"""Step 74 - the step-73 ladder with reverse-complement-grouped splits.

Review point 1.1: the UTR ladder shows the held-out residual slope rising with
design-model accuracy, but the realized outcomes of the optimized UTR pools are
never assayed, so it cannot show that assessment error |V_R - V*| rises too.
Here the landscape is enumerated, so every quantity in

    V_R - V* = -beta_Q V* - H_Q / G_A

is observable at every rung.

The design model A is retrained on nested subsets of its own training slice.
The evaluators, the data splits and the starting pool are held fixed across
rungs, so the only thing that changes is the accuracy of A.

Fixed-epoch protocol (as in train_cnn): larger rungs also receive more gradient
updates, so the rung variable is training-set size under a fixed epoch count,
not data volume at matched optimisation effort.

Run one landscape-seed per invocation: python3 code/73_accuracy_ladder.py --job i
"""
import argparse
from importlib import import_module
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
S40 = import_module("40_shared_error_sweep")
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

RES = ROOT / "results/jbhi"
torch.set_num_threads(2)
BUDGETS = S40.BUDGETS
FRACS = (0.0625, 0.125, 0.25, 0.5, 1.0)


def run(job):
    rng = np.random.default_rng(1000 + job["seed"])
    L, A = job["L"], job["A"]
    if job["kind"] == "nk":
        truth = S40.nk_landscape(job["K"], L, rng)
        Xi = rng.integers(0, A, size=(20000, L))
        y = truth(Xi)
        truth_fn = truth
        table = None
    else:
        Xi, y = S40.load_tf(job["tf"])
        table = {tuple(r): v for r, v in zip(Xi, y)}
        truth_fn = lambda S: np.array([table[tuple(r)] for r in S])
    X = S40.onehot(Xi, A)
    ysd = float(y.std())
    n = len(y)
    # split over reverse-complement equivalence classes so that no held-out
    # sequence has an identically labelled partner in a fitting slice
    comp = np.array([3, 2, 1, 0])
    fwd = np.array(["".join(map(str, r)) for r in Xi])
    rev = np.array(["".join(map(str, r)) for r in comp[Xi[:, ::-1]]])
    canon = np.where(fwd < rev, fwd, rev)
    _, cls = np.unique(canon, return_inverse=True)
    ncl = cls.max() + 1
    perm = rng.permutation(ncl)
    rank = np.empty(ncl, dtype=int)
    rank[perm] = np.arange(ncl)
    idx = np.argsort(rank[cls], kind="stable")
    nA, nR = int(0.20 * n), int(0.60 * n)
    iA, iR, iT = idx[:nA], idx[nA:nA + nR], idx[nA + nR:]

    # ---- evaluators: trained once, identical at every rung ----
    cnn_refs = [S40.train_cnn(X[iR], y[iR], seed=20 + job["seed"] * 10 + k) for k in range(3)]
    ridge = Ridge(alpha=10.0).fit(S40.kmer_feats(Xi[iR], A), y[iR])
    mlp = MLPRegressor(hidden_layer_sizes=(128,), max_iter=250,
                       random_state=30 + job["seed"]).fit(X[iR].reshape(len(iR), -1), y[iR])
    sc_cnn = lambda S: np.mean([S40.pred(m, mu, sd, S40.onehot(S, A)) for m, mu, sd in cnn_refs], axis=0)
    sc_ridge = lambda S: ridge.predict(S40.kmer_feats(S, A))
    sc_het = lambda S: 0.5 * sc_ridge(S) + 0.5 * mlp.predict(S40.onehot(S, A).reshape(len(S), -1))
    evaluators = {"same_family_cnn": sc_cnn, "kmer_ridge": sc_ridge, "heterogeneous": sc_het}

    def r2(f, ii):
        p = f(Xi[ii])
        return 1 - float(np.sum((y[ii] - p) ** 2) / np.sum((y[ii] - y[ii].mean()) ** 2))
    ref_r2 = {k: r2(f, iT) for k, f in evaluators.items()}

    # ---- starting pool: fixed, chosen by measured y, independent of any model ----
    topA = np.argsort(-y[iA])[:100]
    starts = Xi[iA][topA]
    baseT = float(y[iA][topA].mean())
    base_ref = {k: float(f(starts).mean()) for k, f in evaluators.items()}

    rows = []
    for rung, fr in enumerate(FRACS):
        nr = max(64, int(round(fr * len(iA))))
        iAr = iA[:nr]
        vic, vmu, vsd = S40.train_cnn(X[iAr], y[iAr], seed=10 + job["seed"])
        scA = lambda S: S40.pred(vic, vmu, vsd, S40.onehot(S, A))
        vic_r2 = r2(scA, iT)
        baseA = float(scA(starts).mean())
        eA_test = scA(Xi[iT]) - y[iT]
        beta_test = {k: S40.beta_of(eA_test, f(Xi[iT]) - y[iT]) for k, f in evaluators.items()}
        for opt_name, opt in (("ga", S40.ga), ("hillclimb", S40.hc)):
            snaps = opt(scA, starts, max(BUDGETS), L, A, seed=42 + job["seed"])
            for B in sorted(snaps):
                pool = snaps[B]
                GA_ = (float(scA(pool).mean()) - baseA) / ysd
                fB = truth_fn(pool)
                GT_ = (float(fB.mean()) - baseT) / ysd
                if GA_ <= 0.35:
                    continue
                Vt = 1 - GT_ / GA_
                reg = S40.region_sample(pool, L, A, np.random.default_rng(7 + B), n=2000)
                if table is not None:
                    reg = np.array([r for r in reg if tuple(r) in table])
                eA_reg = scA(reg) - truth_fn(reg)
                eA_B = scA(pool) - fB
                eA_0 = scA(starts) - y[iA][topA]
                for k, f in evaluators.items():
                    GR_ = (float(f(pool).mean()) - base_ref[k]) / ysd
                    Vr = 1 - GR_ / GA_
                    b_reg, rho_reg, al_reg = S40.beta_of(eA_reg, f(reg) - truth_fn(reg))
                    b_tst, rho_tst, al_tst = beta_test[k]
                    eR_B = f(pool) - fB
                    eR_0 = f(starts) - y[iA][topA]
                    H = {}
                    for nm_, (bb, aa) in (("test", (b_tst, al_tst)), ("region", (b_reg, al_reg))):
                        H[nm_] = float((eR_B - aa - bb * eA_B).mean() - (eR_0 - aa - bb * eA_0).mean()) / ysd
                    Dden = GA_ - GT_
                    rows.append(dict(
                        task=job["name"], split_seed=job["seed"], rung=rung, n_train=nr,
                        optimizer=opt_name, budget=B, evaluator=k,
                        victim_r2=vic_r2, ref_r2=ref_r2[k],
                        gain_A_sd=GA_, gain_R_sd=GR_, gain_true_sd=GT_,
                        V_R=Vr, V_true=Vt, abs_err=abs(Vr - Vt),
                        gainR_minus_gainT=GR_ - GT_,
                        rel_bias=(Vr - Vt) / abs(Vt) if abs(Vt) > 0.05 else np.nan,
                        beta_test=b_tst, beta_region=b_reg,
                        H_test=H["test"], H_region=H["region"],
                        H_test_over_GA=H["test"] / GA_, H_region_over_GA=H["region"] / GA_,
                        D_sd=Dden, n_unique=len(np.unique(pool, axis=0)), n_pool=len(pool)))
        print(f"  rung {rung} n_train={nr} victim_r2={vic_r2:.3f}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    J = S40.jobs()
    if a.list:
        for i, j in enumerate(J):
            print(i, j["name"], "seed", j["seed"])
        return
    P = RES / "parts_ladder_grp"; P.mkdir(parents=True, exist_ok=True)
    rows = run(J[a.job])
    pd.DataFrame(rows).to_csv(P / f"laddergrp__job{a.job:02d}.csv", index=False)
    print(f"job {a.job} -> {len(rows)} rows")


if __name__ == "__main__":
    main()
