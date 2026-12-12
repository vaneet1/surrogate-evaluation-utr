"""Step 58 - evaluator controls, candidate overlap, and the measurement audit.

Reuses the task construction of code/40 so the models and pools are identical.
Adds three things the sweep does not cover.

(a) Controls. A perfect evaluator (R=f), a fully shared one (R=A), a constant
    one, and synthetic evaluators R = f + b*eps_A + s*xi with a known shared
    slope b and private noise xi independent of eps_A. The synthetic family
    tests whether the measured slope recovers b and whether the relative
    discrepancy equals -b.
(b) Overlap. How many optimized candidates already belong to the training or
    test slices of either model, which is possible on a fully enumerated space.
(c) Audit. Assay a uniform subset S_B of the pool and estimate its mean by
    mu_hat = mean_R(P_B) + mean_{S_B}(f - R). Compared against the uncorrected
    evaluator and against the slope correction, at several assay budgets.

Run one landscape-seed per invocation: python3 code/58_controls_and_audit.py --job i
"""
import argparse
from importlib import import_module
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT / "code"))
S40 = import_module("40_shared_error_sweep")
S60 = import_module("71_more_tasks_lin")
# all ten landscapes: 12 jobs from 40 (4 tasks x 3 seeds)
# + 12 from 60 (6 tasks x 2 seeds) = 24 task-and-split clusters
ALL_JOBS = S40.jobs() + S60.jobs()
RES = ROOT / "results/jbhi"
torch.set_num_threads(4)
BUDGETS = S40.BUDGETS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, required=True)
    _a = ap.parse_args()
    JOBI = _a.job
    job = ALL_JOBS[JOBI]
    rng = np.random.default_rng(1000 + job["seed"])
    L, A = job["L"], job["A"]
    if job["kind"] == "nk":
        truth = S40.nk_landscape(job["K"], L, rng)
        Xi = rng.integers(0, A, size=(20000, L))
        y = truth(Xi)
        truth_fn = truth
    else:
        Xi, y = S40.load_tf(job["tf"])
        table = {tuple(r): v for r, v in zip(Xi, y)}
        truth_fn = lambda Sq: np.array([table[tuple(r)] for r in Sq])
    X = S40.onehot(Xi, A)
    ysd = float(y.std())
    n = len(y)
    idx = rng.permutation(n)
    nA, nR = int(0.20 * n), int(0.60 * n)
    iA, iR, iT = idx[:nA], idx[nA:nA + nR], idx[nA + nR:]

    vic, vmu, vsd = S40.train_cnn(X[iA], y[iA], seed=10 + job["seed"])
    cnn_refs = [S40.train_cnn(X[iR], y[iR], seed=20 + job["seed"] * 10 + k) for k in range(3)]
    scA = lambda Sq: S40.pred(vic, vmu, vsd, S40.onehot(Sq, A))
    sc_cnn = lambda Sq: np.mean([S40.pred(m, mu, sd, S40.onehot(Sq, A)) for m, mu, sd in cnn_refs], axis=0)

    # fixed private-noise field, independent of the victim's error
    noise_rng = np.random.default_rng(777 + job["seed"])
    key = {tuple(r): i for i, r in enumerate(Xi)}
    xi_tab = noise_rng.normal(0, 1, size=n)

    def xi_of(Sq):
        out = np.zeros(len(Sq))
        for i, r in enumerate(Sq):
            k = tuple(r)
            out[i] = xi_tab[key[k]] if k in key else 0.0
        return out

    trainA, trainR, test = set(map(tuple, Xi[iA])), set(map(tuple, Xi[iR])), set(map(tuple, Xi[iT]))
    topA = np.argsort(-y[iA])[:100]
    starts = Xi[iA][topA]
    baseA = float(scA(starts).mean())
    baseT = float(y[iA][topA].mean())
    eA_test = scA(Xi[iT]) - y[iT]

    rows, arows, orows = [], [], []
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
            eA_pool = scA(pool) - fB

            # ---- (b) overlap ----
            tup = [tuple(r) for r in pool]
            orows.append(dict(task=job["name"], split_seed=job["seed"], optimizer=opt_name, budget=B,
                              n_pool=len(pool), n_distinct=len(set(tup)),
                              frac_in_trainA=float(np.mean([t in trainA for t in tup])),
                              frac_in_trainR=float(np.mean([t in trainR for t in tup])),
                              frac_in_test=float(np.mean([t in test for t in tup]))))

            # ---- (a) controls ----
            ctrl = {"perfect (R=f)": fB, "shared (R=A)": scA(pool), "constant": np.zeros(len(pool))}
            cbase = {"perfect (R=f)": baseT, "shared (R=A)": baseA, "constant": 0.0}
            for b0 in (0.0, 0.25, 0.5, 0.75, 1.0):
                ctrl[f"synthetic b={b0:.2f}"] = fB + b0 * eA_pool + 0.5 * xi_of(pool)
                cbase[f"synthetic b={b0:.2f}"] = float((y[iA][topA] + b0 * (scA(starts) - y[iA][topA])
                                                        + 0.5 * xi_of(starts)).mean())
            for nm, rp in ctrl.items():
                GR_ = (float(np.mean(rp)) - cbase[nm]) / ysd
                Vr = 1 - GR_ / GA_
                if nm.startswith("synthetic"):
                    b0 = float(nm.split("=")[1])
                    eR_t = (y[iT] + b0 * eA_test + 0.5 * xi_of(Xi[iT])) - y[iT]
                    bq, _, _ = S40.beta_of(eA_test, eR_t)
                else:
                    bq = np.nan
                rows.append(dict(task=job["name"], split_seed=job["seed"], optimizer=opt_name, budget=B,
                                 evaluator=nm, V_R=Vr, V_true=Vt,
                                 rel_bias=(Vr - Vt) / abs(Vt) if abs(Vt) > 0.05 else np.nan,
                                 beta_measured=bq, beta_set=b0 if nm.startswith("synthetic") else np.nan))

            # ---- (c) audit ----
            Rp = sc_cnn(pool)
            fbar, Rbar = float(fB.mean()), float(Rp.mean())
            b_t, _, _ = S40.beta_of(eA_test, sc_cnn(Xi[iT]) - y[iT])
            V_slope = (1 - ((Rbar - float(sc_cnn(starts).mean())) / ysd) / GA_) / (1 - min(b_t, 0.95))
            V_plain = 1 - ((Rbar - float(sc_cnn(starts).mean())) / ysd) / GA_
            arng = np.random.default_rng(31337 + B + job["seed"])
            for m in (5, 10, 20, 50):
                errs = []
                for _ in range(200):
                    s_idx = arng.integers(0, len(pool), m)
                    mu_hat = Rbar + float(np.mean(fB[s_idx] - Rp[s_idx]))
                    V_aud = 1 - ((mu_hat - baseT) / ysd) / GA_
                    errs.append(V_aud - Vt)
                errs = np.array(errs)
                arows.append(dict(task=job["name"], split_seed=job["seed"], optimizer=opt_name,
                                  budget=B, m=m, V_true=Vt,
                                  audit_bias=float(errs.mean()), audit_rmse=float(np.sqrt((errs ** 2).mean())),
                                  plain_err=abs(V_plain - Vt), slope_err=abs(V_slope - Vt)))
    for df, nm in ((pd.DataFrame(rows), "controls"), (pd.DataFrame(arows), "audit"),
                   (pd.DataFrame(orows), "overlap")):
        P = RES / "parts_lin"; P.mkdir(parents=True, exist_ok=True)
        f = P / f"sweep_{nm}__job{JOBI:02d}.csv"
        df.to_csv(f, index=False)
    print(f"job {job['name']} seed {job['seed']} done: {len(rows)} control rows, {len(arows)} audit rows, {len(orows)} overlap rows")


if __name__ == "__main__":
    main()
