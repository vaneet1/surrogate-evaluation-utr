"""Step 64 - audit with the unassisted sample-mean baseline (reviewer B5).

Identical to step 59, with the plain sample mean of Y over the SAME drawn
indices and the SAME noise realisation recorded alongside Eq. 4, plus interval
widths and the per-configuration variances Var(f-R) and Var(f) that decide
whether the evaluator helps at all.

Original header follows.

Step 59 - full treatment of the measurement audit.

Extends the unbiasedness demonstration of code/58 with the properties a
practitioner needs before spending assay budget.

  uniform      mu_hat = Rbar + mean_{S}(Y - R),  S uniform over pool members
  stratified   two strata by |A - R| on the pool, proportional allocation,
               weighted so the estimator stays unbiased for the pool mean
  interval     mu_hat +- t_{m-1,.975} * s / sqrt(m) with s the sample s.d. of
               Y - R, coverage checked against the reference pool mean
  noise        Y = f + N(0, (c*sd)^2) for c in {0, 0.1, 0.25, 0.5}
  batch        a constant offset added to every measurement in the design
               batch, to confirm it cancels from a gain when the starting
               pool is measured in the same batch

Run one landscape-seed per invocation: python3 code/59_audit_full.py --job i
"""
import argparse
from importlib import import_module
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT / "code"))
S40 = import_module("40_shared_error_sweep")
S60 = import_module("60_more_tasks")
# all ten landscapes: 12 jobs from 40 (4 tasks x 3 seeds)
# + 12 from 60 (6 tasks x 2 seeds) = 24 task-and-split clusters
ALL_JOBS = S40.jobs() + S60.jobs()
RES = ROOT / "results/jbhi"
torch.set_num_threads(4)
DRAWS = 400
MS = (5, 10, 20, 50)
NOISE = (0.0, 0.10, 0.25, 0.50)


def strat_draw(order_key, m, rng):
    """Two strata by the ordering key, proportional allocation, returns index
    array and the weight each sampled member carries in the pool mean."""
    n = len(order_key)
    cut = np.median(order_key)
    lo = np.flatnonzero(order_key <= cut)
    hi = np.flatnonzero(order_key > cut)
    if len(lo) == 0 or len(hi) == 0:
        idx = rng.integers(0, n, m)
        return idx, np.full(m, 1.0 / m)
    # clip so that both strata get a draw and the total is exactly m
    m_lo = min(m - 1, max(1, int(round(m * len(lo) / n))))
    m_hi = m - m_lo
    i_lo = lo[rng.integers(0, len(lo), m_lo)]
    i_hi = hi[rng.integers(0, len(hi), m_hi)]
    idx = np.concatenate([i_lo, i_hi])
    w = np.concatenate([np.full(m_lo, (len(lo) / n) / m_lo),
                        np.full(m_hi, (len(hi) / n) / m_hi)])
    return idx, w


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--job", type=int, required=True)
    _a = ap.parse_args()
    JOBI = _a.job
    job = ALL_JOBS[JOBI]
    rng = np.random.default_rng(1000 + job["seed"])
    L, A = job["L"], job["A"]
    if job["kind"] == "nk":
        truth = S40.nk_landscape(job["K"], L, rng)
        Xi = rng.integers(0, A, size=(20000, L)); y = truth(Xi); truth_fn = truth
    else:
        Xi, y = S40.load_tf(job["tf"])
        table = {tuple(r): v for r, v in zip(Xi, y)}
        truth_fn = lambda Sq: np.array([table[tuple(r)] for r in Sq])
    X = S40.onehot(Xi, A); ysd = float(y.std()); n = len(y)
    idx = rng.permutation(n); nA, nR = int(0.20 * n), int(0.60 * n)
    iA, iR, iT = idx[:nA], idx[nA:nA + nR], idx[nA + nR:]
    vic, vmu, vsd = S40.train_cnn(X[iA], y[iA], seed=10 + job["seed"])
    refs = [S40.train_cnn(X[iR], y[iR], seed=20 + job["seed"] * 10 + k) for k in range(3)]
    scA = lambda Sq: S40.pred(vic, vmu, vsd, S40.onehot(Sq, A))
    scR = lambda Sq: np.mean([S40.pred(m, mu, sd, S40.onehot(Sq, A)) for m, mu, sd in refs], axis=0)

    eA_test = scA(Xi[iT]) - y[iT]
    b_t, _, _ = S40.beta_of(eA_test, scR(Xi[iT]) - y[iT])

    topA = np.argsort(-y[iA])[:100]
    starts = Xi[iA][topA]
    baseA, baseT = float(scA(starts).mean()), float(y[iA][topA].mean())
    R0 = float(scR(starts).mean()); f0 = truth_fn(starts)

    rows, brows = [], []
    for opt_name, opt in (("ga", S40.ga), ("hillclimb", S40.hc)):
        snaps = opt(scA, starts, max(S40.BUDGETS), L, A, seed=42 + job["seed"])
        for B in sorted(snaps):
            pool = snaps[B]
            GA_ = (float(scA(pool).mean()) - baseA) / ysd
            fB = truth_fn(pool)
            GT_ = (float(fB.mean()) - baseT) / ysd
            if GA_ <= 0.35:
                continue
            Vt = 1 - GT_ / GA_
            Rp = scR(pool); Rbar = float(Rp.mean())
            V_plain = 1 - ((Rbar - R0) / ysd) / GA_
            V_slope = V_plain / (1 - min(b_t, 0.95))
            key = np.abs(scA(pool) - Rp)
            arng = np.random.default_rng(90001 + B + 7 * job["seed"])
            for c in NOISE:
                sig = c * ysd
                for m in MS:
                    eu, es, ep, cov, covp, wu, wp = [], [], [], [], [], [], []
                    for _ in range(DRAWS):
                        Y = fB + (arng.normal(0, sig, len(fB)) if sig > 0 else 0.0)
                        i_u = arng.integers(0, len(pool), m)
                        d = Y[i_u] - Rp[i_u]
                        mu_u = Rbar + float(d.mean())
                        eu.append((1 - ((mu_u - baseT) / ysd) / GA_) - Vt)
                        se = float(d.std(ddof=1)) / np.sqrt(m) if m > 1 else np.inf
                        t = stats.t.ppf(0.975, m - 1)
                        cov.append(abs(mu_u - float(fB.mean())) <= t * se)
                        wu.append(2 * t * se / ysd)
                        mu_p = float(Y[i_u].mean())
                        ep.append((1 - ((mu_p - baseT) / ysd) / GA_) - Vt)
                        sep = float(Y[i_u].std(ddof=1)) / np.sqrt(m) if m > 1 else np.inf
                        covp.append(abs(mu_p - float(fB.mean())) <= t * sep)
                        wp.append(2 * t * sep / ysd)
                        i_s, w = strat_draw(key, m, arng)
                        mu_s = Rbar + float(np.sum(w * (Y[i_s] - Rp[i_s])))
                        es.append((1 - ((mu_s - baseT) / ysd) / GA_) - Vt)
                    eu, es, ep = np.array(eu), np.array(es), np.array(ep)
                    rows.append(dict(task=job["name"], split_seed=job["seed"], optimizer=opt_name,
                                     budget=B, m=m, noise=c, V_true=Vt,
                                     unif_bias=float(eu.mean()), unif_rmse=float(np.sqrt((eu ** 2).mean())),
                                     strat_rmse=float(np.sqrt((es ** 2).mean())),
                                     plain_bias=float(ep.mean()), plain_rmse=float(np.sqrt((ep ** 2).mean())),
                                     coverage=float(np.mean(cov)), plain_coverage=float(np.mean(covp)),
                                     width_unif=float(np.mean(wu)), width_plain=float(np.mean(wp)),
                                     var_resid=float(np.var(fB - Rp, ddof=1)), var_f=float(np.var(fB, ddof=1)),
                                     plain_err=abs(V_plain - Vt), slope_err=abs(V_slope - Vt),
                                     beta_test=float(b_t)))
            # batch offset: a constant added to every measurement in the design batch
            for delta in (0.0, 0.5 * ysd):
                i_u = np.random.default_rng(5).integers(0, len(pool), 20)
                Yb = fB + delta; Y0 = f0 + delta
                mu_b = Rbar + float((Yb[i_u] - Rp[i_u]).mean())
                g_hat = (mu_b - float(Y0.mean())) / ysd
                brows.append(dict(task=job["name"], split_seed=job["seed"], optimizer=opt_name,
                                  budget=B, delta=delta / ysd, gain_hat=g_hat, gain_true=GT_))
    for df, nm in ((pd.DataFrame(rows), "audit_base"), (pd.DataFrame(brows), "audit_base_batch")):
        P = RES / "parts_base"; P.mkdir(parents=True, exist_ok=True)
        f = P / f"sweep_{nm}__job{JOBI:02d}.csv"
        df.to_csv(f, index=False)
    print(f"job {job['name']} seed {job['seed']} done: {len(rows)} audit rows, {len(brows)} batch rows")


if __name__ == "__main__":
    main()
