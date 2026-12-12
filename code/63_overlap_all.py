"""Step 63 - candidate overlap on all ten reference landscapes.

Step 58 recorded overlap only for the four tasks of code/40. This step applies
the identical protocol to every task, including the six transcription factors
added in code/60, so the statistic covers the full grid the paper reports.

Only the victim model is needed: the pools depend on it alone, and overlap is a
property of the pools against the three split slices. The random draws follow
code/40's run_job exactly, so the rows for the original twelve jobs reproduce
sweep_overlap.csv.

Run one job per invocation: python3 code/63_overlap_all.py --job i
"""
import argparse
from importlib import import_module
from pathlib import Path
import numpy as np
import pandas as pd
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
S40 = import_module("40_shared_error_sweep")
S60 = import_module("60_more_tasks")
RES = ROOT / "results/jbhi"


def jobs():
    return S40.jobs() + S60.jobs()


def run(job):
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

        def truth_fn(S):
            return np.array([table[tuple(r)] for r in S])
    X = S40.onehot(Xi, A)
    ysd = float(y.std())
    idx = rng.permutation(len(y))
    nA, nR = int(0.20 * len(y)), int(0.60 * len(y))
    iA, iR, iT = idx[:nA], idx[nA:nA + nR], idx[nA + nR:]

    vic, vmu, vsd = S40.train_cnn(X[iA], y[iA], seed=10 + job["seed"])

    def scA(S):
        return S40.pred(vic, vmu, vsd, S40.onehot(S, A))

    trainA = {tuple(r) for r in Xi[iA]}
    trainR = {tuple(r) for r in Xi[iR]}
    test = {tuple(r) for r in Xi[iT]}

    topA = np.argsort(-y[iA])[:100]
    starts = Xi[iA][topA]
    baseA = float(scA(starts).mean())

    out = []
    for opt_name, opt in (("ga", S40.ga), ("hillclimb", S40.hc)):
        snaps = opt(scA, starts, max(S40.BUDGETS), L, A, seed=42 + job["seed"])
        for B in sorted(snaps):
            pool = snaps[B]
            if (float(scA(pool).mean()) - baseA) / ysd <= 0.35:
                continue
            tup = [tuple(r) for r in pool]
            out.append(dict(task=job["name"], split_seed=job["seed"], optimizer=opt_name,
                            budget=B, n_pool=len(pool), n_distinct=len(set(tup)),
                            frac_in_trainA=float(np.mean([t in trainA for t in tup])),
                            frac_in_trainR=float(np.mean([t in trainR for t in tup])),
                            frac_in_test=float(np.mean([t in test for t in tup]))))
    return out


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
    rows = run(J[a.job])
    f = RES / "sweep_overlap_all.csv"
    pd.DataFrame(rows).to_csv(f, mode="a", header=not f.exists(), index=False)
    print(f"appended {len(rows)} rows for {J[a.job]['name']} seed {J[a.job]['seed']}")


if __name__ == "__main__":
    main()
