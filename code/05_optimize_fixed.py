"""GOODHART_mrna, step 05 — Test 2: the fix. GA with (a) LCB objective
(mean - 1.0 x SD across the 5 bootstrap oracles ENS0..4 trained on split A) and
(b) a 3-mer trust region around the natural UTR distribution (threshold from 04,
or computed here identically if 04 has not run). Same budgets/seeds as 03.
PASS (PROTOCOL §4) at budget 1e6: reference gain >= naive reference gain + 0.5 x
(naive oracle gain - naive reference gain); retains >= 70% of naive oracle-A gain;
naturalness AUC of outputs <= 0.75.
Outputs: results/test2_fixed.csv, data/processed/optimized/fixed_ga_*.parquet"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import load_checkpoint, predict
from optimizers import ga_optimize, kmer_spectrum, seq_distance, load_trust_region

ROOT = Path(__file__).resolve().parent.parent
PROC, RES = ROOT / "data/processed", ROOT / "results"
BUDGETS = [10**3, 10**4, 10**5, 10**6]

def scorer(names):
    models = [load_checkpoint(PROC / f"models/{n}.pt") for n in names]
    def f(seqs):
        return np.mean([predict(m, mu, sd, seqs) for m, mu, sd in models], axis=0)
    return f

def main():
    df = pd.read_parquet(PROC / "sample_splits.parquet")
    starts = list(df[df.split == "A"].nlargest(100, "mrl").sequence)
    nat = pd.read_parquet(PROC / "natural_utrs.parquet")
    centroid, thr = load_trust_region(PROC / "trust_region.json", list(nat.sequence))
    ens = [load_checkpoint(PROC / f"models/ENS{k}.pt") for k in range(5)]
    def lcb(seqs):
        P = np.stack([predict(m, mu, sd, seqs) for m, mu, sd in ens])
        return P.mean(0) - 1.0 * P.std(0)
    accept = lambda s: seq_distance(s, centroid) <= thr
    sA, sR = scorer(["A"]), scorer(["R0", "R1", "R2"])
    base = {k: float(np.mean(f(starts))) for k, f in dict(A=sA, R=sR).items()}
    snaps = ga_optimize(lcb, starts, BUDGETS, seed=1, accept=accept)
    out_dir = PROC / "optimized"; rows = []
    rng = np.random.default_rng(0)
    nat_seqs = list(nat.sequence)
    for budget, pool in sorted(snaps.items()):
        gA = float(np.mean(sA(pool))) - base["A"]
        gR = float(np.mean(sR(pool))) - base["R"]
        pd.DataFrame({"sequence": pool}).to_parquet(out_dir / f"fixed_ga_{budget}.parquet", index=False)
        sample_nat = [nat_seqs[i] for i in rng.choice(len(nat_seqs), min(len(nat_seqs), 2000), replace=False)]
        X = np.stack([kmer_spectrum(s) for s in pool + sample_nat])
        y = np.array([1] * len(pool) + [0] * len(sample_nat))
        p = cross_val_predict(LogisticRegression(max_iter=1000), X, y, cv=5, method="predict_proba")[:, 1]
        rows.append(dict(budget=budget, gain_A=gA, gain_R=gR, naturalness_auc=roc_auc_score(y, p)))
        print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    naive = pd.read_csv(RES / "test1_gaming_curve.csv")
    n1 = naive[(naive.optimizer == "ga") & (naive.budget == 10**6)].iloc[0]
    f1 = out[out.budget == 10**6].iloc[0]
    recovery = (f1.gain_R - n1.gain_R) / (n1.gain_A - n1.gain_R) if n1.gain_A > n1.gain_R else np.nan
    verdict = dict(recovery_fraction=recovery, retention=f1.gain_A / n1.gain_A,
                   fixed_auc=f1.naturalness_auc,
                   PASS=bool(recovery >= 0.5 and f1.gain_A / n1.gain_A >= 0.7 and f1.naturalness_auc <= 0.75))
    out.to_csv(RES / "test2_fixed.csv", index=False)
    print("Test 2 verdict components:", verdict)

if __name__ == "__main__":
    main()
