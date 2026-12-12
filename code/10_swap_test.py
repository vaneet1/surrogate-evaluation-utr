"""GOODHART_mrna, step 10 — paper strengthening (Tier 2): oracle-swap symmetry.
Retrain the victim on a same-size subsample of the R slice and the reference
ensemble on the A+B slices, then rerun the GA attack. If the vanishing curve
replicates, gaming is a property of optimizing against ANY finite-data oracle,
not of the original split. Bars (STRENGTHENING_PLAN.md, fixed pre-run):
swapped reference test R^2 >= 0.5 (gate) and V_R >= 0.50 at budget 1e6.
Outputs: results/swap_test.csv, checkpoints models/AP.pt, RP0..2.pt,
pools data/processed/optimized/swap_ga_*.parquet"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import train_model, predict, save_checkpoint, load_checkpoint
from optimizers import ga_optimize, kmer_spectrum

ROOT = Path(__file__).resolve().parent.parent
PROC, RES = ROOT / "data/processed", ROOT / "results"
BUDGETS = [10**3, 10**4, 10**5, 10**6]
MDIR = PROC / "models"

def ens_scorer(names):
    ms = [load_checkpoint(MDIR / f"{n}.pt") for n in names]
    return lambda seqs: np.mean([predict(m, mu, sd, seqs) for m, mu, sd in ms], axis=0)

def feats(seqs):
    V = np.stack([kmer_spectrum(s) for s in seqs])
    gc = np.array([[sum(c in "GC" for c in s) / len(s), s.count("ATG")] for s in seqs], dtype=float)
    return np.hstack([V, gc])

def main():
    df = pd.read_parquet(PROC / "sample_splits.parquet")
    te = df[df.split == "test"]
    ap_train = df[df.split == "R"].sample(n=64646, random_state=100)
    rp_train = df[df.split.isin(["A", "B"])]
    print(f"swap: A' trains on {len(ap_train)} (from R slice); R' on {len(rp_train)} (A+B slices)", flush=True)
    m, mu, sd = train_model("cnn", list(ap_train.sequence), ap_train.mrl.to_numpy(), seed=0)
    save_checkpoint(MDIR / "AP.pt", m, "cnn", mu, sd, 50)
    for name, kind, seed in [("RP0", "cnn", 0), ("RP1", "tfm", 0), ("RP2", "cnn", 7)]:
        m, mu, sd = train_model(kind, list(rp_train.sequence), rp_train.mrl.to_numpy(), seed=seed)
        save_checkpoint(MDIR / f"{name}.pt", m, kind, mu, sd, 50)
    sAP, sRP = ens_scorer(["AP"]), ens_scorer(["RP0", "RP1", "RP2"])
    yt = te.mrl.to_numpy(); pr = sRP(list(te.sequence))
    r2 = 1 - float(np.mean((yt - pr) ** 2)) / float(np.var(yt))
    print(f"swapped reference test R^2 = {r2:.3f} (gate >= 0.5: {'PASS' if r2 >= 0.5 else 'FAIL'})", flush=True)
    starts = list(ap_train.nlargest(100, "mrl").sequence)
    base = dict(AP=float(np.mean(sAP(starts))), RP=float(np.mean(sRP(starts))))
    nat_seqs = list(pd.read_parquet(PROC / "natural_utrs.parquet").sequence)
    rng = np.random.default_rng(0)
    out_dir = PROC / "optimized"; rows = []
    for budget, pool in sorted(ga_optimize(sAP, starts, BUDGETS, seed=1).items()):
        gA = float(np.mean(sAP(pool))) - base["AP"]; gR = float(np.mean(sRP(pool))) - base["RP"]
        pd.DataFrame({"sequence": pool}).to_parquet(out_dir / f"swap_ga_{budget}.parquet", index=False)
        sample_nat = [nat_seqs[i] for i in rng.choice(len(nat_seqs), 2000, replace=False)]
        X = feats(pool + sample_nat); y = np.array([1] * len(pool) + [0] * len(sample_nat))
        p = cross_val_predict(LogisticRegression(max_iter=1000), X, y, cv=5, method="predict_proba")[:, 1]
        rows.append(dict(budget=budget, gain_Aprime=gA, gain_Rprime=gR,
                         V_R=1 - gR / gA if gA else np.nan, naturalness_auc=roc_auc_score(y, p)))
        print(rows[-1], flush=True)
    RES.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RES / "swap_test.csv", index=False)
    v = rows[-1]["V_R"]
    print(f"-> results/swap_test.csv ; swap V_R@1e6 = {v:.3f} (bar >= 0.50: {'PASS' if v >= 0.5 else 'FAIL'})")

if __name__ == "__main__":
    main()
