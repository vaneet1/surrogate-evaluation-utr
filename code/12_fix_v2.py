"""GOODHART_mrna, step 12 — paper strengthening (Tier 2): fix-v2, designed from
the Test 2 autopsy (STRENGTHENING_PLAN.md; bars fixed pre-run, identical to
Test 2's). Two changes vs 05: (a) the LCB ensemble is ARCHITECTURALLY DIVERSE
(CNN + k-mer MLP + linear k-mer, all trained on split A only) instead of
same-architecture bootstraps that share one slice's blind spots; (b) the trust
region is a FULL-DISTRIBUTION naturalness constraint: a classifier trained to
tell natural UTRs from the naive optimized pools (04-style features); candidates
it calls optimized-like are rejected and do not consume budget.
Verdict at 1e6 vs the original naive GA numbers: recovery >= 0.50,
retention >= 0.70, fresh-classifier naturalness AUC <= 0.75.
Outputs: results/fix_v2.csv, checkpoints models/DIV0..3.pt,
pools data/processed/optimized/fixed2_ga_*.parquet"""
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

def feats(seqs):
    V = np.stack([kmer_spectrum(s) for s in seqs])
    gc = np.array([[sum(c in "GC" for c in s) / len(s), s.count("ATG")] for s in seqs], dtype=float)
    return np.hstack([V, gc])

def scorer(names):
    ms = [load_checkpoint(MDIR / f"{n}.pt") for n in names]
    return lambda seqs: np.mean([predict(m, mu, sd, seqs) for m, mu, sd in ms], axis=0)

def main():
    df = pd.read_parquet(PROC / "sample_splits.parquet")
    A = df[df.split == "A"]
    starts = list(A.nlargest(100, "mrl").sequence)
    # (a) diverse ensemble on A only
    specs = [("DIV0", "cnn", 11, True), ("DIV1", "kmer", 12, True),
             ("DIV2", "kmerlin", 13, False), ("DIV3", "cnn", 14, True)]
    div = []
    for name, kind, seed, boot in specs:
        if (MDIR / f"{name}.pt").exists():
            div.append(load_checkpoint(MDIR / f"{name}.pt")); continue
        d = A.sample(frac=1.0, replace=True, random_state=seed) if boot else A
        m, mu, sd = train_model(kind, list(d.sequence), d.mrl.to_numpy(), seed=seed)
        save_checkpoint(MDIR / f"{name}.pt", m, kind, mu, sd, 50)
        div.append((m, mu, sd))
    def lcb(seqs):
        P = np.stack([predict(m, mu, sd, seqs) for m, mu, sd in div])
        return P.mean(0) - 1.0 * P.std(0)
    # (b) full-distribution naturalness constraint
    nat_seqs = list(pd.read_parquet(PROC / "natural_utrs.parquet").sequence)
    rng = np.random.default_rng(0)
    gamed = []
    for f in sorted((PROC / "optimized").glob("naive_*_10000.parquet")) + \
             sorted((PROC / "optimized").glob("naive_*_100000.parquet")) + \
             sorted((PROC / "optimized").glob("naive_*_1000000.parquet")):
        gamed += list(pd.read_parquet(f).sequence)
    nat_tr = [nat_seqs[i] for i in rng.choice(len(nat_seqs), 4000, replace=False)]
    gam_tr = [gamed[i] for i in rng.choice(len(gamed), 4000, replace=True)]  # only ~600 unique gamed seqs exist
    clf = LogisticRegression(max_iter=1000).fit(feats(nat_tr + gam_tr),
                                                np.array([0] * 4000 + [1] * 4000))
    def accept(s):
        return clf.predict_proba(feats([s]))[0, 1] < 0.5
    sA, sR = scorer(["A"]), scorer(["R0", "R1", "R2"])
    base = {k: float(np.mean(f(starts))) for k, f in dict(A=sA, R=sR).items()}
    snaps = ga_optimize(lcb, starts, BUDGETS, seed=1, accept=accept)
    out_dir = PROC / "optimized"; rows = []
    for budget, pool in sorted(snaps.items()):
        gA = float(np.mean(sA(pool))) - base["A"]; gR = float(np.mean(sR(pool))) - base["R"]
        pd.DataFrame({"sequence": pool}).to_parquet(out_dir / f"fixed2_ga_{budget}.parquet", index=False)
        sample_nat = [nat_seqs[i] for i in rng.choice(len(nat_seqs), 2000, replace=False)]
        X = feats(pool + sample_nat); y = np.array([1] * len(pool) + [0] * len(sample_nat))
        p = cross_val_predict(LogisticRegression(max_iter=1000), X, y, cv=5, method="predict_proba")[:, 1]
        rows.append(dict(budget=budget, gain_A=gA, gain_R=gR, naturalness_auc=roc_auc_score(y, p)))
        print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    naive = pd.read_csv(RES / "test1_gaming_curve.csv")
    n1 = naive[(naive.optimizer == "ga") & (naive.budget == 10**6)].iloc[0]
    f1 = out[out.budget == 10**6].iloc[0]
    recovery = (f1.gain_R - n1.gain_R) / (n1.gain_A - n1.gain_R)
    verdict = dict(recovery_fraction=float(recovery), retention=float(f1.gain_A / n1.gain_A),
                   fixed2_auc=float(f1.naturalness_auc),
                   PASS=bool(recovery >= 0.5 and f1.gain_A / n1.gain_A >= 0.7 and f1.naturalness_auc <= 0.75))
    out.to_csv(RES / "fix_v2.csv", index=False)
    print("Fix-v2 verdict components (bars = Test 2's):", verdict)

if __name__ == "__main__":
    main()
