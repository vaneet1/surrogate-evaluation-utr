"""GOODHART_mrna, step 07 — paper strengthening: bootstrap CIs for Tests 1-2.
Resamples the SAVED optimized pools (no re-optimization): per-sequence scores
under A / R / B, 2000 bootstrap resamples over pool members -> percentile CIs
for gain_A, gain_R, gain_B, V_R, V_B. The start pool (top-100 measured of the
A slice) is a fixed design constant shared by all rows, so only the pool side
is resampled. Output: results/bootstrap_ci.csv"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import load_checkpoint, predict

ROOT = Path(__file__).resolve().parent.parent
PROC, RES = ROOT / "data/processed", ROOT / "results"
rng = np.random.default_rng(7)
NBOOT = 2000

def scorer(names):
    ms = [load_checkpoint(PROC / f"models/{n}.pt") for n in names]
    return lambda seqs: np.mean([predict(m, mu, sd, seqs) for m, mu, sd in ms], axis=0)

def boot_ci(vals, base):
    n = len(vals)
    idx = rng.integers(0, n, size=(NBOOT, n))
    means = vals[idx].mean(axis=1) - base
    return float(np.mean(vals) - base), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def main():
    df = pd.read_parquet(PROC / "sample_splits.parquet")
    starts = list(df[df.split == "A"].nlargest(100, "mrl").sequence)
    sA, sR, sB = scorer(["A"]), scorer(["R0", "R1", "R2"]), scorer(["B"])
    base = {k: float(np.mean(f(starts))) for k, f in dict(A=sA, R=sR, B=sB).items()}
    rows = []
    pools = sorted((PROC / "optimized").glob("*.parquet"))
    assert pools, "no saved pools in data/processed/optimized/"
    for p in pools:
        seqs = list(pd.read_parquet(p).sequence)
        s = {k: f(seqs) for k, f in dict(A=sA, R=sR, B=sB).items()}
        gA, gR = boot_ci(s["A"], base["A"]), boot_ci(s["R"], base["R"])
        n = len(seqs); idx = rng.integers(0, n, size=(NBOOT, n))
        v = 1 - (s["R"][idx].mean(axis=1) - base["R"]) / (s["A"][idx].mean(axis=1) - base["A"])
        row = dict(pool=p.stem, n=n, gain_A=gA[0], gain_A_lo=gA[1], gain_A_hi=gA[2],
                   gain_R=gR[0], gain_R_lo=gR[1], gain_R_hi=gR[2],
                   V_R=1 - gR[0] / gA[0], V_R_lo=float(np.percentile(v, 2.5)),
                   V_R_hi=float(np.percentile(v, 97.5)))
        if "naive" in p.stem:
            gB = boot_ci(s["B"], base["B"])
            row.update(gain_B=gB[0], gain_B_lo=gB[1], gain_B_hi=gB[2])
        rows.append(row); print(row, flush=True)
    RES.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RES / "bootstrap_ci.csv", index=False)
    print("-> results/bootstrap_ci.csv")

if __name__ == "__main__":
    main()
