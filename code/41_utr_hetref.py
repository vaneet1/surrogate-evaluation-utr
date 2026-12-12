"""GOODHART_mrna, step 41 — heterogeneous evaluator on the UTR assay.
Trains a linear 4-mer model (models.py 'kmerlin', wd 1e-2) on the SAME
146,925-sequence evaluator slice that trained the CNN reference ensemble
of script 26, then re-scores every saved optimized pool from scripts 27
(restarts) and 35 (ladder) with it. Start pools are reconstructed exactly
as in script 27 (top-1000 measured in the victim slice; rng 1000+r draws
of 100). Reports V and the phantom gap under both evaluators on identical
pools. The kmerlin judge's own test R2 is printed first: the comparison
only means something because the judge is the weaker model by R2.
Outputs: results/utr_hetref.csv (+ summary in the log).
Tee: .venv/bin/python code/41_utr_hetref.py > results/run41.log 2>&1"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import train_model, predict, save_checkpoint

ROOT = Path(__file__).resolve().parent.parent
PROC, RES = ROOT / "data/processed", ROOT / "results"
BUDGETS = [1000, 10000, 100000, 1000000]

def main():
    sp = pd.read_parquet(PROC / "sample_splits_v2.parquet")
    R = sp[sp.split == "R"]; T = sp[sp.split == "test"]; A = sp[sp.split == "A"]
    het, mu, sd = train_model("kmerlin", list(R.sequence), R.mrl.to_numpy(), seed=0, wd=1e-2)
    save_checkpoint(PROC / "models_v2/HET.pt", het, "kmerlin", mu, sd, 50)
    pT = predict(het, mu, sd, list(T.sequence))
    r2 = 1 - float(np.mean((pT - T.mrl.to_numpy()) ** 2) / np.var(T.mrl.to_numpy()))
    print(f"kmerlin judge on R slice: test R2 = {r2:.3f} (CNN reference ensemble: 0.821)", flush=True)
    scH = lambda seqs: predict(het, mu, sd, list(seqs))

    top1000 = A.nlargest(1000, "mrl")
    starts_by_r = {}
    for r in range(25):
        rng = np.random.default_rng(1000 + r)
        starts_by_r[r] = list(top1000.sequence.iloc[rng.choice(1000, size=100, replace=False)])

    rows = []
    r27 = pd.read_csv(RES / "v2_restarts.csv")
    for row in r27.itertuples():
        pool = list(pd.read_parquet(PROC / f"optimized_v2/{row.optimizer}_r{row.restart}_{row.budget}.parquet").sequence)
        gH = float(scH(pool).mean() - scH(starts_by_r[row.restart]).mean())
        rows.append(dict(source="restarts27", optimizer=row.optimizer, restart=row.restart, budget=row.budget,
                         gain_A=row.gain_A, gain_R_cnn=row.gain_R, gain_het=gH,
                         V_cnn=1 - row.gain_R / row.gain_A, V_het=1 - gH / row.gain_A))
    lad = pd.read_csv(RES / "v2_ladder.csv")
    for row in lad.itertuples():
        pool = list(pd.read_parquet(PROC / f"ladder/{row.rung}_{row.optimizer}_r{row.restart}_{row.budget}.parquet").sequence)
        gH = float(scH(pool).mean() - scH(starts_by_r[row.restart]).mean())
        rows.append(dict(source=f"ladder_{row.rung}", optimizer=row.optimizer, restart=row.restart, budget=row.budget,
                         gain_A=row.gain_A, gain_R_cnn=row.gain_R, gain_het=gH,
                         V_cnn=1 - row.gain_R / row.gain_A, V_het=1 - gH / row.gain_A))
    df = pd.DataFrame(rows); df.to_csv(RES / "utr_hetref.csv", index=False)
    print("\nmedians at budget 1e6:")
    print(df[df.budget == 1000000].groupby(["source", "optimizer"])[["V_cnn", "V_het"]].median().round(3).to_string())
    print("-> results/utr_hetref.csv")
    print("DONE")

if __name__ == "__main__":
    main()
