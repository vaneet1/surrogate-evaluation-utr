"""Step 51 - separate shared assay noise from shared model error.

The coefficient beta computed against a single averaged assay value is inflated
by measurement noise shared between the two residual series, because both use
the same Y.  With two replicates Y1, Y2 a cross-replicate estimator removes it:
    beta_cross = mean[Cov(A-Y1, R-Y2), Cov(A-Y2, R-Y1)] / Cov(A-Y1, A-Y2).
This script reports both for the main victim and for every ladder victim, and
also splits by read depth.  Writes results/jbhi/tab_noise.csv.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from models import load_checkpoint, predict            # noqa: E402
torch.set_num_threads(4)
GEO, PROC, OUT = ROOT / "data/raw/geo", ROOT / "data/processed", ROOT / "results/jbhi"


def load_replicates():
    reps = []
    for fn in ("GSM3130435_egfp_unmod_1.csv.gz", "GSM3130436_egfp_unmod_2.csv.gz"):
        df = pd.read_csv(GEO / fn, compression="gzip", low_memory=False)
        df.columns = [str(c).strip().lower() for c in df.columns]
        seq = df["utr"].astype(str).str.upper().str.replace("U", "T").str[:50]
        out = pd.DataFrame({"sequence": seq,
                            "rl": pd.to_numeric(df["rl"], errors="coerce"),
                            "tot": pd.to_numeric(df["total"], errors="coerce")})
        out = out[out.sequence.str.fullmatch(r"[ACGT]{50}")]
        reps.append(out.groupby("sequence", as_index=False).agg(rl=("rl", "mean"), tot=("tot", "sum")))
    m = reps[0].merge(reps[1], on="sequence", suffixes=("_1", "_2"))
    return m


def stats(eA1, eA2, eR1, eR2):
    """Naive beta uses the averaged target; cross uses opposite replicates."""
    c = lambda u, v: float(np.cov(u, v, bias=True)[0, 1])
    eA = 0.5 * (eA1 + eA2); eR = 0.5 * (eR1 + eR2)
    beta_naive = c(eA, eR) / np.var(eA)
    num = 0.5 * (c(eA1, eR2) + c(eA2, eR1))
    den = c(eA1, eA2)
    return beta_naive, num / den, num, den, float(np.var(eA))


def main():
    m = load_replicates()
    sp = pd.read_parquet(PROC / "sample_splits_v2.parquet")
    te = sp[sp.split == "test"].merge(m, on="sequence", how="inner")
    print(f"test sequences with both replicates: {len(te)}")
    seqs = list(te.sequence)
    y1, y2 = te.rl_1.to_numpy(), te.rl_2.to_numpy()
    print(f"replicate correlation on this set: {np.corrcoef(y1, y2)[0,1]:.4f}")
    # implied noise variance per replicate: Var(Y1-Y2)/2
    sig2 = float(np.var(y1 - y2) / 2)
    print(f"implied per-replicate noise variance sigma_xi^2 = {sig2:.4f} "
          f"(assay sd {np.sqrt(sig2):.3f} MRL units)")

    refs = [load_checkpoint(PROC / f"models_v2/R{i}.pt") for i in range(3)]
    Rp = np.mean([predict(mm, mu, sd, seqs) for mm, mu, sd in refs], axis=0)

    jobs = [("main victim A", PROC / "models_v2/A.pt")]
    for n in (5000, 20000, 50000, 85704):
        nm = "full" if n == 85704 else str(n)
        f0 = PROC / "ladder" / f"victim_{nm}.pt"
        if f0.exists():
            jobs.append((f"ladder {n} seed0", f0))
        for s in (1, 2, 3, 4):
            f1 = PROC / "ladder_ms" / f"victim_{n}_s{s}.pt"
            if f1.exists():
                jobs.append((f"ladder {n} seed{s}", f1))

    rows = []
    for name, ck in jobs:
        mm, mu, sd = load_checkpoint(ck)
        Ap = predict(mm, mu, sd, seqs)
        bn, bc, num, den, varA = stats(Ap - y1, Ap - y2, Rp - y1, Rp - y2)
        ybar = 0.5 * (y1 + y2)
        r2 = 1 - np.sum((Ap - ybar) ** 2) / np.sum((ybar - ybar.mean()) ** 2)
        rows.append(dict(model=name, n_train=int(name.split()[1]) if name.startswith("ladder") else 48974,
                         victim_r2=r2, beta_naive=bn, beta_cross=bc,
                         shared_cov=num, victim_err_var=den, naive_var=varA))
        print(f"  {name:20s} R2={r2:.3f}  beta_naive={bn:.3f}  beta_cross={bc:.3f}  "
              f"shared_cov={num:.4f}  Var(eA)={den:.4f}")
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "tab_noise.csv", index=False)

    lad = t[t.model.str.startswith("ladder")]
    if len(lad):
        from scipy.stats import spearmanr
        print()
        print("ladder only, rank correlation with victim R^2:")
        print("  beta_naive  rho = %.3f" % spearmanr(lad.victim_r2, lad.beta_naive).statistic)
        print("  beta_cross  rho = %.3f" % spearmanr(lad.victim_r2, lad.beta_cross).statistic)
        print()
        print(lad.groupby("n_train").agg(R2=("victim_r2", "mean"), naive=("beta_naive", "mean"),
                                         cross=("beta_cross", "mean"),
                                         shared=("shared_cov", "mean"),
                                         varA=("victim_err_var", "mean")).round(4).to_string())


if __name__ == "__main__":
    main()
