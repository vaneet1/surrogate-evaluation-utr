"""Step 61 - replicate the accuracy finding on the second reporter library.

Builds read-filtered splits for the mCherry library of GSE114002, fits a fixed
evaluator ensemble and victims of graded training size, and reports the
error-transfer slope and its covariance and variance components against the
held-out test slice. Resumable: finished checkpoints are reused.

  python3 code/61_mcherry_ladder.py --stage splits
  python3 code/61_mcherry_ladder.py --stage eval   --k 0|1
  python3 code/61_mcherry_ladder.py --stage victim --rung 5000|15000|40000 --seed 1|2
  python3 code/61_mcherry_ladder.py --stage report
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from models import train_model, predict, save_checkpoint, load_checkpoint   # noqa: E402
torch.set_num_threads(4)
GEO, PROC, OUT = ROOT / "data/raw/geo", ROOT / "data/processed", ROOT / "results/jbhi"
MC = PROC / "mcherry_v2"; MC.mkdir(parents=True, exist_ok=True)
SPL = PROC / "mcherry_splits_v2.parquet"
RUNGS = (5000, 15000, 30000)
EVAL_N, EVAL_EPOCHS = 40000, 8
EPOCHS = 10   # fixed across rungs so training effort scales only with data size
MIN_READS = 100


def build_splits():
    reps = []
    for fn in ("GSM3130441_mcherry_1.csv.gz", "GSM3130442_mcherry_2.csv.gz"):
        df = pd.read_csv(GEO / fn, compression="gzip", low_memory=False)
        df.columns = [str(c).strip().lower() for c in df.columns]
        out = pd.DataFrame({"sequence": df["utr"].astype(str).str.upper().str.replace("U", "T").str[:50],
                            "rl": pd.to_numeric(df["rl"], errors="coerce"),
                            "tot": pd.to_numeric(df["total"], errors="coerce")})
        out = out[out.sequence.str.fullmatch(r"[ACGT]{50}")]
        reps.append(out.groupby("sequence", as_index=False).agg(rl=("rl", "mean"), tot=("tot", "sum")))
    m = reps[0].merge(reps[1], on="sequence", suffixes=("_1", "_2"))
    print(f"joined {len(m)} sequences, replicate corr before filter "
          f"{np.corrcoef(m.rl_1, m.rl_2)[0,1]:.4f}")
    m = m[(m.tot_1 >= MIN_READS) & (m.tot_2 >= MIN_READS)].copy()
    m["mrl"] = (m.rl_1 + m.rl_2) / 2
    print(f"after filter {len(m)}, replicate corr {np.corrcoef(m.rl_1, m.rl_2)[0,1]:.4f}, "
          f"mean {m.mrl.mean():.3f}, sd {m.mrl.std():.3f}")
    rng = np.random.default_rng(20261127)
    m = m.iloc[rng.permutation(len(m))].reset_index(drop=True)
    n = len(m)
    nte, nev = int(0.05 * n), int(0.50 * n)
    m["split"] = ["test"] * nte + ["R"] * nev + ["A"] * (n - nte - nev)
    m[["sequence", "mrl", "rl_1", "rl_2", "split"]].to_parquet(SPL, index=False)
    print("split sizes:", m.split.value_counts().to_dict())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--rung", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.stage == "splits":
        build_splits(); return
    sp = pd.read_parquet(SPL)
    if a.stage == "eval":
        ck = MC / f"R{a.k}.pt"
        if ck.exists():
            print("exists"); return
        d = sp[sp.split == "R"]
        d = d.iloc[np.random.default_rng(900 + a.k).permutation(len(d))[:EVAL_N]]
        m, mu, sd = train_model("cnn", list(d.sequence), d.mrl.to_numpy(), seed=50 + a.k,
                                wd=1e-4, epochs=EVAL_EPOCHS, quiet=True)
        save_checkpoint(ck, m, "cnn", mu, sd, 50)
        te = sp[sp.split == "test"]
        p = predict(m, mu, sd, list(te.sequence))
        print(f"R{a.k} test R2 = {1 - np.sum((p - te.mrl.to_numpy())**2)/np.sum((te.mrl.to_numpy()-te.mrl.mean())**2):.4f}")
        return
    if a.stage == "victim":
        ck = MC / f"victim_{a.rung}_s{a.seed}.pt"
        if ck.exists():
            print("exists"); return
        pool = sp[sp.split == "A"].reset_index(drop=True)
        perm = np.random.default_rng(20261127).permutation(len(pool))
        d = pool.iloc[perm[:a.rung]]
        m, mu, sd = train_model("cnn", list(d.sequence), d.mrl.to_numpy(), seed=a.seed, wd=1e-4, epochs=EPOCHS, quiet=True)
        save_checkpoint(ck, m, "cnn", mu, sd, 50)
        print(f"victim {a.rung} seed {a.seed} trained on {len(d)}")
        return
    if a.stage == "report":
        te = sp[sp.split == "test"]
        seqs, y = list(te.sequence), te.mrl.to_numpy()
        y1, y2 = te.rl_1.to_numpy(), te.rl_2.to_numpy()
        refs = [load_checkpoint(MC / f"R{k}.pt") for k in (0, 1) if (MC / f"R{k}.pt").exists()]
        Rp = np.mean([predict(m, mu, sd, seqs) for m, mu, sd in refs], axis=0)
        r2R = 1 - np.sum((Rp - y) ** 2) / np.sum((y - y.mean()) ** 2)
        print(f"evaluator ensemble of {len(refs)}: test R2 = {r2R:.4f}")
        rows = []
        for rung in RUNGS:
            for seed in (1, 2):
                ck = MC / f"victim_{rung}_s{seed}.pt"
                if not ck.exists():
                    continue
                m, mu, sd = load_checkpoint(ck)
                Ap = predict(m, mu, sd, seqs)
                eA, eR = Ap - y, Rp - y
                cov = float(np.mean((eA - eA.mean()) * (eR - eR.mean())))
                beta = cov / float(np.var(eA))
                c = lambda u, v: float(np.cov(u, v, bias=True)[0, 1])
                bx = 0.5 * (c(Ap - y1, Rp - y2) + c(Ap - y2, Rp - y1)) / c(Ap - y1, Ap - y2)
                r2 = 1 - np.sum(eA ** 2) / np.sum((y - y.mean()) ** 2)
                rows.append(dict(rung=rung, seed=seed, victim_r2=r2, beta=beta, beta_cross=bx,
                                 shared_cov=cov, victim_err_var=float(np.var(eA))))
                print(f"  rung {rung} seed {seed}: R2={r2:.3f} beta={beta:.3f} "
                      f"beta_cross={bx:.3f} cov={cov:.4f} var={float(np.var(eA)):.4f}")
        t = pd.DataFrame(rows)
        t.to_csv(OUT / "tab_mcherry_ladder.csv", index=False)
        if len(t) > 2:
            from scipy.stats import spearmanr
            print(f"\nspearman(R2, beta) = {spearmanr(t.victim_r2, t.beta).statistic:.3f} over {len(t)} models")
            print(t.groupby("rung").agg(R2=("victim_r2", "mean"), beta=("beta", "mean"),
                                        cross=("beta_cross", "mean"), cov=("shared_cov", "mean"),
                                        var=("victim_err_var", "mean")).round(4).to_string())


if __name__ == "__main__":
    main()
