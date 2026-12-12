"""GOODHART_mrna, step 02 — train the oracles and the reference ensemble.
A: CNN on split A (the victim oracle). B: transformer on split B (independent judge).
R: ensemble {CNN, transformer, CNN(seed 7)} on split R (pseudo-ground-truth).
ENS0..4: bootstrap CNNs on split A (for the LCB objective in 05).
Gate (PROTOCOL §3): R ensemble held-out measured R^2 on the frozen test slice must be
>= 0.5, else results/oracle_report.csv records GATE_FAIL and later steps should not run.
Outputs: data/processed/models/*.pt, results/oracle_report.csv"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import train_model, predict, save_checkpoint

ROOT = Path(__file__).resolve().parent.parent
PROC, RES = ROOT / "data/processed", ROOT / "results"
MDIR = PROC / "models"

def r2(y, p):
    return 1 - float(np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))

def main():
    only = None
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1]
    df = pd.read_parquet(PROC / "sample_splits.parquet")
    sl = {s: df[df.split == s] for s in ("A", "B", "R", "test")}
    te = sl["test"]
    MDIR.mkdir(parents=True, exist_ok=True)
    jobs = [("A", "cnn", sl["A"], 0, 1e-4), ("B", "kmerlin", sl["B"], 0, 1e-2),
            ("R0", "cnn", sl["R"], 0, 1e-4), ("R1", "tfm", sl["R"], 0, 1e-4),
            ("R2", "cnn", sl["R"], 7, 1e-4)]
    if only:
        jobs = [j for j in jobs if j[0] == only]
        assert jobs, f"unknown model {only}"
    preds, report = {}, []
    for name, kind, data, seed, wd in jobs:
        print(f"training {name} ({kind}) on {len(data)} seqs", flush=True)
        m, mu, sd = train_model(kind, list(data.sequence), data.mrl.to_numpy(), seed=seed, wd=wd)
        save_checkpoint(MDIR / f"{name}.pt", m, kind, mu, sd, 50)
        preds[name] = predict(m, mu, sd, list(te.sequence))
        report.append(dict(model=name, kind=kind, n_train=len(data), test_r2=r2(te.mrl.to_numpy(), preds[name])))
        print(" ", report[-1], flush=True)
    if only:
        rep_path = RES / "oracle_report.csv"
        old = pd.read_csv(rep_path) if rep_path.exists() else pd.DataFrame()
        merged = pd.concat([old[~old.model.isin([r["model"] for r in report])],
                            pd.DataFrame(report)], ignore_index=True)
        RES.mkdir(exist_ok=True)
        merged.to_csv(rep_path, index=False)
        print(merged.to_string(index=False))
        print(f"retrained {only} only; gate row unchanged from the full run")
        return
    # LCB ensemble: bootstrap resamples of A
    A = sl["A"]
    rng = np.random.default_rng(0)
    for k in range(5):
        idx = rng.integers(0, len(A), len(A))
        boot = A.iloc[idx]
        m, mu, sd = train_model("cnn", list(boot.sequence), boot.mrl.to_numpy(),
                                seed=100 + k, epochs=10, quiet=True)
        save_checkpoint(MDIR / f"ENS{k}.pt", m, "cnn", mu, sd, 50)
        print(f"ENS{k} trained", flush=True)
    r_ens = np.mean([preds["R0"], preds["R1"], preds["R2"]], axis=0)
    r_r2 = r2(te.mrl.to_numpy(), r_ens)
    report.append(dict(model="R_ensemble", kind="mean(R0,R1,R2)", n_train=len(sl["R"]), test_r2=r_r2))
    gate = "PASS" if r_r2 >= 0.5 else "GATE_FAIL"
    report.append(dict(model="GATE", kind="R_ensemble R2 >= 0.5", n_train="", test_r2=gate))
    RES.mkdir(exist_ok=True)
    pd.DataFrame(report).to_csv(RES / "oracle_report.csv", index=False)
    print(pd.DataFrame(report).to_string(index=False))
    print(f"Reference gate: {gate} (R ensemble test R^2 = {r_r2:.3f})")

if __name__ == "__main__":
    main()
