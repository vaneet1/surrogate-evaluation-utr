"""GOODHART_mrna, step 26 — Phase A: train v2 oracles on the filtered splits.
F8 fix: the reference ensemble is three CNNs (seeds 0/7/21) — the v1 transformer
member (R^2 0.527 eGFP, 0.151 mCherry) is dropped; every member is reported
individually. A = CNN on A (victim). B = linear 4-mer on B (judge; disagreement
probe per F5 — its raw gains are never interpreted as MRL changes).
Gate (carried from PROTOCOL): R ensemble test R^2 >= 0.5, printed BEFORE any
optimization. F10 fix: start-pool baselines under every scorer are written to
results/baselines_v2.csv. Tee: python3 code/26_train_oracles_v2.py
> results/run26.log 2>&1"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import train_model, predict, save_checkpoint

ROOT = Path(__file__).resolve().parent.parent
PROC, RES = ROOT / "data/processed", ROOT / "results"
MDIR = PROC / "models_v2"

def r2(y, p):
    return 1 - float(np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))

def main():
    df = pd.read_parquet(PROC / "sample_splits_v2.parquet")
    sl = {s: df[df.split == s] for s in ("A", "B", "R", "test")}
    te = sl["test"]
    MDIR.mkdir(parents=True, exist_ok=True)
    jobs = [("A", "cnn", sl["A"], 0, 1e-4), ("B", "kmerlin", sl["B"], 0, 1e-2),
            ("R0", "cnn", sl["R"], 0, 1e-4), ("R1", "cnn", sl["R"], 7, 1e-4),
            ("R2", "cnn", sl["R"], 21, 1e-4)]
    preds, report, store = {}, [], {}
    for name, kind, data, seed, wd in jobs:
        print(f"training {name} ({kind}, seed {seed}) on {len(data)} seqs", flush=True)
        m, mu, sd = train_model(kind, list(data.sequence), data.mrl.to_numpy(), seed=seed, wd=wd)
        save_checkpoint(MDIR / f"{name}.pt", m, kind, mu, sd, 50)
        p = predict(m, mu, sd, list(te.sequence))
        preds[name] = p; store[name] = (m, mu, sd)
        report.append(dict(model=name, kind=kind, n_train=len(data), test_r2=r2(te.mrl.to_numpy(), p)))
        print(f"  {name} test R2 = {report[-1]['test_r2']:.3f}", flush=True)
    ens = np.mean([preds[k] for k in ("R0", "R1", "R2")], axis=0)
    gate_r2 = r2(te.mrl.to_numpy(), ens)
    report.append(dict(model="R_ensemble", kind="mean(R0,R1,R2)", n_train=len(sl["R"]), test_r2=gate_r2))
    verdict = "PASS" if gate_r2 >= 0.5 else "FAIL"
    report.append(dict(model="GATE", kind=f"R_ensemble R2 >= 0.5: {verdict}", n_train=None, test_r2=gate_r2))
    RES.mkdir(exist_ok=True)
    pd.DataFrame(report).to_csv(RES / "oracle_report_v2.csv", index=False)
    print(f"R ensemble test R2 = {gate_r2:.3f}  GATE {verdict}", flush=True)

    starts = sl["A"].nlargest(100, "mrl")
    seqs = list(starts.sequence)
    base = {"measured_mrl": float(starts.mrl.mean()),
            "median_total_reads": float(starts.total_reads.median())}
    for name in ("A", "B"):
        m, mu, sd = store[name]
        base[f"start_mean_{name}"] = float(predict(m, mu, sd, seqs).mean())
    rp = np.mean([predict(*store[k], seqs) for k in ("R0", "R1", "R2")], axis=0)
    base["start_mean_R"] = float(rp.mean())
    pd.DataFrame([base]).to_csv(RES / "baselines_v2.csv", index=False)
    print("baselines:", {k: round(v, 3) for k, v in base.items()}, flush=True)
    print("-> results/oracle_report_v2.csv, results/baselines_v2.csv; checkpoints in data/processed/models_v2/")

if __name__ == "__main__":
    main()
