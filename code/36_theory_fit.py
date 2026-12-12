"""GOODHART_mrna, step 36 — Phase C: theory fit for the phantom gap.
Selection-bias model: an optimizer that effectively screens B candidates
and keeps the argmax of (truth + oracle error) harvests an expected
phantom of about kappa * sigma_eff * sqrt(2 ln B), where sigma_eff is the
oracle's error scale on the optimized pool. Here sigma_eff is measured two
ways from the saved pools: mad_ar = mean |victim - reference| per sequence,
and ens_sd = mean per-sequence sd across the reference members. The model
is fit on ALL saved trajectories (script 27 restarts at the script-26
victim, script 35 ladder rungs), with kappa fit by least squares through
the origin. Pre-fixed reading: the model is supported if the median
relative error |Delta_pred - Delta_obs| / Delta_obs is <= 0.25 over rows
with Delta_obs >= 0.5, with the same kappa serving every regime.
Tee: .venv/bin/python code/36_theory_fit.py > results/run36.log 2>&1"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import load_checkpoint, predict

ROOT = Path(__file__).resolve().parent.parent
PROC, RES = ROOT / "data/processed", ROOT / "results"
MDIR = PROC / "models_v2"

def pool_scales(pool, pA, Rm):
    pa = pA(pool)
    pm = np.array([predict(*m, pool) for m in Rm])
    pr = pm.mean(axis=0)
    return float(np.mean(np.abs(pa - pr))), float(pm.std(axis=0).mean())

def main():
    Rm = [load_checkpoint(MDIR / f"R{i}.pt") for i in range(3)]
    frames = []
    r27 = pd.read_csv(RES / "v2_restarts.csv")
    A26 = load_checkpoint(MDIR / "A.pt")
    r27["regime"] = "v2_A49k"
    r27["pool_file"] = [PROC / f"optimized_v2/{o}_r{r}_{b}.parquet"
                         for o, r, b in zip(r27.optimizer, r27.restart, r27.budget)]
    r27["victim"] = "A26"
    frames.append(r27[["regime", "optimizer", "restart", "budget", "phantom_gap", "pool_file", "victim"]])
    lad = pd.read_csv(RES / "v2_ladder.csv")
    lad["regime"] = "ladder_" + lad.rung.astype(str)
    lad["pool_file"] = [PROC / f"ladder/{g}_{o}_r{r}_{b}.parquet"
                         for g, o, r, b in zip(lad.rung, lad.optimizer, lad.restart, lad.budget)]
    lad["victim"] = "ladder_" + lad.rung.astype(str)
    frames.append(lad[["regime", "optimizer", "restart", "budget", "phantom_gap", "pool_file", "victim"]])
    df = pd.concat(frames, ignore_index=True)
    print(f"trajectories rows: {len(df)}", flush=True)

    victims = {}
    def get_victim(name):
        if name not in victims:
            if name == "A26": victims[name] = A26
            else: victims[name] = load_checkpoint(PROC / f"ladder/victim_{name.split('_',1)[1]}.pt")
        return victims[name]
    scales = {}
    for pf, vn in zip(df.pool_file, df.victim):
        if pf not in scales:
            pool = list(pd.read_parquet(pf).sequence)
            m, mu, sd = get_victim(vn)
            scales[pf] = pool_scales(pool, lambda s: predict(m, mu, sd, s), Rm)
    df["mad_ar"] = [scales[p][0] for p in df.pool_file]
    df["ens_sd"] = [scales[p][1] for p in df.pool_file]
    df["sqrt2lnB"] = np.sqrt(2 * np.log(df.budget.astype(float)))
    df.to_csv(RES / "theory_fit_rows.csv", index=False)

    for sig in ("mad_ar", "ens_sd"):
        x = (df[sig] * df.sqrt2lnB).to_numpy(); y = df.phantom_gap.to_numpy()
        kappa = float(x @ y / (x @ x))
        pred = kappa * x
        ok = y >= 0.5
        rel = np.abs(pred[ok] - y[ok]) / y[ok]
        print(f"\nsigma = {sig}: kappa = {kappa:.3f}; median rel err (Delta>=0.5, n={ok.sum()}) = "
              f"{np.median(rel):.3f}; SUPPORTED (<=0.25): {np.median(rel) <= 0.25}", flush=True)
        df[f"pred_{sig}"] = pred
        print(df.groupby("regime").apply(
            lambda g: pd.Series({"obs_med": g.phantom_gap.median(),
                                 "pred_med": g[f"pred_{sig}"].median()})).round(2).to_string(), flush=True)
    df.to_csv(RES / "theory_fit_rows.csv", index=False)
    print("\n-> results/theory_fit_rows.csv")
    print("DONE")

if __name__ == "__main__":
    main()
