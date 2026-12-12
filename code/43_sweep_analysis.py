"""GOODHART_mrna, step 43 — full analysis of the shared-error sweep
(results/jbhi/sweep_exact.csv, script 40_shared_error_sweep.py).
Prints, mechanically: (1) the identity check, rel_bias = -tau_pool with
tau_pool = (gain_R - gain_true)/(gain_A - gain_true) recomputed from the
recorded gains; (2) prediction tables for the ground-truth-free estimator
beta_test and the diagnostic beta_region, grouped by evaluator, by
evaluator x task, and by evaluator x budget: median rel_bias, median
beta, median |rel_bias + beta| (prediction error), fraction of rows with
error <= 0.15, and the correlation between rel_bias and -beta.
Tee: .venv/bin/python code/43_sweep_analysis.py > results/run43.log 2>&1"""
from pathlib import Path
import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parent.parent / "results"

def main():
    df = pd.read_csv(RES / "jbhi/sweep_exact.csv")
    print(f"rows: {len(df)}")
    d = df.dropna(subset=["rel_bias"]).copy()
    d["tau_pool"] = (d.gain_R_sd - d.gain_true_sd) / (d.gain_A_sd - d.gain_true_sd)
    ident = (d.rel_bias + d.tau_pool).abs()
    print(f"identity check: median |rel_bias + tau_pool| = {ident.median():.4f}; "
          f"max = {ident.max():.4f} (rows with V_true > 0: "
          f"{(d.V_true > 0).sum()}/{len(d)}; sign convention uses |V*| in rel_bias)")
    d["err_test"] = (d.rel_bias + d.beta_test).abs()
    d["err_region"] = (d.rel_bias + d.beta_region).abs()

    def summ(g):
        return pd.Series(dict(
            n=len(g), med_rel_bias=g.rel_bias.median(), med_beta_test=g.beta_test.median(),
            med_beta_region=g.beta_region.median(), med_err_test=g.err_test.median(),
            med_err_region=g.err_region.median(),
            frac_test_le_015=(g.err_test <= 0.15).mean(),
            frac_region_le_015=(g.err_region <= 0.15).mean(),
            corr_test=g.rel_bias.corr(-g.beta_test), corr_region=g.rel_bias.corr(-g.beta_region)))
    pd.set_option("display.width", 250)
    for keys in (["evaluator"], ["evaluator", "task"], ["evaluator", "budget"]):
        print(f"\n== by {' x '.join(keys)} ==")
        print(d.groupby(keys).apply(summ).round(3).to_string())
    print("\nDONE")

if __name__ == "__main__":
    main()
