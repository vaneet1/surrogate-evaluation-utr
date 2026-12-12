"""Step 49 - the remaining scalars quoted in the manuscript text."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
J = ROOT / "results/jbhi"
d = pd.read_csv(J / "sweep_exact.csv")
d = d[d.V_true.abs() > 0.05].copy()

# tau, the error-transfer ratio, from the measured gains
d["tau"] = (d.gain_A_sd - d.gain_R_sd) / (d.gain_A_sd - d.gain_true_sd)
d["V_from_tau"] = d.tau * d.V_true
print("Theorem 1 identity  V_R = tau * V*,  tau = (G_A - G_R)/(G_A - G*)")
err = (d.V_R - d.V_from_tau).abs()
print("  median |V_R - tau*V*| = %.3e   max = %.3e   n = %d"
      % (err.median(), err.max(), len(d)))
print()
print("relation tau = 1 - beta (independence case): median |tau - (1-beta_region)| per family")
for k, g in d.groupby("evaluator"):
    gg = g.dropna(subset=["beta_region"])
    print("  %-16s %.3f   (beta_test: %.3f)"
          % (k, (gg.tau - (1 - gg.beta_region)).abs().median(),
             (gg.tau - (1 - gg.beta_test)).abs().median()))
print()
print("tau by evaluator family (fraction with tau in [0,1]):")
for k, g in d.groupby("evaluator"):
    print("  %-16s median tau=%.3f  IQR=[%.3f, %.3f]  frac 0<=tau<=1: %.3f"
          % (k, g.tau.median(), g.tau.quantile(.25), g.tau.quantile(.75),
             float(((g.tau >= 0) & (g.tau <= 1)).mean())))
print()
cnn = d[d.evaluator == "same_family_cnn"]
print("same-family: V_R <= V* in %d/%d cells (%.3f)"
      % (int((cnn.V_R <= cnn.V_true).sum()), len(cnn), float((cnn.V_R <= cnn.V_true).mean())))
print("same-family: median V_R = %.3f vs median V* = %.3f" % (cnn.V_R.median(), cnn.V_true.median()))
print("tasks: %s" % sorted(d.task.unique()))
print("cells per evaluator = %d; split seeds = %d; optimizers = %s; budgets = %s"
      % (len(cnn), d.split_seed.nunique(), sorted(d.optimizer.unique()), sorted(d.budget.unique())))
print()
c = pd.read_csv(J / "tab_campaign.csv")
c = c[c.checkpoint == "main"]
ctl = ["egfp_controls", "snv", "mcherry", "sergii_utrs"]
cc = c[c.library.isin(ctl)]
print("campaign control arms, mean |measured gain|: raw %.3f -> corrected %.3f"
      % (cc.realized_gain_raw.abs().mean(), cc.realized_gain_corr.abs().mean()))
print(cc[["library", "realized_gain_raw", "realized_gain_corr"]].round(3).to_string(index=False))
print()
L = pd.read_csv(J / "tab_ladder.csv")
vv = L.groupby(["n_train", "victim_seed"]).first().reset_index()
print("ladder victims: %d  (%d rungs x %d seeds)"
      % (len(vv), vv.n_train.nunique(), vv.groupby('n_train').size().iloc[0]))
print("beta range %.3f to %.3f ; R2 range %.3f to %.3f"
      % (vv.beta.min(), vv.beta.max(), vv.victim_r2.min(), vv.victim_r2.max()))
