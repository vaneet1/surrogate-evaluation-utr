"""Step 47 - the deployable form of the correction.

A point correction V_R/(1-beta) is unstable because beta approaches 1. This
script evaluates instead (i) the one-sided claim that V_R is a lower bound on
the true vanishing fraction, and (ii) an interval [V_R, V_R/(1-min(beta,c))]
for a grid of caps c, reporting coverage of V_true and interval width.
Writes results/jbhi/tab_interval.csv.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/jbhi"
# all ten landscapes: the v2 sweep (4 tasks) plus the six added by 60_more_tasks.py.
# sweep_exact.csv is the superseded v1 file and is not shipped in the release.
d = pd.concat([pd.read_csv(OUT / "sweep_exact_v2.csv"),
               pd.read_csv(OUT / "sweep_extra.csv")], ignore_index=True)
d = d[d.V_true.abs() > 0.05].copy()

print("one-sided claim  V_R <= V_true  (protocol understates the illusory fraction)")
for k, g in d.groupby("evaluator"):
    print("  %-16s holds in %3d/%3d cells (%.3f)"
          % (k, int((g.V_R <= g.V_true).sum()), len(g), float((g.V_R <= g.V_true).mean())))

rows = []
for k, g in d.groupby("evaluator"):
    for src in ("beta_test", "beta_region"):
        for c in (0.5, 0.6, 0.7, 0.8, 0.9):
            hi = g.V_R / (1 - np.minimum(g[src], c))
            lo = g.V_R
            cov = float(((g.V_true >= np.minimum(lo, hi)) & (g.V_true <= np.maximum(lo, hi))).mean())
            rows.append(dict(evaluator=k, beta_source=src, cap=c, coverage=cov,
                             med_width=float((hi - lo).median()),
                             med_hi=float(hi.median())))
t = pd.DataFrame(rows)
t.to_csv(OUT / "tab_interval.csv", index=False)
print()
print(t[t.evaluator == "same_family_cnn"].round(3).to_string(index=False))
print()
print("all evaluators, beta_test:")
print(t[t.beta_source == "beta_test"].pivot(index="cap", columns="evaluator",
                                            values="coverage").round(3).to_string())
