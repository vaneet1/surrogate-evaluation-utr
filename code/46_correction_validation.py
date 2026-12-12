"""Step 46 - does the shared-error correction recover the true vanishing
fraction on landscapes where the truth is known? Compares the raw protocol
estimate V_R against the corrected estimate V_R/(1-beta) for both sources of
beta, per evaluator family. Writes results/jbhi/tab_correction.csv."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/jbhi"
# all ten landscapes: the v2 sweep (4 tasks) plus the six added by 60_more_tasks.py.
# sweep_exact.csv is the superseded v1 file and is not shipped in the release.
d = pd.concat([pd.read_csv(OUT / "sweep_exact_v2.csv"),
               pd.read_csv(OUT / "sweep_extra.csv")], ignore_index=True)
d = d[(d.V_true.abs() > 0.05)].copy()

rows = []
for k, g in d.groupby("evaluator"):
    g = g.copy()
    base = (g.V_R - g.V_true).abs()
    rec = dict(evaluator=k, n=len(g), med_abs_err_raw=base.median(),
               med_V_R=g.V_R.median(), med_V_true=g.V_true.median())
    for nm, col in (("test", "beta_test"), ("region", "beta_region")):
        b = g[col].clip(upper=0.95)
        corr = g.V_R / (1 - b)
        err = (corr - g.V_true).abs()
        rec[f"med_V_corr_{nm}"] = corr.median()
        rec[f"med_abs_err_{nm}"] = err.median()
        rec[f"frac_improved_{nm}"] = float((err < base).mean())
    rows.append(rec)
t = pd.DataFrame(rows)
t.to_csv(OUT / "tab_correction.csv", index=False)
print(t.round(3).to_string())

print()
print("same-family evaluator only, by task:")
g = d[d.evaluator == "same_family_cnn"].copy()
for col, nm in (("beta_region", "region"), ("beta_test", "test")):
    g[f"err_{nm}"] = (g.V_R / (1 - g[col].clip(upper=0.95)) - g.V_true).abs()
g["err_raw"] = (g.V_R - g.V_true).abs()
print(g.groupby("task")[["err_raw", "err_region", "err_test"]].median().round(3).to_string())
print()
print("overall same-family: raw %.3f  region-corrected %.3f  test-corrected %.3f"
      % (g.err_raw.median(), g.err_region.median(), g.err_test.median()))
print("fraction of cells improved: region %.3f  test %.3f"
      % ((g.err_region < g.err_raw).mean(), (g.err_test < g.err_raw).mean()))
