"""44_transfer_analysis.py

When does a heterogeneous evaluator repair the protocol, and can that be
predicted in advance?

Input: results/jbhi/sweep_exact.csv (script 40). Each cell
(task, split_seed, optimizer, budget) has three evaluator rows
(same_family_cnn, heterogeneous, kmer_ridge) sharing one victim and one
optimized pool, with rel_bias and two error-regression coefficients:
beta_test (errors on the held-out slice; ground-truth-free) and
beta_region (errors on 2-mutant neighbors of the pool; uses truth, so a
mechanism diagnostic, not an estimator).

Repair in a cell = |rel_bias_het| < |rel_bias_cnn|.

Analyses:
  1. Per task: median |rel_bias| cnn vs het, fraction of cells repaired,
     median beta_region / beta_test of the het evaluator.
  2. Across het cells: Spearman correlation of |rel_bias_het| with
     beta_region vs beta_test (which one tracks the actual bias?).
  3. Threshold separation: for a grid of cutoffs, how well do
     beta_region < c and beta_test < c classify repaired cells?
  4. Same correlations for the same-family and ridge evaluators, as
     controls.
  5. Deployable predictors only (beta_test, rho_test, ref_r2, n_unique):
     Spearman correlation with the repair margin
     |rel_bias_cnn| - |rel_bias_het|.

Usage: python3 code/44_transfer_analysis.py [path/to/sweep_exact.csv]
"""

import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DEFAULT = "results/jbhi/sweep_exact.csv"
path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
df = pd.read_csv(path)
print(f"loaded {path}: {len(df)} rows")

KEY = ["task", "split_seed", "optimizer", "budget"]
piv = df.pivot_table(index=KEY, columns="evaluator", values="rel_bias")
piv.columns = [f"bias_{c}" for c in piv.columns]
het = df[df.evaluator == "heterogeneous"].set_index(KEY)
for col in ["beta_test", "beta_region", "rho_test", "rho_region", "ref_r2", "n_unique"]:
    piv[f"het_{col}"] = het[col]
piv = piv.dropna(subset=["bias_same_family_cnn", "bias_heterogeneous"])
piv["repaired"] = piv["bias_heterogeneous"].abs() < piv["bias_same_family_cnn"].abs()
piv["margin"] = piv["bias_same_family_cnn"].abs() - piv["bias_heterogeneous"].abs()
piv["task_name"] = [k[0] for k in piv.index]
print(f"paired cells: {len(piv)}")

print("\n== 1. Repair by task ==")
for task, g in piv.groupby("task_name"):
    print(
        f"{task:10s} cells={len(g):3d}  median|bias| cnn={g['bias_same_family_cnn'].abs().median():.3f} "
        f"het={g['bias_heterogeneous'].abs().median():.3f}  repaired={g['repaired'].mean():.2f}  "
        f"median het beta_region={g['het_beta_region'].median():.3f} beta_test={g['het_beta_test'].median():.3f}"
    )
g = piv
print(
    f"{'ALL':10s} cells={len(g):3d}  median|bias| cnn={g['bias_same_family_cnn'].abs().median():.3f} "
    f"het={g['bias_heterogeneous'].abs().median():.3f}  repaired={g['repaired'].mean():.2f}  "
    f"median het beta_region={g['het_beta_region'].median():.3f} beta_test={g['het_beta_test'].median():.3f}"
)

print("\n== 2. Which beta tracks the het bias magnitude? (Spearman, het cells) ==")
for pred in ["het_beta_region", "het_beta_test", "het_rho_region", "het_rho_test"]:
    rho, p = spearmanr(piv[pred], piv["bias_heterogeneous"].abs())
    print(f"corr(|rel_bias_het|, {pred:16s}) = {rho:+.3f}  (p={p:.2g})")

print("\n== 3. Threshold separation of repaired vs unrepaired het cells ==")
for pred in ["het_beta_region", "het_beta_test"]:
    best = None
    for c in np.arange(0.05, 1.55, 0.05):
        call = piv[pred] < c
        acc = (call == piv["repaired"]).mean()
        if best is None or acc > best[1]:
            best = (c, acc)
    print(f"{pred:16s}: best cutoff {best[0]:.2f} -> accuracy {best[1]:.3f} "
          f"(base rate repaired = {piv['repaired'].mean():.3f})")

print("\n== 4. Controls: |rel_bias| vs its own betas, by evaluator ==")
for ev, sub in df.groupby("evaluator"):
    sub = sub.dropna(subset=["beta_region", "beta_test"])
    r_reg, _ = spearmanr(sub["beta_region"], sub["rel_bias"].abs())
    r_test, _ = spearmanr(sub["beta_test"], sub["rel_bias"].abs())
    print(f"{ev:18s} n={len(sub):3d}  corr(|bias|, beta_region)={r_reg:+.3f}  "
          f"corr(|bias|, beta_test)={r_test:+.3f}  median beta_region={sub['beta_region'].median():.3f} "
          f"beta_test={sub['beta_test'].median():.3f}")

print("\n== 5. Deployable predictors of the repair margin (no ground truth) ==")
for pred in ["het_beta_test", "het_rho_test", "het_ref_r2", "het_n_unique"]:
    rho, p = spearmanr(piv[pred], piv["margin"])
    print(f"corr(margin, {pred:14s}) = {rho:+.3f}  (p={p:.2g})")
rho, p = spearmanr(piv["het_beta_region"], piv["margin"])
print(f"corr(margin, het_beta_region) = {rho:+.3f}  (p={p:.2g})  [diagnostic only: uses truth]")

print("\nDONE")
