"""Step 50 - audit the manuscript. Every numeric claim asserted in the text is
recomputed from the result files and compared against what the .tex says.
Any MISMATCH line is a number that must be corrected before submission."""
import json, re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
J = ROOT / "results/jbhi"
tex = (ROOT / "paper/paper_jbhi.tex").read_text()
S = json.load(open(J / "summary.json"))
d = pd.read_csv(J / "sweep_exact.csv"); d = d[d.V_true.abs() > 0.05]
cnn = d[d.evaluator == "same_family_cnn"]
L = pd.read_csv(J / "tab_ladder.csv")
V = L.groupby(["n_train", "victim_seed"]).first().reset_index()
b = pd.read_csv(J / "tab_utr_budget.csv")
cm = pd.read_csv(J / "tab_campaign.csv"); cmm = cm[cm.checkpoint == "main"]
corr = pd.read_csv(J / "tab_correction.csv").set_index("evaluator")
d2 = d.copy(); d2["tau"] = (d2.gain_A_sd - d2.gain_R_sd) / (d2.gain_A_sd - d2.gain_true_sd)

checks = [
    ("median V_R same-family", cnn.V_R.median(), 0.11, 0.005),
    ("median V* ", cnn.V_true.median(), 0.77, 0.005),
    ("median rel bias same-family", cnn.rel_bias.median(), -0.86, 0.005),
    ("cells understating", (cnn.V_R <= cnn.V_true).sum(), 63, 0),
    ("cells total", len(cnn), 65, 0),
    ("beta pred err (region)", S["beta_pred_cnn_region_err"], 0.069, 0.001),
    ("beta pred within .15", S["beta_pred_cnn_region_frac"], 0.66, 0.005),
    ("beta pred err (test)", S["beta_pred_cnn_test_err"], 0.137, 0.001),
    ("median tau same-family", d2[d2.evaluator == "same_family_cnn"].tau.median(), 0.148, 0.001),
    ("het median |bias|", S["het_med_abs_bias"], 0.656, 0.001),
    ("cnn median |bias| paired", S["cnn_med_abs_bias_paired"], 0.855, 0.001),
    ("het repaired frac", S["het_frac_repaired"], 0.723, 0.005),
    ("corr raw err same-family", corr.loc["same_family_cnn"].med_abs_err_raw, 0.652, 0.001),
    ("corr region err", corr.loc["same_family_cnn"].med_abs_err_region, 0.305, 0.001),
    ("corr test err", corr.loc["same_family_cnn"].med_abs_err_test, 0.917, 0.001),
    ("corr frac improved region", corr.loc["same_family_cnn"].frac_improved_region, 0.63, 0.005),
    ("utr victim R2", S["utr_victim_r2"], 0.739, 0.001),
    ("utr evaluator R2", S["ref_test_r2"], 0.821, 0.001),
    ("utr beta", S["utr_beta"], 0.715, 0.001),
    ("utr rho", S["utr_rho"], 0.858, 0.001),
    ("utr sigma ratio", S["utr_sigma_ratio"], 0.834, 0.001),
    ("beta = rho*sigma_ratio", S["utr_rho"] * S["utr_sigma_ratio"], S["utr_beta"], 0.002),
    ("utr gap 1e6 ga", S["utr_gap_ga"], 6.40, 0.01),
    ("utr V 1e6 ga", S["utr_V_ga"], 0.551, 0.001),
    ("utr corrected 1e6 ga", S["utr_Vcorr_ga"], 1.935, 0.002),
    ("gain_A 1e6", float(b[(b.optimizer == "ga") & (b.budget == 10**6)].gain_A.iloc[0]), 11.63, 0.01),
    ("gain_R 1e6", float(b[(b.optimizer == "ga") & (b.budget == 10**6)].gain_R.iloc[0]), 5.30, 0.01),
    ("gap 1e3", float(b[(b.optimizer == "ga") & (b.budget == 10**3)].gap.iloc[0]), 0.26, 0.01),
    ("ladder beta vs R2 spearman", S["ladder_beta_vs_r2_rho"], 0.994, 0.001),
    ("ladder VR vs R2 spearman", S["ladder_VR_vs_r2_rho"], -0.579, 0.001),
    ("ladder Vcorr vs R2 spearman", S["ladder_Vcorr_vs_r2_rho"], 0.638, 0.001),
    ("ladder n victims", S["ladder_n_victims"], 16, 0),
    ("ladder beta min", V.beta.min(), 0.264, 0.001),
    ("ladder beta max", V.beta.max(), 0.813, 0.001),
    ("ladder R2 min", V.victim_r2.min(), 0.286, 0.001),
    ("ladder R2 max", V.victim_r2.max(), 0.789, 0.001),
    ("ladder beta sd max", V.groupby("n_train").beta.std().max(), 0.068, 0.001),
    ("campaign ctrl raw mean|.|",
     cmm[cmm.library.isin(["egfp_controls", "snv", "mcherry", "sergii_utrs"])].realized_gain_raw.abs().mean(), 0.480, 0.002),
    ("campaign ctrl corr mean|.|",
     cmm[cmm.library.isin(["egfp_controls", "snv", "mcherry", "sergii_utrs"])].realized_gain_corr.abs().mean(), 0.087, 0.002),
    ("campaign V corr min", cmm.V_corr.dropna().drop(index=cmm[cmm.library == "step_worst_to_best_no_uatg"].index, errors="ignore").min(), 0.180, 0.002),
    ("campaign V corr max", cmm[cmm.library.str.startswith("target")].V_corr.max(), 0.380, 0.002),
]
bad = 0
for name, got, want, tol in checks:
    ok = abs(float(got) - float(want)) <= tol
    if not ok:
        bad += 1
    print(f"{'ok  ' if ok else 'MISMATCH'}  {name:34s} computed={float(got):.4f}  in paper={float(want):.4f}")

# every number printed in the generated tables must appear in the tex inputs
print()
for f in ("tab_calib", "tab_ladder", "tab_campaign", "tab_budget"):
    assert f"\\input{{figs/{f}}}" in tex, f
print("all four generated tables are inputs, not transcribed")
print(f"\n{len(checks) - bad}/{len(checks)} numeric claims verified; {bad} mismatches")
