"""Step 57 - audit the revised manuscript. Every numeric claim in the text is
recomputed from the result files; MISMATCH marks one that must be corrected."""
import json, re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
J = ROOT / "results/jbhi"
tex = (ROOT / "paper/paper_tcbb.tex").read_text()
S = json.load(open(J / "summary_v2.json"))
d = pd.concat([pd.read_csv(J / "sweep_exact_v2.csv"), pd.read_csv(J / "sweep_extra.csv")],
              ignore_index=True)
d = d[d.V_true.abs() > 0.05]
cnn = d[d.evaluator == "same_family_cnn"]
E = pd.read_csv(J / "tab_exact_v2.csv").set_index("evaluator")
N = pd.read_csv(J / "tab_noise.csv"); lad = N[N.model.str.startswith("ladder")]
a = pd.read_csv(J / "tab_ladder_v2.csv")
b = pd.read_csv(J / "tab_utr_budget.csv")
C = pd.read_csv(J / "tab_campaign_v2.csv"); ev = C[C.checkpoint == "evolution_model"]
B = pd.read_csv(J / "tab_batch.csv").iloc[0]
P = json.load(open(J / "evolution_port.json"))
St = pd.read_csv(J / "tab_starts.csv").groupby("rung").mean(numeric_only=True)

checks = [
 ("retained configurations", len(cnn), 133, 0),
 ("evaluator-config measurements", len(d), 399, 0),
 ("tasks", d.task.nunique(), 10, 0),
 ("identity max error", max(S["identity_err_test"], S["identity_err_region"]), 7e-6, 1e-6),
 ("cnn median V_R", cnn.V_R.median(), 0.11, 0.005),
 ("reference median V*", cnn.V_true.median(), 0.79, 0.005),
 ("cnn median rel", cnn.rel_bias.median(), -0.85, 0.005),
 ("cnn frac under", (cnn.V_R <= cnn.V_true).mean(), 0.985, 0.002),
 ("cnn n under", (cnn.V_R <= cnn.V_true).sum(), 131, 0),
 ("cnn |H/D|", E.loc["same_family_cnn"].absH_over_D, 0.10, 0.005),
 ("het |H/D|", E.loc["heterogeneous"].absH_over_D, 0.39, 0.005),
 ("ridge |H/D|", E.loc["kmer_ridge"].absH_over_D, 0.54, 0.005),
 ("cnn ref R2", E.loc["same_family_cnn"].ref_r2, 0.75, 0.005),
 ("het ref R2", E.loc["heterogeneous"].ref_r2, 0.67, 0.005),
 ("ridge ref R2", E.loc["kmer_ridge"].ref_r2, 0.58, 0.005),
 ("ridge |rel|", E.loc["kmer_ridge"].abs_rel_bias, 0.55, 0.005),
 ("het repaired", S["het_repaired_n"], 85, 0),
 ("het absbias", S["het_absbias"], 0.675, 0.002),
 ("cnn absbias paired", S["cnn_absbias_paired"], 0.847, 0.002),
 ("beta_naive rho", S["beta_naive_rho"], 0.991, 0.002),
 ("beta_cross rho", S["beta_cross_rho"], 0.991, 0.002),
 ("beta rung1", a.naive.iloc[0], 0.289, 0.002),
 ("beta rung4", a.naive.iloc[-1], 0.770, 0.002),
 ("beta_cross rung1", a.cross.iloc[0], 0.238, 0.002),
 ("beta_cross rung4", a.cross.iloc[-1], 0.718, 0.002),
 ("shared cov drop pct", 100 * S["shared_cov_drop"], 5.5, 0.2),
 ("varA drop factor", S["varA_drop"], 3.2, 0.05),
 ("ladder R2 min", lad.victim_r2.min(), 0.286, 0.002),
 ("ladder R2 max", lad.victim_r2.max(), 0.789, 0.002),
 ("n ladder models", len(lad), 20, 0),
 ("start frac lo", St.frac_start_in_train.iloc[0], 0.09, 0.005),
 ("start frac hi", St.frac_start_in_train.iloc[-1], 1.00, 0.005),
 ("start measured", St.measured_P0.iloc[0], 7.967, 0.002),
 ("victim P0 lo", St.victim_P0.iloc[0], 6.49, 0.01),
 ("victim P0 hi", St.victim_P0.iloc[-1], 7.30, 0.01),
 ("evaluator P0", St.evaluator_P0.iloc[0], 7.292, 0.002),
 ("gap 1e3 ga", float(b[(b.optimizer=="ga")&(b.budget==10**3)].gap.iloc[0]), 0.26, 0.005),
 ("gap 1e6 ga", float(b[(b.optimizer=="ga")&(b.budget==10**6)].gap.iloc[0]), 6.40, 0.005),
 ("gain_A 1e6", float(b[(b.optimizer=="ga")&(b.budget==10**6)].gain_A.iloc[0]), 11.63, 0.01),
 ("gain_R 1e6", float(b[(b.optimizer=="ga")&(b.budget==10**6)].gain_R.iloc[0]), 5.30, 0.01),
 ("V_R 1e6 ga", float(b[(b.optimizer=="ga")&(b.budget==10**6)].V_R.iloc[0]), 0.551, 0.002),
 ("batch offset", B.offset, -0.494, 0.002),
 ("batch slope", B.slope, 0.943, 0.002),
 ("batch rmse affine", B.rmse_affine, 0.648, 0.002),
 ("batch rmse offset", B.rmse_offset, 0.655, 0.002),
 ("matched molecules", B.n_matched, 4152, 0),
 ("port corr evolution", P["evolution_model"]["corr_verification"], 0.935, 0.002),
 ("port corr retrained", P["retrained_evolution_model"]["corr_verification"], 0.923, 0.002),
 ("port R2 verification", P["evolution_model"]["r2_verification"], 0.874, 0.002),
 ("campaign optimism t9", float(ev[ev.target==9].optimism.mean()), 1.44, 0.01),
 ("campaign optimism t20", float(ev[ev.target==20].optimism.mean()), 1.67, 0.01),
 ("campaign optimism t7", float(ev[ev.target==7].optimism.mean()), 0.01, 0.01),
 ("campaign max optimism", float(ev.optimism.max()), 2.39, 0.01),
 ("campaign in-range max", float(ev[(ev.target>=5)&(ev.target<=8)].groupby('target').optimism.mean().max()), 0.23, 0.01),
 ("ctrl perfect max err", __import__("json").load(open(J/"summary_v2.json"))["ctrl_perfect_max"], 0.0, 1e-12),
 ("ctrl constant abserr", json.load(open(J/"summary_v2.json"))["ctrl_constant_abserr"], 0.225, 0.002),
 ("synth slope", json.load(open(J/"summary_v2.json"))["synth_slope"], -0.955, 0.002),
 ("synth beta err", json.load(open(J/"summary_v2.json"))["synth_beta_err"], 0.057, 0.002),
 ("audit rmse m=5 (printed)", float(pd.read_csv(J/"tab_audit_full.csv").set_index("m").loc[5,"unif"]), 0.066, 0.0005),
 ("audit rmse m=50", json.load(open(J/"summary_v2.json"))["audit_rmse_m50"], 0.021, 0.002),
 ("audit bias max", json.load(open(J/"summary_v2.json"))["audit_bias_max"], 0.0, 0.0005),
 ("audit plain", json.load(open(J/"summary_v2.json"))["audit_plain"], 0.640, 0.002),
 ("audit slope", json.load(open(J/"summary_v2.json"))["audit_slope"], 1.485, 0.002),
 ("overlap tf max", json.load(open(J/"summary_v2.json"))["overlap_tf_max"], 0.83, 0.006),
 ("overlap nk max", json.load(open(J/"summary_v2.json"))["overlap_nk_max"], 0.13, 0.005),
 ("overlap tf meanA", json.load(open(J/"summary_v2.json"))["overlap_tf_meanA"], 0.34, 0.006),
 ("overlap tf meanR", json.load(open(J/"summary_v2.json"))["overlap_tf_meanR"], 0.50, 0.006),
 ("overlap nk meanA", json.load(open(J/"summary_v2.json"))["overlap_nk_meanA"], 0.10, 0.006),
 ("overlap nk meanR", json.load(open(J/"summary_v2.json"))["overlap_nk_meanR"], 0.0, 0.0005),
 ("overlap tasks", json.load(open(J/"summary_v2.json"))["overlap_tasks"], 10, 0),
 ("cnn nk relbias", json.load(open(J/"summary_v2.json"))["cnn_nk_relbias"], -0.91, 0.006),
 ("cnn tf relbias", json.load(open(J/"summary_v2.json"))["cnn_tf_relbias"], -0.82, 0.006),
 ("cnn nk n", json.load(open(J/"summary_v2.json"))["cnn_nk_n"], 32, 0),
 ("cnn tf n", json.load(open(J/"summary_v2.json"))["cnn_tf_n"], 101, 0),
 ("cnn nk absH_D", json.load(open(J/"summary_v2.json"))["cnn_nk_absH_D"], 0.165, 0.002),
 ("cnn tf absH_D", json.load(open(J/"summary_v2.json"))["cnn_tf_absH_D"], 0.083, 0.002),
 ("audit unif m=5 full", json.load(open(J/"summary_v2.json"))["audit_strat_m5"], 0.040, 0.002),
 ("audit coverage lo", json.load(open(J/"summary_v2.json"))["audit_cov_lo"], 0.930, 0.002),
 ("audit coverage hi", json.load(open(J/"summary_v2.json"))["audit_cov_hi"], 0.940, 0.002),
 ("audit noise .25 m5", json.load(open(J/"summary_v2.json"))["audit_noise25_m5"], 0.145, 0.002),
 ("audit noise .50 m5", json.load(open(J/"summary_v2.json"))["audit_noise50_m5"], 0.280, 0.002),
 ("mcherry beta lo", json.load(open(J/"summary_v2.json"))["mc_beta_lo"], 0.589, 0.002),
 ("mcherry beta hi", json.load(open(J/"summary_v2.json"))["mc_beta_hi"], 0.874, 0.002),
 ("mcherry R2 lo", json.load(open(J/"summary_v2.json"))["mc_r2_lo"], 0.172, 0.002),
 ("mcherry R2 hi", json.load(open(J/"summary_v2.json"))["mc_r2_hi"], 0.482, 0.002),
 ("mcherry rho", json.load(open(J/"summary_v2.json"))["mc_rho"], 1.000, 0.002),
 ("mcherry cov drop pct", 100*json.load(open(J/"summary_v2.json"))["mc_cov_drop"], 5.6, 0.1),
 ("mcherry var drop", json.load(open(J/"summary_v2.json"))["mc_var_drop"], 1.6, 0.05),
 ("mcherry n models", json.load(open(J/"summary_v2.json"))["mc_n_models"], 6, 0),
 ("cleanroom max diff", json.load(open(J/"summary_v2.json"))["cleanroom_maxdiff"], 0.057, 0.002),
 ("cleanroom high diff", json.load(open(J/"summary_v2.json"))["cleanroom_highdiff"], 0.008, 0.002),
]
bad = 0
for name, got, want, tol in checks:
    ok = abs(float(got) - float(want)) <= tol
    bad += (not ok)
    print(f"{'ok  ' if ok else 'MISMATCH'}  {name:30s} computed={float(got):.5g}  paper={float(want):.5g}")
for f in ("tab_calib", "tab_ladder", "tab_campaign", "tab_budget", "tab_audit", "tab_controls", "tab_mcherry"):
    assert f"\\input{{figs/{f}}}" in tex, f
assert "---" not in tex, "em dash present"
print(f"\n{len(checks)-bad}/{len(checks)} verified; {bad} mismatches")
