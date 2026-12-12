"""Step 55 - consolidate every number the revised manuscript reports."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
J = ROOT / "results/jbhi"
S = {}
rng = np.random.default_rng(0)

d = pd.concat([pd.read_csv(J / "sweep_exact_v2.csv"),
               pd.read_csv(J / "sweep_extra.csv")], ignore_index=True)
S["cells_all"] = int(len(d) // 3)
d = d[d.V_true.abs() > 0.05].copy()
S["cells_kept"] = int(len(d) // 3)
S["tasks"] = int(d.task.nunique())
S["splits"] = int(d.split_seed.nunique())

# exact decomposition check
for src in ("test", "region"):
    err = (d.V_R - ((1 - d["beta_" + src]) * d.V_true - d["H_" + src + "_over_GA"])).abs()
    S[f"identity_err_{src}"] = float(err.max())

rows = []
for k, g in d.groupby("evaluator"):
    rows.append(dict(evaluator=k, n=len(g), ref_r2=g.ref_r2.median(),
                     V_R=g.V_R.median(), V_true=g.V_true.median(),
                     rel_bias=g.rel_bias.median(), abs_rel_bias=g.rel_bias.abs().median(),
                     frac_under=float((g.V_R <= g.V_true).mean()),
                     beta_test=g.beta_test.median(), beta_region=g.beta_region.median(),
                     absH_over_D=g.H_region_over_D.abs().median(),
                     absH_over_GA=g.H_region_over_GA.abs().median()))
E = pd.DataFrame(rows)
E.to_csv(J / "tab_exact_v2.csv", index=False)
print(E.round(3).to_string(index=False))

cnn = d[d.evaluator == "same_family_cnn"]
for k in ("V_R", "V_true", "rel_bias"):
    S["cnn_" + k] = round(float(cnn[k].median()), 3)
S["cnn_frac_under"] = round(float((cnn.V_R <= cnn.V_true).mean()), 3)
S["cnn_n_under"] = int((cnn.V_R <= cnn.V_true).sum())
S["cnn_absH_D"] = round(float(cnn.H_region_over_D.abs().median()), 3)

# family breakdown of the same-family evaluator, measured vs synthetic objectives
_fam = cnn.assign(fam=np.where(cnn.task.str.startswith("NK"), "nk", "tf"))
for _k, _g in _fam.groupby("fam"):
    S[f"cnn_{_k}_n"] = int(len(_g))
    S[f"cnn_{_k}_relbias"] = round(float(_g.rel_bias.median()), 3)
    S[f"cnn_{_k}_absH_D"] = round(float(_g.H_region_over_D.abs().median()), 3)

# clustered bootstrap over task x split, respecting dependence within a cluster
piv = d.pivot_table(index=["task", "split_seed", "optimizer", "budget"],
                    columns="evaluator", values="rel_bias").dropna().reset_index()
piv["cluster"] = piv.task + "|" + piv.split_seed.astype(str)
cl = piv.cluster.unique()
def clustered(fn, B=4000):
    out = []
    for _ in range(B):
        pick = rng.choice(cl, len(cl), replace=True)
        sub = pd.concat([piv[piv.cluster == c] for c in pick])
        out.append(fn(sub))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))
S["het_repaired_n"] = int((piv.heterogeneous.abs() < piv.same_family_cnn.abs()).sum())
S["het_repaired_tot"] = int(len(piv))
lo, hi = clustered(lambda s: float((s.heterogeneous.abs() < s.same_family_cnn.abs()).mean()))
S["het_repaired_ci"] = [round(lo, 3), round(hi, 3)]
lo, hi = clustered(lambda s: float(s.same_family_cnn.abs().median() - s.heterogeneous.abs().median()))
S["het_margin_ci"] = [round(lo, 3), round(hi, 3)]
S["het_absbias"] = round(float(piv.heterogeneous.abs().median()), 3)
S["cnn_absbias_paired"] = round(float(piv.same_family_cnn.abs().median()), 3)

# budget series. Regenerated when the fitted models and splits are present;
# otherwise the recorded table in results/jbhi is used, so the analysis path
# runs without the raw data.
PROC = ROOT / "data/processed"
_have_raw = (PROC / "sample_splits_v2.parquet").exists() and (PROC / "models_v2/A.pt").exists()
if not _have_raw:
    print("raw splits or checkpoints absent; using recorded results/jbhi/tab_utr_budget.csv")
    S["utr_beta_single"] = round(float(pd.read_csv(J / "tab_utr_budget.csv").beta.iloc[0]), 3)
else:
  import sys as _sys, torch
  _sys.path.insert(0, str(ROOT / "code"))
  from models import load_checkpoint, predict          # noqa: E402
  torch.set_num_threads(4)
  rs = pd.read_csv(ROOT / "results/v2_restarts.csv")
  bud = rs.groupby(["optimizer", "budget"]).agg(
      n=("phantom_gap", "size"), gap=("phantom_gap", "median"),
      gap_lo=("phantom_gap", lambda x: x.quantile(.25)),
      gap_hi=("phantom_gap", lambda x: x.quantile(.75)),
      gain_A=("gain_A", "median"), gain_R=("gain_R", "median"),
      V_R=("V_R", "median"), n_unique=("n_unique", "median")).reset_index()
  sp = pd.read_parquet(PROC / "sample_splits_v2.parquet")
  te = sp[sp.split == "test"]
  te_seq, te_y = list(te.sequence), te.mrl.to_numpy()
  _refs = [load_checkpoint(PROC / f"models_v2/R{i}.pt") for i in range(3)]
  _eR = np.mean([predict(m, mu, sd, te_seq) for m, mu, sd in _refs], axis=0) - te_y
  _A = load_checkpoint(PROC / "models_v2/A.pt")
  _eA = predict(*_A, te_seq) - te_y
  _bA = float(np.mean((_eA - _eA.mean()) * (_eR - _eR.mean())) / np.var(_eA))
  bud["beta"] = _bA
  bud["V_corrected"] = bud.V_R / (1 - _bA)
  bud.to_csv(J / "tab_utr_budget.csv", index=False)
  S["utr_beta_single"] = round(_bA, 3)

# noise check
N = pd.read_csv(J / "tab_noise.csv")
lad = N[N.model.str.startswith("ladder")].copy()
S["beta_naive_rho"] = round(float(spearmanr(lad.victim_r2, lad.beta_naive).statistic), 3)
S["beta_cross_rho"] = round(float(spearmanr(lad.victim_r2, lad.beta_cross).statistic), 3)
agg = lad.groupby("n_train").agg(R2=("victim_r2", "mean"), naive=("beta_naive", "mean"),
                                 cross=("beta_cross", "mean"), shared=("shared_cov", "mean"),
                                 varA=("victim_err_var", "mean"), n=("beta_naive", "size")).reset_index()
agg.to_csv(J / "tab_ladder_v2.csv", index=False)
print(); print(agg.round(4).to_string(index=False))
S["shared_cov_drop"] = round(float(1 - agg.shared.iloc[-1] / agg.shared.iloc[0]), 3)
S["varA_drop"] = round(float(agg.varA.iloc[0] / agg.varA.iloc[-1]), 2)
S["beta_cross_lo"], S["beta_cross_hi"] = round(float(agg.cross.iloc[0]), 3), round(float(agg.cross.iloc[-1]), 3)
S["main_beta_naive"] = round(float(N[N.model == "main victim A"].beta_naive.iloc[0]), 3)
S["main_beta_cross"] = round(float(N[N.model == "main victim A"].beta_cross.iloc[0]), 3)

# starting pool audit
St = pd.read_csv(J / "tab_starts.csv")
sa = St.groupby("rung").agg(frac=("frac_start_in_train", "mean"), meas=("measured_P0", "mean"),
                            vic=("victim_P0", "mean"), ev=("evaluator_P0", "mean")).reset_index()
sa.to_csv(J / "tab_starts_summary.csv", index=False)
S["start_frac_lo"], S["start_frac_hi"] = round(float(sa.frac.iloc[0]), 3), round(float(sa.frac.iloc[-1]), 3)
S["start_measured"] = round(float(sa.meas.iloc[0]), 3)

# campaign
C = pd.read_csv(J / "tab_campaign_v2.csv")
B = pd.read_csv(J / "tab_batch.csv").iloc[0]
S["batch_offset"] = round(float(B.offset), 3)
S["batch_ci"] = [round(float(B.offset_lo), 3), round(float(B.offset_hi), 3)]
S["batch_slope"] = round(float(B.slope), 3)
S["batch_rmse_affine"] = round(float(B.rmse_affine), 3)
S["batch_rmse_offset"] = round(float(B.rmse_offset), 3)
S["batch_n"] = int(B.n_matched)
ev = C[C.checkpoint == "evolution_model"]
inr = ev[ev.target <= 8]; out = ev[ev.target >= 9]
S["camp_optimism_in"] = round(float(inr.optimism.median()), 3)
S["camp_optimism_out"] = round(float(out.optimism.median()), 3)
S["camp_in_range"] = [round(float(inr.optimism.min()), 2), round(float(inr.optimism.max()), 2)]
S["camp_out_range"] = [round(float(out.optimism.min()), 2), round(float(out.optimism.max()), 2)]
P = json.load(open(J / "evolution_port.json"))
S["port_corr"] = [round(P["evolution_model"]["corr_verification"], 3),
                  round(P["retrained_evolution_model"]["corr_verification"], 3)]

# controls, overlap and the measurement audit
import scipy.stats as _st
ct = pd.read_csv(J / "sweep_controls.csv")
sy = ct[ct.evaluator.str.startswith("synthetic")].dropna(subset=["rel_bias"])
g = sy.groupby("beta_set").agg(beta_measured=("beta_measured", "median"),
                               rel_bias=("rel_bias", "median")).reset_index()
g.to_csv(J / "tab_controls.csv", index=False)
sl, ic = np.polyfit(sy.beta_set, sy.rel_bias, 1)
S["synth_slope"] = round(float(sl), 3)
S["synth_intercept"] = round(float(ic), 3)
S["synth_beta_err"] = round(float((sy.beta_measured - sy.beta_set).abs().median()), 3)
for nm, key in (("perfect (R=f)", "perfect"), ("shared (R=A)", "shared"), ("constant", "constant")):
    gg = ct[ct.evaluator == nm]
    S[f"ctrl_{key}_VR"] = round(float(gg.V_R.median()), 3)
    S[f"ctrl_{key}_abserr"] = round(float((gg.V_R - gg.V_true).abs().median()), 3)
S["ctrl_perfect_max"] = float((ct[ct.evaluator == "perfect (R=f)"].V_R
                               - ct[ct.evaluator == "perfect (R=f)"].V_true).abs().max())

_ovf = J / "sweep_overlap_all.csv"
ov = pd.read_csv(_ovf if _ovf.exists() else J / "sweep_overlap.csv")
ovg = ov.groupby("task")[["frac_in_trainA", "frac_in_trainR", "frac_in_test", "n_distinct"]].mean().reset_index()
ovg.to_csv(J / "tab_overlap.csv", index=False)
S["overlap_tf_max"] = round(float(ovg[ovg.task.str.startswith("TFBind")][["frac_in_trainA", "frac_in_trainR"]].max().max()), 3)
S["overlap_nk_max"] = round(float(ovg[ovg.task.str.startswith("NK")][["frac_in_trainA", "frac_in_trainR"]].max().max()), 3)
S["overlap_tasks"] = int(ovg.task.nunique())
for _pre, _k in (("TFBind", "tf"), ("NK", "nk")):
    _sub = ovg[ovg.task.str.startswith(_pre)]
    S[f"overlap_{_k}_meanA"] = round(float(_sub.frac_in_trainA.mean()), 3)
    S[f"overlap_{_k}_meanR"] = round(float(_sub.frac_in_trainR.mean()), 3)

au = pd.read_csv(J / "sweep_audit.csv")
ag = au.groupby("m").agg(audit_rmse=("audit_rmse", "median"), audit_bias=("audit_bias", "median"),
                         plain=("plain_err", "median"), slope=("slope_err", "median"),
                         n=("audit_rmse", "size")).reset_index()
ag.to_csv(J / "tab_audit.csv", index=False)
S["audit_rmse_m5"] = round(float(ag[ag.m == 5].audit_rmse.iloc[0]), 3)
S["audit_rmse_m50"] = round(float(ag[ag.m == 50].audit_rmse.iloc[0]), 3)
S["audit_bias_max"] = round(float(ag.audit_bias.abs().max()), 4)
S["audit_plain"] = round(float(ag.plain.iloc[0]), 3)
S["audit_slope"] = round(float(ag.slope.iloc[0]), 3)

# full audit treatment
af = pd.read_csv(J / "sweep_audit_full.csv")
z = af[af.noise == 0]
ag2 = z.groupby("m").agg(bias=("unif_bias", "median"), unif=("unif_rmse", "median"),
                         strat=("strat_rmse", "median"), cover=("coverage", "median")).reset_index()
ag2.to_csv(J / "tab_audit_full.csv", index=False)
S["audit_cov_lo"] = round(float(ag2.cover.min()), 3)
S["audit_cov_hi"] = round(float(ag2.cover.max()), 3)
S["audit_strat_m5"] = round(float(ag2[ag2.m == 5].strat.iloc[0]), 3)
nz = af.pivot_table(index="m", columns="noise", values="unif_rmse", aggfunc="median")
nz.to_csv(J / "tab_audit_noise.csv")
S["audit_noise25_m5"] = round(float(nz.loc[5, 0.25]), 3)
S["audit_noise50_m5"] = round(float(nz.loc[5, 0.50]), 3)
ab = pd.read_csv(J / "sweep_audit_batch.csv")
ab["err"] = (ab.gain_hat - ab.gain_true).abs()
gb = ab.groupby("delta").err.median()
S["audit_batch_identical"] = bool(abs(gb.iloc[0] - gb.iloc[-1]) < 1e-9)

# second reporter library
mc = pd.read_csv(J / "tab_mcherry_ladder.csv")
mcg = mc.groupby("rung").agg(R2=("victim_r2", "mean"), beta=("beta", "mean"),
                             cross=("beta_cross", "mean"), cov=("shared_cov", "mean"),
                             var=("victim_err_var", "mean"), n=("beta", "size")).reset_index()
mcg.to_csv(J / "tab_mcherry.csv", index=False)
S["mc_beta_lo"], S["mc_beta_hi"] = round(float(mcg.beta.iloc[0]), 3), round(float(mcg.beta.iloc[-1]), 3)
S["mc_r2_lo"], S["mc_r2_hi"] = round(float(mcg.R2.iloc[0]), 3), round(float(mcg.R2.iloc[-1]), 3)
S["mc_rho"] = round(float(spearmanr(mc.victim_r2, mc.beta).statistic), 3)
S["mc_cov_drop"] = round(float(1 - mcg["cov"].iloc[-1] / mcg["cov"].iloc[0]), 3)
S["mc_var_drop"] = round(float(mcg["var"].iloc[0] / mcg["var"].iloc[-1]), 2)
S["mc_n_models"] = int(len(mc))

# clean-room check of the campaign
cr = pd.read_csv(J / "tab_campaign_cleanroom.csv").groupby("target").optimism.mean()
rf = pd.read_csv(J / "tab_campaign_v2.csv")
rf = rf[rf.checkpoint == "evolution_model"].groupby("target").optimism.mean()
S["cleanroom_maxdiff"] = round(float((cr - rf).abs().max()), 3)
S["cleanroom_highdiff"] = round(float((cr - rf).abs().loc[[9.0, 20.0]].max()), 3)

json.dump(S, open(J / "summary_v2.json", "w"), indent=1)
print(); print(json.dumps(S, indent=1))
