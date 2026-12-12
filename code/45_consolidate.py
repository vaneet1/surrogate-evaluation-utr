"""Step 45 - consolidate every number the JBHI manuscript reports.

Writes to results/jbhi/:
  tab_exact_calib.csv    protocol bias by evaluator family on exact landscapes
  tab_beta_pred.csv      accuracy of the beta prediction of the bias
  tab_ladder.csv         oracle-quality ladder: R2, beta, V_R, corrected V, per victim
  tab_utr_budget.csv     phantom gap and V against budget on the translation assay
  tab_campaign.csv       published campaign, raw and batch-corrected
  summary.json           scalars quoted in the text
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from models import load_checkpoint, predict          # noqa: E402

RES, OUT = ROOT / "results", ROOT / "results/jbhi"
PROC = ROOT / "data/processed"
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)
S = {}


def beta_rho(eA, eR):
    vA = float(np.var(eA))
    cov = float(np.mean((eA - eA.mean()) * (eR - eR.mean())))
    sA, sR = np.sqrt(vA), float(np.std(eR))
    return cov / vA, cov / (sA * sR), sR / sA


# ---------- 1. exact landscapes ----------
d = pd.read_csv(OUT / "sweep_exact.csv")
d = d[d.V_true.abs() > 0.05].copy()
d["abs_err_V"] = (d.V_R - d.V_true).abs()
rows = []
for k, g in d.groupby("evaluator"):
    gg = g.dropna(subset=["rel_bias"])
    rows.append(dict(evaluator=k, n=len(gg),
                     ref_r2=g.ref_r2.median(),
                     med_V_R=g.V_R.median(), med_V_true=g.V_true.median(),
                     med_rel_bias=gg.rel_bias.median(),
                     med_abs_rel_bias=gg.rel_bias.abs().median(),
                     frac_understate=float((gg.rel_bias < 0).mean()),
                     med_abs_err_V=g.abs_err_V.median(),
                     med_beta_test=g.beta_test.median(),
                     med_beta_region=g.beta_region.median()))
pd.DataFrame(rows).to_csv(OUT / "tab_exact_calib.csv", index=False)
S["exact_n_cells"] = int(len(d) // 3)
S["exact_n_tasks"] = int(d.task.nunique())
cnn = d[d.evaluator == "same_family_cnn"].dropna(subset=["rel_bias"])
S["cnn_med_rel_bias"] = round(float(cnn.rel_bias.median()), 3)
S["cnn_frac_understate"] = round(float((cnn.rel_bias < 0).mean()), 3)
S["cnn_n"] = int(len(cnn))

# beta prediction accuracy, same-family evaluator
pred_rows = []
for k, g in d.dropna(subset=["rel_bias"]).groupby("evaluator"):
    for nm, col in (("held-out slice", "beta_test"), ("search region", "beta_region")):
        gg = g.dropna(subset=[col])
        err = (gg.rel_bias - (-gg[col])).abs()
        pred_rows.append(dict(evaluator=k, beta_source=nm, n=len(gg),
                              med_abs_err=err.median(),
                              frac_within_015=float((err <= 0.15).mean())))
pd.DataFrame(pred_rows).to_csv(OUT / "tab_beta_pred.csv", index=False)
pr = pd.DataFrame(pred_rows)
m = pr[(pr.evaluator == "same_family_cnn") & (pr.beta_source == "search region")].iloc[0]
S["beta_pred_cnn_region_err"] = round(float(m.med_abs_err), 3)
S["beta_pred_cnn_region_frac"] = round(float(m.frac_within_015), 3)
m = pr[(pr.evaluator == "same_family_cnn") & (pr.beta_source == "held-out slice")].iloc[0]
S["beta_pred_cnn_test_err"] = round(float(m.med_abs_err), 3)

# heterogeneous repair
piv = d.pivot_table(index=["task", "split_seed", "optimizer", "budget"],
                    columns="evaluator", values="rel_bias")
piv = piv.dropna(subset=["same_family_cnn", "heterogeneous"])
rep = (piv.heterogeneous.abs() < piv.same_family_cnn.abs())
S["het_cells"] = int(len(piv))
S["het_frac_repaired"] = round(float(rep.mean()), 3)
S["het_med_abs_bias"] = round(float(piv.heterogeneous.abs().median()), 3)
S["cnn_med_abs_bias_paired"] = round(float(piv.same_family_cnn.abs().median()), 3)

# does a lower-R2 evaluator repair more?
h = d[d.evaluator == "heterogeneous"].set_index(["task", "split_seed", "optimizer", "budget"])
marg = (piv.same_family_cnn.abs() - piv.heterogeneous.abs()).rename("margin")
j = marg.to_frame().join(h[["ref_r2", "beta_test"]]).dropna()
from scipy.stats import pearsonr                                     # noqa: E402
r, p = pearsonr(j.margin, j.ref_r2)
S["margin_vs_refR2_r"], S["margin_vs_refR2_p"] = round(float(r), 3), float(f"{p:.2g}")
r, p = pearsonr(j.margin, j.beta_test)
S["margin_vs_beta_r"], S["margin_vs_beta_p"] = round(float(r), 3), float(f"{p:.2g}")

# ---------- 2. oracle-quality ladder on the translation assay ----------
sp = pd.read_parquet(PROC / "sample_splits_v2.parquet")
te = sp[sp.split == "test"]
te_seq, te_y = list(te.sequence), te.mrl.to_numpy()
refs = [load_checkpoint(PROC / f"models_v2/R{i}.pt") for i in range(3)]


def ref_pred(seqs):
    return np.mean([predict(m, mu, sd, seqs) for m, mu, sd in refs], axis=0)


eR_test = ref_pred(te_seq) - te_y
S["ref_test_r2"] = round(float(1 - np.sum(eR_test ** 2) / np.sum((te_y - te_y.mean()) ** 2)), 3)

lad = pd.read_csv(RES / "v2_ladder_ms.csv")
LAD, LMS = PROC / "ladder", PROC / "ladder_ms"
ck = {(5000, 0): LAD / "victim_5000.pt", (20000, 0): LAD / "victim_20000.pt",
      (50000, 0): LAD / "victim_50000.pt", (85704, 0): LAD / "victim_full.pt"}
for n in (5000, 20000, 50000, 85704):
    for sd_ in (1, 2, 3, 4):
        ck[(n, sd_)] = LMS / f"victim_{n}_s{sd_}.pt"
rows = []
for (rung, seed), g in lad[lad.budget == 10 ** 6].groupby(["rung", "victim_seed"]):
    f = ck.get((int(rung), int(seed)))
    if f is None or not f.exists():
        continue
    m, mu, sd = load_checkpoint(f)
    eA = predict(m, mu, sd, te_seq) - te_y
    b, rho, sratio = beta_rho(eA, eR_test)
    r2 = 1 - np.sum(eA ** 2) / np.sum((te_y - te_y.mean()) ** 2)
    for opt, gg in g.groupby("optimizer"):
        V = float(gg.V_R.median())
        rows.append(dict(rung=int(rung), victim_seed=int(seed), n_train=int(rung),
                         victim_r2=float(r2), beta=b, rho=rho, sigma_ratio=sratio,
                         optimizer=opt, V_R=V, V_corrected=V / (1 - b),
                         phantom_gap=float(gg.phantom_gap.median()),
                         n_restarts=len(gg)))
    print(f"rung {rung} seed {seed}: R2={r2:.3f} beta={b:.3f}", flush=True)
L = pd.DataFrame(rows)
L.to_csv(OUT / "tab_ladder.csv", index=False)
if len(L):
    agg = L.groupby("n_train").agg(r2=("victim_r2", "mean"), beta=("beta", "mean"),
                                   V_R=("V_R", "median"), V_corr=("V_corrected", "median"),
                                   n=("V_R", "size"))
    print(agg.round(3).to_string())
    from scipy.stats import spearmanr                                # noqa: E402
    S["ladder_beta_vs_r2_rho"] = round(float(spearmanr(L.victim_r2, L.beta).statistic), 3)
    S["ladder_VR_vs_r2_rho"] = round(float(spearmanr(L.victim_r2, L.V_R).statistic), 3)
    S["ladder_Vcorr_vs_r2_rho"] = round(float(spearmanr(L.victim_r2, L.V_corrected).statistic), 3)
    S["ladder_n_victims"] = int(L[["rung", "victim_seed"]].drop_duplicates().shape[0])

# ---------- 3. budget curve on the translation assay ----------
rs = pd.read_csv(RES / "v2_restarts.csv")
bud = rs.groupby(["optimizer", "budget"]).agg(
    n=("phantom_gap", "size"), gap=("phantom_gap", "median"),
    gap_lo=("phantom_gap", lambda s: s.quantile(.25)),
    gap_hi=("phantom_gap", lambda s: s.quantile(.75)),
    gain_A=("gain_A", "median"), gain_R=("gain_R", "median"),
    V_R=("V_R", "median"), n_unique=("n_unique", "median")).reset_index()
A_m, A_mu, A_sd = load_checkpoint(PROC / "models_v2/A.pt")
eA = predict(A_m, A_mu, A_sd, te_seq) - te_y
bA, rhoA, srA = beta_rho(eA, eR_test)
bud["beta"] = bA
bud["V_corrected"] = bud.V_R / (1 - bA)
bud.to_csv(OUT / "tab_utr_budget.csv", index=False)
S["utr_victim_r2"] = round(float(1 - np.sum(eA ** 2) / np.sum((te_y - te_y.mean()) ** 2)), 3)
S["utr_beta"] = round(float(bA), 3)
S["utr_rho"] = round(float(rhoA), 3)
S["utr_sigma_ratio"] = round(float(srA), 3)
e = bud[(bud.budget == 10 ** 6)]
S["utr_gap_ga"] = round(float(e[e.optimizer == "ga"].gap.iloc[0]), 2)
S["utr_gap_hc"] = round(float(e[e.optimizer == "hillclimb"].gap.iloc[0]), 2)
S["utr_V_ga"] = round(float(e[e.optimizer == "ga"].V_R.iloc[0]), 3)
S["utr_Vcorr_ga"] = round(float(e[e.optimizer == "ga"].V_corrected.iloc[0]), 3)

# ---------- 4. campaign ----------
c = pd.read_csv(RES / "campaign_v_corrected.csv")
c.to_csv(OUT / "tab_campaign.csv", index=False)
S["campaign_cols"] = list(c.columns)

json.dump(S, open(OUT / "summary.json", "w"), indent=1)
print(json.dumps(S, indent=1))
