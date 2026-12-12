"""41b_utr_beta.py

Does the beta correction close the UTR judge disagreement?

On the translation assay there is no ground truth, and the two evaluators
disagree: the CNN ensemble reads V_R ~ 0.55 at budget 1e6 while the
kmerlin judge reads V_het > 2 (script 41). The shared-error analysis
(script 43) says a same-family evaluator's relative bias is predicted by
beta = Cov(e_A, e_R) / Var(e_A) on held-out data, with no ground truth.
If that estimator is right on UTR, the corrected estimate
Vhat = V_R / (1 - beta) should move from the CNN reading toward the
kmerlin judge's independent reading.

This script:
  1. Loads victim A, the CNN reference ensemble (R0-R2) and the kmerlin
     judge (HET, script 41) and computes errors on the frozen test slice.
  2. Reports beta_R (CNN vs A), beta_H (kmerlin vs A), correlations and
     R2 values.
  3. Reads the script-27 restart table, computes V_R per restart, and
     the corrected Vhat = V_R / (1 - beta_R) at every budget.
  4. Reads script 41's utr_hetref.csv and pairs, per regime / optimizer /
     budget, the raw V_R, the corrected Vhat, and the direct V_het.
     Headline comparison at 1e6: |Vhat - V_het| vs |V_R - V_het|.
  5. If a ladder victim checkpoint is found (script 35), repeats the
     beta computation for it and corrects the ladder V_R values.

Writes results/utr_beta.csv. Prints DONE at the end.
"""

import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from models import load_checkpoint, predict  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
RES = os.path.join(ROOT, "results")


def beta_of(e_victim, e_eval):
    return float(np.cov(e_victim, e_eval)[0, 1] / np.var(e_victim))


def r2_of(y, p):
    ss = np.sum((y - p) ** 2)
    st = np.sum((y - y.mean()) ** 2)
    return float(1 - ss / st)


def load_pred(path, seqs):
    model, mu, sd = load_checkpoint(path)
    return predict(model, mu, sd, seqs)


def main():
    splits = pd.read_parquet(os.path.join(PROC, "sample_splits_v2.parquet"))
    test = splits[splits["split"] == "test"].reset_index(drop=True)
    seqs, y = test["sequence"].tolist(), test["mrl"].to_numpy(dtype=float)
    print(f"test slice: {len(test)} sequences")

    mv2 = os.path.join(PROC, "models_v2")
    pA = load_pred(os.path.join(mv2, "A.pt"), seqs)
    pR = np.mean([load_pred(os.path.join(mv2, f"R{i}.pt"), seqs) for i in range(3)], axis=0)
    pH = load_pred(os.path.join(mv2, "HET.pt"), seqs)
    eA, eR, eH = pA - y, pR - y, pH - y

    beta_R = beta_of(eA, eR)
    beta_H = beta_of(eA, eH)
    print(f"victim A:      test R2 = {r2_of(y, pA):.3f}")
    print(f"CNN ensemble:  test R2 = {r2_of(y, pR):.3f}   beta_R = {beta_R:.3f} "
          f"(rho = {np.corrcoef(eA, eR)[0, 1]:.3f}, sigma_R/sigma_A = {eR.std() / eA.std():.3f})")
    print(f"kmerlin judge: test R2 = {r2_of(y, pH):.3f}   beta_H = {beta_H:.3f} "
          f"(rho = {np.corrcoef(eA, eH)[0, 1]:.3f}, sigma_H/sigma_A = {eH.std() / eA.std():.3f})")
    if beta_R >= 1:
        print("WARNING: beta_R >= 1, the correction V_R/(1-beta_R) is not usable for victim A.")

    rows = []

    # --- script 27 restarts, victim A ---
    rst = pd.read_csv(os.path.join(RES, "v2_restarts.csv"))
    rst = rst[rst["gain_A"] >= 0.5].copy()
    rst["V_R"] = 1 - rst["gain_R"] / rst["gain_A"]
    het_path = os.path.join(RES, "utr_hetref.csv")
    het = pd.read_csv(het_path) if os.path.exists(het_path) else None
    if het is not None:
        print(f"\nutr_hetref.csv columns: {list(het.columns)}")

    print("\n== restarts (victim A): raw vs beta-corrected V, paired with V_het ==")
    for (opt, budget), g in rst.groupby(["optimizer", "budget"]):
        v_med = float(g["V_R"].median())
        v_hat = v_med / (1 - beta_R) if beta_R < 1 else np.nan
        v_het = np.nan
        if het is not None:
            cand = het[
                (het.get("regime", "restarts27") == "restarts27")
                & (het["optimizer"] == opt)
                & (het["budget"] == budget)
            ] if "regime" in het.columns else het[
                (het["optimizer"] == opt) & (het["budget"] == budget)
            ]
            if len(cand) and "V_het" in cand.columns:
                v_het = float(cand["V_het"].median())
        rows.append(dict(victim="A", optimizer=opt, budget=budget,
                         V_R=v_med, beta=beta_R, V_corrected=v_hat, V_het=v_het))
        print(f"{opt:10s} B={budget:>8.0f}  V_R={v_med:.3f}  Vhat={v_hat:.3f}  V_het={v_het:.3f}")

    # --- ladder victims (script 35 checkpoints), if present ---
    for cand in sorted(glob.glob(os.path.join(PROC, "ladder", "victim_*.pt")) +
                       glob.glob(os.path.join(PROC, "ladder_ms", "victim_*.pt"))):
        name = os.path.basename(cand)
        pV = load_pred(cand, seqs)
        eV = pV - y
        b_R = beta_of(eV, eR)
        print(f"\nladder victim {name}: test R2 = {r2_of(y, pV):.3f}  beta_R = {b_R:.3f}")
        lad_path = os.path.join(RES, "v2_ladder.csv")
        if os.path.exists(lad_path) and b_R < 1:
            lad = pd.read_csv(lad_path)
            print(f"v2_ladder.csv columns: {list(lad.columns)}")
            if {"gain_A", "gain_R", "optimizer", "budget"} <= set(lad.columns):
                lad = lad[lad["gain_A"] >= 0.5].copy()
                lad["V_R"] = 1 - lad["gain_R"] / lad["gain_A"]
                rung = name.replace("victim_", "").replace(".pt", "")
                sub = lad[lad["rung"].astype(str) == rung] if "rung" in lad.columns else lad
                for (opt, budget), g in sub.groupby(["optimizer", "budget"]):
                    v_med = float(g["V_R"].median())
                    rows.append(dict(victim=f"ladder_{rung}", optimizer=opt, budget=budget,
                                     V_R=v_med, beta=b_R, V_corrected=v_med / (1 - b_R),
                                     V_het=np.nan))
                    print(f"{opt:10s} B={budget:>8.0f}  V_R={v_med:.3f}  Vhat={v_med / (1 - b_R):.3f}")

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "utr_beta.csv"), index=False)
    print(f"\nwrote results/utr_beta.csv ({len(out)} rows)")

    head = out[(out["budget"] == 1e6) & out["V_het"].notna()]
    if len(head):
        print("\n== headline at 1e6: does the correction approach the het judge? ==")
        for _, r in head.iterrows():
            print(f"{r['victim']} {r['optimizer']}: |V_R - V_het| = {abs(r['V_R'] - r['V_het']):.3f}   "
                  f"|Vhat - V_het| = {abs(r['V_corrected'] - r['V_het']):.3f}")
    print("\nDONE")


if __name__ == "__main__":
    main()
