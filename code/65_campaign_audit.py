"""Step 65 - retrospective audit on the measured campaign libraries (reviewer D23).

Every result in step 59 is retrospective on reference landscapes where the
property is known by lookup. This step runs the same estimators on the designed
5' UTR libraries of Sample et al., where the property was actually measured.

  population   one (library, target) group of the designed library, measured
               ribosome load put on the random-experiment scale
  evaluator R  the three-CNN ensemble of models_v2, fitted on the random
               library only, so it never saw a designed sequence
  model A      the released design checkpoint, ported and calibrated as in
               step 54, used only for the stratification key |A - R|

  surrogate    mu = Rbar(P_B)                       no measurement at all
  plain        mu = mean_S(Y)                       m measurements, no model
  audit        mu = Rbar + mean_S(Y - R)            Eq. 4
  stratified   two strata on |A - R|, proportional allocation

Writes results/jbhi/tab_campaign_audit.csv and sweep_campaign_audit.csv.
"""
import json
import sys
from importlib import import_module
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from models import load_checkpoint, predict            # noqa: E402
P53 = import_module("53_port_evolution")
S54 = import_module("54_campaign_v2")
GEO, PROC, OUT = ROOT / "data/raw/geo", ROOT / "data/processed", ROOT / "results/jbhi"
SM = ROOT / "data/raw/repos/human_5utr_modeling/modeling/saved_models"
torch.set_num_threads(4)
DRAWS, MS = 2000, (5, 10, 20, 50)


def strat_draw(order_key, m, rng):
    n = len(order_key)
    cut = np.median(order_key)
    lo = np.flatnonzero(order_key <= cut)
    hi = np.flatnonzero(order_key > cut)
    if len(lo) == 0 or len(hi) == 0:
        return rng.integers(0, n, m), np.full(m, 1.0 / m)
    # clip so that both strata get a draw and the total is exactly m
    m_lo = min(m - 1, max(1, int(round(m * len(lo) / n))))
    m_hi = m - m_lo
    i_lo = lo[rng.integers(0, len(lo), m_lo)]
    i_hi = hi[rng.integers(0, len(hi), m_hi)]
    w = np.concatenate([np.full(m_lo, (len(lo) / n) / m_lo), np.full(m_hi, (len(hi) / n) / m_hi)])
    return np.concatenate([i_lo, i_hi]), w


def main():
    rng = np.random.default_rng(0)
    des = S54.load_designed()
    rand = pd.read_parquet(PROC / "sample_splits_v2.parquet")
    mm = des.merge(rand[["sequence", "mrl"]], on="sequence", suffixes=("_d", "_r")).dropna(subset=["rl", "mrl"])
    idx = rng.permutation(len(mm))
    fit = mm.iloc[idx[: len(idx) // 2]]
    off_fit = float((fit.rl - fit.mrl).mean())
    des = des.copy()
    des["measured"] = des.rl - off_fit
    print(f"between-experiment offset {off_fit:.4f} MRL units from {len(fit)} matched molecules")

    refs = [load_checkpoint(PROC / f"models_v2/R{i}.pt") for i in range(3)]
    port = json.load(open(OUT / "evolution_port.json"))
    cfg = port["evolution_model"]
    fwd, L = P53.build(SM / "evolution_model.hdf5")
    ctx = "ATGGGCGAA"[: L - 50] if cfg["context"] == "flank" else ""

    rows, sweep = [], []
    arng = np.random.default_rng(20261211)
    for lib, g in des.groupby("library"):
        if not lib.startswith("target"):
            continue
        for tgt, gg in g.groupby("target"):
            if len(gg) < 50:
                continue
            seqs = list(gg.sequence)
            Y = gg.measured.to_numpy()
            Rp = np.mean([predict(m_, mu, sd, seqs) for m_, mu, sd in refs], axis=0)
            with torch.no_grad():
                Ap = cfg["affine_slope"] * fwd(P53.encode(seqs, cfg["channel_order"], L, ctx)).numpy() \
                     + cfg["affine_intercept"]
            truth, Rbar, n = float(Y.mean()), float(Rp.mean()), len(gg)
            key = np.abs(Ap - Rp)
            rows.append(dict(library=lib, target=float(tgt), n=n, truth=truth,
                             surrogate=Rbar, surrogate_err=abs(Rbar - truth),
                             var_f=float(np.var(Y, ddof=1)), var_resid=float(np.var(Y - Rp, ddof=1))))
            for m in MS:
                ep, ea, es, cova, covp = [], [], [], [], []
                t = stats.t.ppf(0.975, m - 1)
                for _ in range(DRAWS):
                    i = arng.integers(0, n, m)
                    d = Y[i] - Rp[i]
                    mu_a = Rbar + float(d.mean())
                    mu_p = float(Y[i].mean())
                    ea.append(mu_a - truth); ep.append(mu_p - truth)
                    sa = float(d.std(ddof=1)) / np.sqrt(m)
                    sp = float(Y[i].std(ddof=1)) / np.sqrt(m)
                    cova.append(abs(mu_a - truth) <= t * sa)
                    covp.append(abs(mu_p - truth) <= t * sp)
                    i_s, w = strat_draw(key, m, arng)
                    es.append(Rbar + float(np.sum(w * (Y[i_s] - Rp[i_s]))) - truth)
                ea, ep, es = np.array(ea), np.array(ep), np.array(es)
                sweep.append(dict(library=lib, target=float(tgt), n=n, m=m,
                                  audit_rmse=float(np.sqrt((ea ** 2).mean())),
                                  plain_rmse=float(np.sqrt((ep ** 2).mean())),
                                  strat_rmse=float(np.sqrt((es ** 2).mean())),
                                  surrogate_err=abs(Rbar - truth),
                                  audit_bias=float(ea.mean()), plain_bias=float(ep.mean()),
                                  audit_cov=float(np.mean(cova)), plain_cov=float(np.mean(covp))))
            print(f"  {lib:30s} target {tgt:>4}  n={n:5d}  truth={truth:.3f}  Rbar={Rbar:.3f}", flush=True)

    pd.DataFrame(rows).to_csv(OUT / "tab_campaign_audit_groups.csv", index=False)
    sw = pd.DataFrame(sweep)
    sw.to_csv(OUT / "sweep_campaign_audit.csv", index=False)
    ag = sw.groupby("m").agg(audit=("audit_rmse", "median"), plain=("plain_rmse", "median"),
                             strat=("strat_rmse", "median"), surrogate=("surrogate_err", "median"),
                             audit_cov=("audit_cov", "median"), plain_cov=("plain_cov", "median")).reset_index()
    ag.to_csv(OUT / "tab_campaign_audit.csv", index=False)
    print(); print(ag.round(4).to_string(index=False))
    print(); print("variance ratio Var(f-R)/Var(f) by group:")
    r = pd.DataFrame(rows)
    print((r.var_resid / r.var_f).describe().round(3).to_string())


if __name__ == "__main__":
    main()
