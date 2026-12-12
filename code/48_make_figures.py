"""Step 48 - emit every figure and numeric table of the manuscript directly
from the result files. No coordinate in paper/figs is typed by hand.
Outputs paper/figs/*.tex, each \\input by paper_jbhi.tex.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
J, F = ROOT / "results/jbhi", ROOT / "paper/figs"
F.mkdir(parents=True, exist_ok=True)
S = json.load(open(J / "summary.json"))


def w(name, text):
    (F / name).write_text(text.rstrip() + "\n")
    print("wrote", name)


def tabular(spec, header, body_lines):
    """A complete tabular block, so the manuscript inputs it outside an alignment."""
    return ("\\begin{tabular}{@{}" + spec + "@{}}\n\\toprule\n" + header +
            " \\\\\n\\midrule\n" + "\n".join(body_lines) +
            "\n\\bottomrule\n\\end{tabular}")

# ---------------- Figure: calibration scatter ----------------
d = pd.read_csv(J / "sweep_exact.csv")
d = d[d.V_true.abs() > 0.05]
marks = {"same_family_cnn": ("*", "blue"), "heterogeneous": ("triangle*", "black"),
         "kmer_ridge": ("square*", "red")}
lab = {"same_family_cnn": "same-family evaluator", "heterogeneous": "heterogeneous evaluator",
       "kmer_ridge": "$k$-mer ridge evaluator"}
series = []
vmax = float(np.ceil(max(d.V_true.max(), d.V_R.max()) * 10) / 10)
for k in ("same_family_cnn", "heterogeneous", "kmer_ridge"):
    g = d[d.evaluator == k]
    pts = " ".join(f"({a:.4f},{b:.4f})" for a, b in zip(g.V_R, g.V_true))
    m, c = marks[k]
    series.append(f"\\addplot[only marks, mark={m}, mark size=1.4pt, {c}, opacity=0.8] "
                  f"coordinates {{{pts}}};\n\\addlegendentry{{{lab[k]}}}")
w("fig_calibration.tex", f"""\\begin{{tikzpicture}}
\\begin{{axis}}[width=0.92\\columnwidth, height=0.74\\columnwidth,
  xlabel={{protocol estimate $V_R$}}, ylabel={{true vanishing fraction $V^\\star$}},
  xmin=-0.1, xmax=1.3, ymin=-0.1, ymax={vmax:.1f}, grid=both,
  grid style={{gray!18}}, legend style={{font=\\scriptsize, at={{(0.02,0.98)}},
  anchor=north west, draw=gray!50}}, label style={{font=\\small}},
  tick label style={{font=\\scriptsize}}]
\\addplot[gray, dashed, forget plot] coordinates {{(-0.1,-0.1) (1.3,1.3)}};
{chr(10).join(series)}
\\end{{axis}}
\\end{{tikzpicture}}""")

# ---------------- Figure: ladder ----------------
L = pd.read_csv(J / "tab_ladder.csv")
V = L.groupby(["n_train", "victim_seed"]).agg(
    r2=("victim_r2", "first"), beta=("beta", "first"),
    V_R=("V_R", "median"), V_c=("V_corrected", "median")).reset_index()
bpts = " ".join(f"({a:.4f},{b:.4f})" for a, b in zip(V.r2, V.beta))
vpts = " ".join(f"({a:.4f},{b:.4f})" for a, b in zip(V.r2, V.V_R))
cpts = " ".join(f"({a:.4f},{b:.4f})" for a, b in zip(V.r2, V.V_c))
agg = V.groupby("n_train").agg(r2=("r2", "mean"), beta=("beta", "mean"),
                               V_R=("V_R", "median"), V_c=("V_c", "median")).reset_index()
bline = " ".join(f"({a:.4f},{b:.4f})" for a, b in zip(agg.r2, agg.beta))
vline = " ".join(f"({a:.4f},{b:.4f})" for a, b in zip(agg.r2, agg.V_R))
cline = " ".join(f"({a:.4f},{b:.4f})" for a, b in zip(agg.r2, agg.V_c))
w("fig_ladder.tex", f"""\\begin{{tikzpicture}}
\\begin{{groupplot}}[group style={{group size=2 by 1, horizontal sep=1.15cm}},
  width=0.52\\columnwidth, height=0.50\\columnwidth, grid=both,
  grid style={{gray!18}}, label style={{font=\\scriptsize}},
  tick label style={{font=\\tiny}}, legend style={{font=\\tiny, draw=gray!50}}]
\\nextgroupplot[xlabel={{victim held-out $R^2$}}, ylabel={{$\\beta$}},
  xmin=0.25, xmax=0.82, ymin=0.15, ymax=0.9]
\\addplot[only marks, mark=*, mark size=1.1pt, blue, opacity=0.75] coordinates {{{bpts}}};
\\addplot[blue, thick] coordinates {{{bline}}};
\\nextgroupplot[xlabel={{victim held-out $R^2$}}, ylabel={{vanishing fraction}},
  xmin=0.25, xmax=0.82, ymin=0, ymax=3.6, legend pos=north west]
\\addplot[only marks, mark=square*, mark size=1.0pt, gray, opacity=0.6, forget plot]
  coordinates {{{vpts}}};
\\addplot[black, thick, mark=square*, mark size=1.3pt] coordinates {{{vline}}};
\\addlegendentry{{$V_R$ (protocol)}}
\\addplot[only marks, mark=triangle*, mark size=1.0pt, red, opacity=0.5, forget plot]
  coordinates {{{cpts}}};
\\addplot[red, thick, mark=triangle*, mark size=1.5pt] coordinates {{{cline}}};
\\addlegendentry{{$V_R/(1-\\beta)$}}
\\end{{groupplot}}
\\end{{tikzpicture}}""")

# ---------------- Figure: budget ----------------
b = pd.read_csv(J / "tab_utr_budget.csv")
pieces = []
for opt, mk, col, nm in (("ga", "*", "blue", "genetic algorithm"),
                         ("hillclimb", "square*", "red", "hill climbing")):
    g = b[b.optimizer == opt].sort_values("budget")
    pts = " ".join(f"({x:g},{y:.4f})" for x, y in zip(g.budget, g.gap))
    err = " ".join(f"({x:g},{y:.4f}) +- (0,{hi - y:.4f}) -- ({x:g},{y:.4f}) +- (0,{y - lo:.4f})"
                   for x, y, lo, hi in zip(g.budget, g.gap, g.gap_lo, g.gap_hi))
    band = " ".join(f"({x:g},{lo:.4f})" for x, lo in zip(g.budget, g.gap_lo)) + " " + \
           " ".join(f"({x:g},{hi:.4f})" for x, hi in zip(g.budget[::-1], g.gap_hi[::-1]))
    pieces.append(f"\\addplot[{col}!20, fill={col}!12, draw=none, forget plot] "
                  f"coordinates {{{band}}} \\closedcycle;\n"
                  f"\\addplot[mark={mk}, {col}, thick, mark size=1.5pt] coordinates {{{pts}}};\n"
                  f"\\addlegendentry{{{nm}}}")
w("fig_budget.tex", f"""\\begin{{tikzpicture}}
\\begin{{axis}}[width=0.92\\columnwidth, height=0.68\\columnwidth, xmode=log,
  log basis x=10, xlabel={{oracle evaluations $B$}},
  ylabel={{phantom gap $\\Delta$ (MRL units)}}, xmin=8e2, xmax=1.3e6, ymin=0, ymax=7.4,
  grid=both, grid style={{gray!18}}, legend style={{font=\\scriptsize, at={{(0.02,0.98)}},
  anchor=north west, draw=gray!50}}, label style={{font=\\small}},
  tick label style={{font=\\scriptsize}}]
{chr(10).join(pieces)}
\\end{{axis}}
\\end{{tikzpicture}}""")

# ---------------- Figure: campaign ----------------
c = pd.read_csv(J / "tab_campaign.csv")
c = c[c.checkpoint == "main"]
des = ["target_allow_uaug_allow_stop", "target_no_uaug_allow_stop", "target_no_uaug_no_stop",
       "step_random_to_best_allow_uatg", "step_random_to_best_no_uatgs"]
ctl = ["egfp_controls", "snv", "mcherry", "sergii_utrs"]
short = {"target_allow_uaug_allow_stop": "T:uAUG", "target_no_uaug_allow_stop": "T:no-uAUG",
         "target_no_uaug_no_stop": "T:no-uAUG/stop",
         "step_random_to_best_allow_uatg": "S:uAUG", "step_random_to_best_no_uatgs": "S:no-uAUG",
         "egfp_controls": "ctrl:eGFP", "snv": "ctrl:SNV", "mcherry": "ctrl:mCh",
         "sergii_utrs": "ctrl:nat"}
sel = c[c.library.isin(des + ctl)].copy()
sel["ord"] = sel.library.map({k: i for i, k in enumerate(ctl + des)})
sel = sel.sort_values("ord")
syms = ",".join(short[k] for k in sel.library)
raw = " ".join(f"({short[k]},{v:.4f})" for k, v in zip(sel.library, sel.realized_gain_raw))
cor = " ".join(f"({short[k]},{v:.4f})" for k, v in zip(sel.library, sel.realized_gain_corr))
w("fig_campaign.tex", f"""\\begin{{tikzpicture}}
\\begin{{axis}}[ybar, width=0.95\\columnwidth, height=0.62\\columnwidth,
  symbolic x coords={{{syms}}}, xtick=data, bar width=5.0pt,
  ylabel={{measured gain (MRL units)}}, ymin=-0.9, ymax=1.45,
  x tick label style={{font=\\tiny, rotate=40, anchor=east}},
  tick label style={{font=\\scriptsize}}, label style={{font=\\small}},
  legend style={{font=\\scriptsize, at={{(0.02,0.98)}}, anchor=north west, draw=gray!50}},
  ymajorgrids=true, grid style={{gray!18}}]
\\addplot[fill=gray!45, draw=gray!70] coordinates {{{raw}}};
\\addlegendentry{{uncorrected}}
\\addplot[fill=blue!45, draw=blue!70] coordinates {{{cor}}};
\\addlegendentry{{batch corrected}}
\\end{{axis}}
\\end{{tikzpicture}}""")

# ---------------- numeric tables ----------------
e = pd.read_csv(J / "tab_exact_calib.csv")
nm = {"same_family_cnn": "Same-family CNN ensemble", "heterogeneous": "Heterogeneous",
      "kmer_ridge": "$k$-mer ridge"}
corr = pd.read_csv(J / "tab_correction.csv").set_index("evaluator")
lines = []
for k in ("same_family_cnn", "heterogeneous", "kmer_ridge"):
    r = e[e.evaluator == k].iloc[0]
    lines.append(f"{nm[k]} & {r.ref_r2:.2f} & {r.med_V_R:.2f} & {r.med_rel_bias:+.2f} & "
                 f"{r.med_abs_rel_bias:.2f} & {r.frac_understate:.2f} & {r.med_beta_test:.2f} & "
                 f"{r.med_beta_region:.2f} \\\\")
w("tab_calib.tex", tabular("lccccccc",
    "Evaluator & $R^2$ & $V_R$ & rel.\\ err. & $|$rel.$|$ & under & "
    "$\\beta_{\\mathrm{test}}$ & $\\beta_{\\mathrm{reg}}$", lines))

lines = []
for _, r in agg.iterrows():
    sub = V[V.n_train == r.n_train]
    lines.append(f"{int(r.n_train):,} & {r.r2:.3f} & {sub.beta.mean():.3f} & "
                 f"{sub.beta.std():.3f} & {r.V_R:.3f} & {r.V_c:.3f} \\\\".replace(",", "{,}"))
w("tab_ladder.tex", tabular("lccccc",
    "Train size & $R^2$ & $\\beta$ & s.d.($\\beta$) & $V_R$ & $V_R/(1-\\beta)$", lines))

cm = pd.read_csv(J / "tab_campaign.csv")
lines = []
for k in des:
    a = cm[(cm.checkpoint == "main") & (cm.library == k)].iloc[0]
    b2 = cm[(cm.checkpoint == "retrained") & (cm.library == k)]
    vr = f"{b2.iloc[0].V_corr:.2f}" if len(b2) else "--"
    lines.append(f"{k.replace('_', ' ')} & {int(a.n):,} & {a.claimed_gain:.2f} & "
                 f"{a.realized_gain_corr:.2f} & {a.V_raw:.2f} & {a.V_corr:.2f} & {vr} \\\\".replace(",", "{,}"))
w("tab_campaign.tex", tabular("lcccccc",
    "Library & $n$ & claimed & realized & $V$ raw & $V$ corr. & $V$ corr.\\ (retr.)", lines))

b = pd.read_csv(J / "tab_utr_budget.csv")
lines = []
for _, r in b[b.optimizer == "ga"].sort_values("budget").iterrows():
    h = b[(b.optimizer == "hillclimb") & (b.budget == r.budget)].iloc[0]
    lines.append(f"$10^{{{int(np.log10(r.budget))}}}$ & {r.gain_A:.2f} & {r.gain_R:.2f} & "
                 f"{r.gap:.2f} & {r.V_R:.2f} & {int(r.n_unique)} & {h.gap:.2f} & {h.V_R:.2f} \\\\")
w("tab_budget.tex", tabular("lccccccc",
    "$B$ & $G_A$ & $G_R$ & $\\Delta$ & $V_R$ & distinct & "
    "$\\Delta_{\\mathrm{HC}}$ & $V_{R,\\mathrm{HC}}$", lines))
print("\nall figure and table sources regenerated from result files")
