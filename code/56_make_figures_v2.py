"""Step 56 - emit every figure and numeric table of the revised manuscript
directly from the result files."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
J, F = ROOT / "results/jbhi", ROOT / "paper/figs"
F.mkdir(parents=True, exist_ok=True)
S = json.load(open(J / "summary_v2.json"))


def w(name, text):
    (F / name).write_text(text.rstrip() + "\n")
    print("wrote", name)


def tabular(spec, header, body):
    return ("\\begin{tabular}{@{}" + spec + "@{}}\n\\toprule\n" + header +
            " \\\\\n\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}")


d = pd.read_csv(J / "sweep_exact_v2.csv")
d = d[d.V_true.abs() > 0.05]
MARK = {"same_family_cnn": ("*", "blue", "same-family evaluator"),
        "heterogeneous": ("triangle*", "black", "heterogeneous evaluator"),
        "kmer_ridge": ("square*", "red", "$k$-mer ridge evaluator")}

# ---- Fig 1: calibration scatter ----
ser = []
for k, (m, c, lab) in MARK.items():
    g = d[d.evaluator == k]
    pts = " ".join(f"({a:.4f},{b:.4f})" for a, b in zip(g.V_R, g.V_true))
    ser.append(f"\\addplot[only marks, mark={m}, mark size=1.3pt, {c}, opacity=0.75] "
               f"coordinates {{{pts}}};\n\\addlegendentry{{{lab}}}")
w("fig_calibration.tex", f"""\\begin{{tikzpicture}}
\\begin{{axis}}[width=0.92\\columnwidth, height=0.72\\columnwidth,
  xlabel={{protocol estimate $V_R$}}, ylabel={{reference fraction $V^\\star$}},
  xmin=-0.35, xmax=1.35, ymin=-0.45, ymax=2.4, grid=both, grid style={{gray!18}},
  legend style={{font=\\scriptsize, at={{(0.02,0.98)}}, anchor=north west, draw=gray!50}},
  label style={{font=\\small}}, tick label style={{font=\\scriptsize}}]
\\addplot[gray, dashed, forget plot] coordinates {{(-0.35,-0.35) (1.35,1.35)}};
{chr(10).join(ser)}
\\end{{axis}}
\\end{{tikzpicture}}""")

# ---- Fig 2: observed transfer ratio against the regression prediction ----
d2 = d.copy()
d2["tau"] = (d2.gain_A_sd - d2.gain_R_sd) / (d2.gain_A_sd - d2.gain_true_sd)
ser = []
for k, (m, c, lab) in MARK.items():
    g = d2[d2.evaluator == k]
    pts = " ".join(f"({1-b:.4f},{t:.4f})" for b, t in zip(g.beta_region, g.tau))
    ser.append(f"\\addplot[only marks, mark={m}, mark size=1.3pt, {c}, opacity=0.75] "
               f"coordinates {{{pts}}};\n\\addlegendentry{{{lab}}}")
w("fig_tau.tex", f"""\\begin{{tikzpicture}}
\\begin{{axis}}[width=0.92\\columnwidth, height=0.72\\columnwidth,
  xlabel={{$1-\\beta_Q$ (regression term)}}, ylabel={{observed $\\tau$}},
  xmin=-0.3, xmax=1.1, ymin=-1.2, ymax=2.2, grid=both, grid style={{gray!18}},
  legend style={{font=\\scriptsize, at={{(0.02,0.98)}}, anchor=north west, draw=gray!50}},
  label style={{font=\\small}}, tick label style={{font=\\scriptsize}}]
\\addplot[gray, dashed, forget plot] coordinates {{(-0.3,-0.3) (1.1,1.1)}};
{chr(10).join(ser)}
\\end{{axis}}
\\end{{tikzpicture}}""")

# ---- Fig 3: ladder, slopes and components ----
N = pd.read_csv(J / "tab_noise.csv")
lad = N[N.model.str.startswith("ladder")]
a = pd.read_csv(J / "tab_ladder_v2.csv")
p1 = " ".join(f"({x:.4f},{y:.4f})" for x, y in zip(lad.victim_r2, lad.beta_naive))
p2 = " ".join(f"({x:.4f},{y:.4f})" for x, y in zip(lad.victim_r2, lad.beta_cross))
l1 = " ".join(f"({x:.4f},{y:.4f})" for x, y in zip(a.R2, a.naive))
l2 = " ".join(f"({x:.4f},{y:.4f})" for x, y in zip(a.R2, a.cross))
c1 = " ".join(f"({x:.4f},{y:.4f})" for x, y in zip(a.R2, a.shared))
c2 = " ".join(f"({x:.4f},{y:.4f})" for x, y in zip(a.R2, a.varA))
w("fig_ladder.tex", f"""\\begin{{tikzpicture}}
\\begin{{groupplot}}[group style={{group size=2 by 1, horizontal sep=1.25cm}},
  width=0.52\\columnwidth, height=0.50\\columnwidth, grid=both, grid style={{gray!18}},
  label style={{font=\\scriptsize}}, tick label style={{font=\\tiny}},
  legend style={{font=\\tiny, draw=gray!50}}]
\\nextgroupplot[xlabel={{optimized-model held-out $R^2$}}, ylabel={{slope $\\beta$}},
  xmin=0.25, xmax=0.82, ymin=0.15, ymax=0.9, legend pos=north west]
\\addplot[only marks, mark=*, mark size=1.0pt, blue, opacity=0.6, forget plot] coordinates {{{p1}}};
\\addplot[blue, thick] coordinates {{{l1}}}; \\addlegendentry{{single target}}
\\addplot[only marks, mark=triangle*, mark size=1.0pt, red, opacity=0.6, forget plot] coordinates {{{p2}}};
\\addplot[red, thick, dashed] coordinates {{{l2}}}; \\addlegendentry{{cross-replicate}}
\\nextgroupplot[xlabel={{optimized-model held-out $R^2$}}, ylabel={{variance (MRL$^2$)}},
  xmin=0.25, xmax=0.82, ymin=0, ymax=1.4, legend pos=north east]
\\addplot[black, thick, mark=square*, mark size=1.3pt] coordinates {{{c2}}};
\\addlegendentry{{$\\mathrm{{Var}}(\\varepsilon_A)$}}
\\addplot[blue, thick, mark=*, mark size=1.3pt] coordinates {{{c1}}};
\\addlegendentry{{$\\mathrm{{Cov}}(\\varepsilon_A,\\varepsilon_R)$}}
\\end{{groupplot}}
\\end{{tikzpicture}}""")

# ---- Fig 4: budget ----
b = pd.read_csv(J / "tab_utr_budget.csv")
pieces = []
for opt, mk, col, nm in (("ga", "*", "blue", "genetic algorithm"),
                         ("hillclimb", "square*", "red", "hill climbing")):
    g = b[b.optimizer == opt].sort_values("budget")
    pts = " ".join(f"({x:g},{y:.4f})" for x, y in zip(g.budget, g.gap))
    band = " ".join(f"({x:g},{lo:.4f})" for x, lo in zip(g.budget, g.gap_lo)) + " " + \
           " ".join(f"({x:g},{hi:.4f})" for x, hi in zip(g.budget[::-1], g.gap_hi[::-1]))
    pieces.append(f"\\addplot[{col}!20, fill={col}!12, draw=none, forget plot] "
                  f"coordinates {{{band}}} \\closedcycle;\n"
                  f"\\addplot[mark={mk}, {col}, thick, mark size=1.5pt] coordinates {{{pts}}};\n"
                  f"\\addlegendentry{{{nm}}}")
w("fig_budget.tex", f"""\\begin{{tikzpicture}}
\\begin{{axis}}[width=0.92\\columnwidth, height=0.66\\columnwidth, xmode=log, log basis x=10,
  xlabel={{oracle evaluations $B$}}, ylabel={{$G_A-G_R$ (MRL units)}},
  xmin=8e2, xmax=1.3e6, ymin=0, ymax=7.4, grid=both, grid style={{gray!18}},
  legend style={{font=\\scriptsize, at={{(0.02,0.98)}}, anchor=north west, draw=gray!50}},
  label style={{font=\\small}}, tick label style={{font=\\scriptsize}}]
{chr(10).join(pieces)}
\\end{{axis}}
\\end{{tikzpicture}}""")

# ---- Fig 5: campaign optimism by target ----
C = pd.read_csv(J / "tab_campaign_v2.csv")
ev = C[C.checkpoint == "evolution_model"]
ser = []
for i, (lib, g) in enumerate(ev.groupby("library")):
    g = g.sort_values("target")
    mk = ["*", "square*", "triangle*"][i]
    col = ["blue", "red", "black"][i]
    pts = " ".join(f"({t:g},{o:.4f})" for t, o in zip(g.target, g.optimism))
    short = lib.replace("target_", "").replace("_", " ")
    ser.append(f"\\addplot[mark={mk}, {col}, thick, mark size=1.4pt] coordinates {{{pts}}};\n"
               f"\\addlegendentry{{{short}}}")
w("fig_campaign.tex", f"""\\begin{{tikzpicture}}
\\begin{{axis}}[width=0.92\\columnwidth, height=0.66\\columnwidth,
  xlabel={{design target (MRL units)}}, ylabel={{optimism (MRL units)}},
  xmin=2, xmax=21, ymin=-0.4, ymax=2.7, grid=both, grid style={{gray!18}},
  xtick={{3,4,5,6,7,8,9,20}}, legend style={{font=\\scriptsize, at={{(0.02,0.98)}},
  anchor=north west, draw=gray!50}}, label style={{font=\\small}},
  tick label style={{font=\\scriptsize}}]
\\addplot[gray, dashed, forget plot] coordinates {{(2,0) (21,0)}};
{chr(10).join(ser)}
\\end{{axis}}
\\end{{tikzpicture}}""")

# ---- tables ----
E = pd.read_csv(J / "tab_exact_v2.csv")
nm = {"same_family_cnn": "Same-family CNN", "heterogeneous": "Heterogeneous", "kmer_ridge": "$k$-mer ridge"}
body = [f"{nm[r.evaluator]} & {r.ref_r2:.2f} & {r.V_R:.2f} & {r.rel_bias:+.2f} & "
        f"{r.abs_rel_bias:.2f} & {r.frac_under:.2f} & {r.beta_region:.2f} & {r.absH_over_D:.2f} \\\\"
        for _, r in E.set_index("evaluator").loc[list(nm)].reset_index().iterrows()]
w("tab_calib.tex", tabular("lccccccc",
  "Evaluator & $R^2$ & $V_R$ & rel. & $|$rel.$|$ & $V_R\\!\\le\\!V^\\star$ & "
  "$\\beta_Q$ & $|H_Q/D|$", body))

body = [f"{int(r.n_train):,} & {r.R2:.3f} & {r.naive:.3f} & {r.cross:.3f} & "
        f"{r.shared:.3f} & {r.varA:.3f} \\\\".replace(",", "{,}") for _, r in a.iterrows()]
w("tab_ladder.tex", tabular("lccccc",
  "Train size & $R^2$ & $\\beta$ & $\\beta_{\\mathrm{cross}}$ & "
  "$\\mathrm{Cov}(\\varepsilon_A,\\varepsilon_R)$ & $\\mathrm{Var}(\\varepsilon_A)$", body))

body = []
for _, r in b[b.optimizer == "ga"].sort_values("budget").iterrows():
    h = b[(b.optimizer == "hillclimb") & (b.budget == r.budget)].iloc[0]
    body.append(f"$10^{{{int(np.log10(r.budget))}}}$ & {r.gain_A:.2f} & {r.gain_R:.2f} & {r.gap:.2f} & "
                f"{int(r.n_unique)} & {h.gain_A:.2f} & {h.gain_R:.2f} & {h.gap:.2f} \\\\")
w("tab_budget.tex", tabular("lccccccc",
  "$B$ & $G_A$ & $G_R$ & gap & distinct & $G_A$ & $G_R$ & gap", body))

body = []
for t, g in ev.groupby("target"):
    body.append(f"{t:g} & {int(g.n.sum()):,} & {g.predicted.mean():.2f} & {g.measured.mean():.2f} & "
                f"{g.optimism.mean():+.2f} \\\\".replace(",", "{,}"))
w("tab_campaign.tex", tabular("lcccc",
  "Target & $n$ & predicted & measured & optimism", body))
# audit table: bias, precision, stratification, coverage and noise degradation
af = pd.read_csv(J / "tab_audit_full.csv")
nz = pd.read_csv(J / "tab_audit_noise.csv", index_col=0)
nz.columns = [float(c) for c in nz.columns]
body = []
for _, r in af.iterrows():
    m = int(r.m)
    body.append(f"{m} & {r.bias:+.3f} & {r.unif:.3f} & {r.strat:.3f} & {r.cover:.3f} & "
                f"{nz.loc[m, 0.25]:.3f} & {nz.loc[m, 0.5]:.3f} \\\\")
w("tab_audit.tex", tabular("lcccccc",
  "Assayed $m$ & bias & RMSE & stratified & coverage & "
  "RMSE$_{0.25}$ & RMSE$_{0.50}$", body))

# second reporter library
mc = pd.read_csv(J / "tab_mcherry.csv")
body = [f"{int(r.rung):,} & {r.R2:.3f} & {r.beta:.3f} & {r.cross:.3f} & {r['cov']:.3f} & {r['var']:.3f} \\\\".replace(",", "{,}")
        for _, r in mc.iterrows()]
w("tab_mcherry.tex", tabular("lccccc",
  "Train size & $R^2$ & $\\beta$ & $\\beta_{\\mathrm{cross}}$ & "
  "$\\mathrm{Cov}(\\varepsilon_A,\\varepsilon_R)$ & $\\mathrm{Var}(\\varepsilon_A)$", body))

# both libraries on one axis
N2 = pd.read_csv(J / "tab_noise.csv"); l2 = N2[N2.model.str.startswith("ladder")]
mcr = pd.read_csv(J / "tab_mcherry_ladder.csv")
pe = " ".join(f"({x:.4f},{y:.4f})" for x, y in zip(l2.victim_r2, l2.beta_naive))
pm = " ".join(f"({x:.4f},{y:.4f})" for x, y in zip(mcr.victim_r2, mcr.beta))
le = " ".join(f"({x:.4f},{y:.4f})" for x, y in zip(a.R2, a.naive))
lm = " ".join(f"({x:.4f},{y:.4f})" for x, y in zip(mc.R2, mc.beta))
w("fig_both.tex", f"""\\begin{{tikzpicture}}
\\begin{{axis}}[width=0.92\\columnwidth, height=0.64\\columnwidth,
  xlabel={{optimized-model held-out $R^2$}}, ylabel={{error-transfer slope $\\beta$}},
  xmin=0.1, xmax=0.85, ymin=0.15, ymax=1.0, grid=both, grid style={{gray!18}},
  legend style={{font=\\scriptsize, at={{(0.98,0.02)}}, anchor=south east, draw=gray!50}},
  label style={{font=\\small}}, tick label style={{font=\\scriptsize}}]
\\addplot[only marks, mark=*, mark size=1.1pt, blue, opacity=0.55, forget plot] coordinates {{{pe}}};
\\addplot[blue, thick, mark=*, mark size=1.4pt] coordinates {{{le}}};
\\addlegendentry{{eGFP library}}
\\addplot[only marks, mark=triangle*, mark size=1.1pt, red, opacity=0.55, forget plot] coordinates {{{pm}}};
\\addplot[red, thick, dashed, mark=triangle*, mark size=1.6pt] coordinates {{{lm}}};
\\addlegendentry{{mCherry library}}
\\end{{axis}}
\\end{{tikzpicture}}""")

# controls table
ctl = pd.read_csv(J / "tab_controls.csv")
body = [f"{r.beta_set:.2f} & {r.beta_measured:.3f} & {r.rel_bias:+.3f} \\\\" for _, r in ctl.iterrows()]
w("tab_controls.tex", tabular("lcc",
  "Set $b$ & measured $\\beta_Q$ & median relative discrepancy", body))

print("\nall figures and tables regenerated")
