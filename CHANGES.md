# Changes in this version

Everything below is reproducible from this archive: `./run_analysis.sh` runs the
consolidation, regenerates `paper/figs/`, audits every number, and builds the PDF.
It currently reports **91 of 91 claims verified, 0 mismatches**.

## 1. The controls, audit and correction now use all ten landscapes

Section IV says "133 configurations on ten reference landscapes". That was true of
the calibration table and the overlap analysis, but four analyses were still running
on the original four landscapes (NK-K2, NK-K4, TFBind8-CRX, TFBind8-SIX6), covering
65 of the 133 configurations:

* the correction and its sensitivity intervals (IV-C),
* the degenerate and synthetic evaluator controls (IV-D),
* the pool-measurement estimator (IV-E).

The cause was mechanical. `58_controls_and_audit.py` and `59_audit_full.py` indexed
into `40_shared_error_sweep.jobs()`, which lists only the original four tasks. The
six further transcription-factor landscapes added by `60_more_tasks.py` live in that
script's own job list and were never propagated. `46_correction_validation.py` and
`47_interval.py` read `sweep_exact.csv`, the superseded v1 sweep.

### Code changes (5 files)

| file | change |
|---|---|
| `58_controls_and_audit.py` | `ALL_JOBS = S40.jobs() + S60.jobs()` (12 + 12 = 24 jobs); per-job output files |
| `59_audit_full.py` | same |
| `46_correction_validation.py` | reads `sweep_exact_v2.csv` + `sweep_extra.csv` instead of `sweep_exact.csv` |
| `47_interval.py` | same |
| `57_verify_v2.py` | targets updated; one bugfix (see section 3) |

24 jobs is exactly the "24 task-and-split clusters" the manuscript describes.

**Behaviour change to be aware of:** `58`/`59` now write one file per job into
`results/jbhi/parts/` instead of appending to a shared CSV. Appending is not safe
when jobs run concurrently; the parts are concatenated after the run. Re-running
either script therefore produces `parts/`, which must be concatenated before
`55_consolidate_v2.py`.

## 2. Numbers that changed

The abstract's headline, the root mean squared error of **0.066** at five assayed
sequences, is unchanged to four decimal places.

| quantity | was (4 landscapes) | now (10) |
|---|---|---|
| synthetic-control fitted slope | -0.908 | **-0.955** |
| synthetic-control slope recovery error | 0.083 | **0.057** |
| constant evaluator, median abs. discrepancy | 0.256 | **0.225** |
| evaluator alone | 0.652 | **0.640** |
| slope correction (audit sweep) | 0.917 | **1.485** |
| slope correction (correction table) | 0.917 | **1.486** |
| correction with neighbour slope | 0.305, improves 63% | **0.399, improves 59%** |
| best capped-interval coverage | 0.65 | **0.62** |
| stratified RMSE at m=5 | 0.063 | **0.040** |
| interval coverage range | 0.930 to 0.945 | **0.930 to 0.940** |
| noise robustness at m=5 | 0.159 / 0.289 | **0.145 / 0.280** |

Tables III and IV are regenerated in full. Table II, Section V, Section VI and every
figure are unaffected: they come from sweeps this change does not touch.

The direction is consistent and has a mechanical explanation. The six landscapes that
were never tested carry higher error-transfer slopes, which is exactly the regime in
which the paper predicts the slope correction diverges and direct measurement wins.
Per-landscape medians of the correction's error: HOXD13 7.45, FOXC1 4.80, ARX 5.04,
against 0.44 for NK-K2. The original four happened to be the mild cases.

## 3. Two defects fixed along the way

**The audit was checking a number the manuscript never printed.** `57_verify_v2.py`
compared the m=5 error against `0.062`, taken from the superseded 65-configuration
`sweep_audit.csv`, while the abstract and Table IV print `0.066` from
`tab_audit_full.csv`. The check passed because both sides were stale. It now reads
the table the paper actually renders.

**Section IV-C could not be reproduced from the release.** `46` and `47` read
`sweep_exact.csv`, which is not shipped in this archive, so `tab_correction.csv` and
`tab_interval.csv` were pre-baked artifacts. Both now read `sweep_exact_v2.csv` and
`sweep_extra.csv`, which are shipped.

## 4. Platform

These runs were executed on Linux with CUDA (two RTX 2080 Ti). The previous results
were produced on Apple Silicon. Training on a different backend gives different
weights from the same seed, so the search reaches a different pool and even the four
original landscapes shift slightly. All ten were therefore re-run together rather
than merging new landscapes into old ones; every number in Section IV now comes from
a single platform and a single grid.

## 5. Paper file

The manuscript is `paper/paper_tcbb.tex`, in the IEEE Transactions template
(`[lettersize,journal]`, 2024 `IEEEtran.cls`). `run_analysis.sh`, `README.md` and
`57_verify_v2.py` reference it by that name. It differs from the previous
`paper_jbhi.tex` only in the document class options, `\usepackage{cite}`, a
`\hyphenation` line, and commented front-matter placeholders.

## 6. Still open

* **Author front matter.** Affiliation, e-mail, ORCID, funding and conflict
  statements, the running heads, the data-and-code availability statement and the
  author biography are left as commented placeholders in `paper/paper_tcbb.tex`.
  Nothing was invented.
* **Overlap statistics.** `55_consolidate_v2.py` prefers `sweep_overlap_all.csv`
  (from `63_overlap_all.py`) over the `sweep_overlap.csv` these runs produced. The
  shipped overlap numbers therefore still come from the earlier platform. Both cover
  all ten landscapes, so this is consistency of platform rather than of scope.
* **No licence file.** The README notes one should be added before the repository is
  made public.
