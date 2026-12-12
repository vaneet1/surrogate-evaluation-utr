# Shared Model Errors Limit Surrogate Evaluation of Optimized 5' UTR Sequences

Code and recorded results for the paper. Every figure and numeric table in the
manuscript is generated from the files in `results/`, and `code/57_verify_v2.py`
recomputes each numeric statement in the text and reports any disagreement. It
currently reports **54 of 54 claims verified, 0 mismatches**.

## What the paper measures

Optimized sequence designs are often assessed by a second model fitted on
held-out data from the same assay. For a reference distribution `Q`, that
assessment obeys an exact identity,

```
V_R = (1 - beta_Q) * V* - H_Q / G_A
```

where `beta_Q` is the slope of the evaluator's residual on the optimized
model's residual and `H_Q` is the shift optimization induces in the regression
residual. Both terms are measured on landscapes where a reference is available.

## Install

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

CPU is sufficient. The reference-landscape sweep takes a few minutes per job;
fitting the translation-assay models takes longer.

## Data

All inputs are public and are not redistributed here.

| Input | Source |
|---|---|
| Random and designed 5' UTR libraries | GEO accession GSE114002 |
| Design checkpoints (`evolution_model.hdf5` and its retrained counterpart) | Sample et al., `pjsample/human_5utr_modeling` |
| Transcription-factor binding landscapes | distributed with design-bench |

`code/download_data.sh` fetches the GEO files and the model repository.

## Pipeline

Data preparation and model fitting, in order:

```
bash code/download_data.sh
python code/25_build_splits_v2.py      # read-count filter, frozen splits
python code/26_train_oracles_v2.py     # evaluator ensemble and the budget-series model
python code/27_restarts.py             # budget series, 25 restarts
python code/28_naturalness_v2.py       # composition diagnostics
python code/42_ladder_multiseed.py     # graded-accuracy models and their searches
```

Measurement and analysis:

```
python code/40_shared_error_sweep.py --job 0   # ... through --job 11
python code/46_correction_validation.py
python code/47_interval.py
python code/51_noise_check.py          # cross-replicate slopes
python code/52_ladder_starts.py        # starting-pool audit
python code/53_port_evolution.py       # port the design checkpoint
python code/54_campaign_v2.py          # campaign, per-target optimism
python code/58_controls_and_audit.py --job 0   # ... through --job 23
                                       # evaluator controls, candidate overlap, assay audit
python code/59_audit_full.py --job 0           # ... through --job 23
                                       # audit variance, coverage, noise, batch offset
python code/64_concat_parts.py         # merge results/jbhi/parts/ into the sweep CSVs
                                       # required after re-running 58 or 59
python code/60_more_tasks.py --job 0           # ... through --job 11
                                       # six further transcription-factor landscapes
python code/61_mcherry_ladder.py --stage splits|victim|eval|report
                                       # the ladder on the second reporter library
python code/62_campaign_cleanroom.py   # independent re-derivation of the campaign
python code/63_overlap_all.py --job 0           # ... through --job 23
                                       # candidate overlap on all ten landscapes
```

Tables, figures and the audit:

```
python code/55_consolidate_v2.py       # -> results/jbhi/summary_v2.json
python code/56_make_figures_v2.py      # -> paper/figs/*.tex
python code/57_verify_v2.py            # audits every number in the text
cd paper && pdflatex paper_tcbb && pdflatex paper_tcbb
```

The analysis steps run from the recorded results in `results/`, so they can be
executed without repeating the data preparation.

## Where each result comes from

| Section | Result file |
|---|---|
| Reference-landscape calibration | `results/jbhi/sweep_exact_v2.csv` |
| Correction and sensitivity ranges | `results/jbhi/tab_correction.csv`, `tab_interval.csv` |
| Slope ladder and cross-replicate check | `results/jbhi/tab_noise.csv`, `tab_ladder_v2.csv` |
| Starting-pool audit | `results/jbhi/tab_starts.csv` |
| Budget series | `results/v2_restarts.csv`, `results/jbhi/tab_utr_budget.csv` |
| Published campaign | `results/jbhi/tab_campaign_v2.csv`, `tab_batch.csv`, `evolution_port.json` |
| Evaluator controls | `results/jbhi/sweep_controls.csv`, `tab_controls.csv` |
| Candidate overlap | `results/jbhi/sweep_overlap.csv`, `tab_overlap.csv` |
| Measurement audit | `results/jbhi/sweep_audit.csv`, `sweep_audit_full.csv`, `tab_audit*.csv` |
| Second reporter library | `results/jbhi/tab_mcherry_ladder.csv`, `tab_mcherry.csv` |
| Campaign re-derivation | `results/jbhi/tab_campaign_cleanroom.csv` |

## Note on the design checkpoint

The campaign analysis uses `evolution_model.hdf5`, which the released model
directory of Sample et al. identifies as the network used by their genetic
algorithm. It is a different architecture from the main reported model: two
valid-padded convolutional layers of 40 filters and width 8 on a 54-nucleotide
input, against three same-padded layers of 120 filters on 50 nucleotides. The
retrained counterpart was refitted using measurements of the designed
libraries, so it is reported separately as retrospective recalibration rather
than as a design-time claim.

## Quick start

To reproduce every table, figure and reported number from the recorded results,
without refitting any model or downloading the raw data:

```
./run_analysis.sh
```

This consolidates `results/`, regenerates `paper/figs/`, runs the numeric audit
and builds the PDF.

## Reusing the measurement on another task

The quantities the paper recommends reporting need only two fitted models and a
set of sequences with measured outcomes. Given residual vectors `eA` and `eR` on
such a set, the slope and its components are

```python
import numpy as np
cov  = np.mean((eA - eA.mean()) * (eR - eR.mean()))
beta = cov / np.var(eA)          # error-transfer slope
```

Report `beta` next to held-out accuracy, and report the gain gap `G_A - G_R` in
assay units next to the unconfirmed fraction. With two assay replicates `Y1` and
`Y2`, the cross-replicate form in `code/51_noise_check.py` removes the
contribution of shared measurement noise.

## License

No license file is included. Add one before making the repository public.
