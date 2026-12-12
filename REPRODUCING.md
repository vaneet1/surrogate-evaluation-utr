# Reproducing the tables and figures

Environment
-----------
Python 3.10, `pip install -r requirements.txt`, plus PyTorch (CPU build is
sufficient). `bash download_data.sh` fetches the raw inputs, which are not
included here: the Sample et al. GEO records (random and designed 5'UTR
libraries) and the UniPROBE/PBM 8-mer tables for the eight transcription
factors. Nothing else is required.

Pipeline, in order
------------------
25, 26   build the 5'UTR splits and fit the evaluator ensemble
40, 60   exact-landscape sweep over the configuration grid  -> sweep_exact_v2.csv, sweep_extra.csv
42, 51, 52  accuracy ladder on the two reporter libraries   -> tab_noise.csv, tab_starts.csv
53, 54   port the released design checkpoint, calibrate between experiments
58       evaluator controls, candidate overlap, measurement audit -> parts/
59, 64   sampling study; 64 adds the unassisted sample mean on identical draws -> parts_base/
61       mCherry ladder
63       pool overlap across all tasks
65       audit protocol on the measured campaign designs
73       accuracy ladder on fully observed landscapes       -> parts_ladder/
74       the same ladder with reverse-complement-grouped splits -> parts_ladder_grp/
55       consolidates everything into the tab_*.csv files the paper reports

Each numbered step takes `--job i` and writes one file per job; `--list` prints
the job table. Seeds are fixed in the scripts, so a job reproduces exactly on a
given machine.

Which script produces which table
---------------------------------
Table 1, 2   42, 51, 61 -> tab_ladder_v2.csv, tab_mcherry.csv
Table 3      73 -> sweep_ladder_exact.csv  (74 -> sweep_ladder_grouped.csv for the grouped-split check)
Table 4      55 from sweep_exact_v2.csv + sweep_extra.csv
Table 5      58 -> sweep_controls.csv
Table 6      55 -> tab_utr_budget.csv
Table 7      64 -> sweep_audit_base.csv, restricted to pools with n_distinct > 1
Table 8, 9   54 -> tab_campaign_v2.csv
Table 10     65 -> sweep_campaign_audit.csv
Figures 1-6  56 (pgfplots sources), rendered to TIFF at 1950 px / 300 dpi

Configuration grid
------------------
Ten landscapes: NK with K in {2,4} over binary sequences of length 24, and the
8-mer tables for CRX, SIX6, ARX, BCL6, EGR2, FOXC1, GFI1, HOXD13. Three split
seeds for the NK tasks and for CRX and SIX6, two for the remaining six. Two
searches (genetic algorithm, hill climbing) at budgets 1e3, 1e4, 1e5. That is
24 task-and-split clusters and 144 cells, of which 133 clear the claimed-gain
floor and enter the reported statistics.

The NK landscapes are generated inside `40_shared_error_sweep.py:nk_landscape`
from `numpy.random.default_rng(1000 + split_seed)`, so the interaction tables
are determined by that seed and the code rather than shipped separately.

Platform note
-------------
The landscape sweep (40, 60) reproduces bit-for-bit across macOS and Linux. The
controls and sampling studies (58, 59, 64) are deterministic on a given machine
but land on different optimized pools across the two platforms. On pools holding
more than one distinct sequence the two executions agree to 0.002 on the headline
error; they disagree only on collapsed pools, where every estimator is at the
precision of the arithmetic.
