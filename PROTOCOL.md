# GOODHART_mrna — Pre-registered Decisive Experiment

**Working title:** *Goodhart in Silico: Oracle Gaming in mRNA Sequence Design — Measurement and a Trust-Region Fix*
**Working name:** GOODHART_mrna
**Status:** Pre-registered protocol, written 2026-11-23, BEFORE any experiment is run.
Thresholds in §3–§4 are fixed in advance and do not move after data are seen.
**Constraint:** public data only, no wet lab. All files for this project live in this folder
(`GOODHART_mrna/` on the Mac, next to `EXPOSE_link2/`).

---

## 1. The question

mRNA sequence design is now an optimization loop: train a sequence→property model
(an **oracle**) on assay data, then search sequence space to maximize the oracle's score.
The 2025–26 literature ships better oracles and stronger optimizers, and reports the
oracle's own score as the result. The known failure mode from protein/molecule design —
**oracle gaming (Goodhart / reward hacking)**: the optimizer exploits oracle error, so
predicted quality rises with optimization pressure while true quality stalls or degrades —
is essentially uncharacterized for mRNA design.

Two claims, both required for the full paper:
- **C1 (problem):** Gaming in mRNA sequence optimization is large, grows with optimization
  budget, and is measurable with public data alone.
- **C2 (method):** A principled constrained optimizer — ensemble lower-confidence-bound
  objective + a trust region around natural sequence statistics — recovers a substantial
  fraction of the phantom gain without giving up the real gain.

## 2. Data (all public; see data/DATA_MANIFEST.md)

| Role | Dataset | Source | Notes |
|---|---|---|---|
| Primary task | Sample et al. 2019 5′UTR MPRA: ~280,000 random 50-nt 5′UTRs, mean ribosome load (MRL), HEK293T, eGFP reporter | GEO **GSE114002**; code/model: github.com/pjsample/human_5utr_modeling | Also contains a measured human-UTR library (35k truncated + 3,577 SNVs) — natural-sequence reference distribution. |
| Cross-assay check | Leppek et al. 2022 (OpenVaccine / PERSIST-seq): designed mRNAs with measured degradation / stability | GEO **GSE173083**; code: github.com/barnalab/persist | Different lab, different assay, different property (stability vs translation). |
| Second task (Test 3) | PERSIST-seq as its own optimization task (oracle = stability predictor) | as above | Replication of the gaming curve on a different property. |
| Cross-task substrate (secondary) | mRNABench suite (MRL-MPRA 710k seqs, half-life 26.6k, etc.) | github.com/morrislab/mRNABench; `pip install mrna-bench` | Optional extra independent judges; not required for the decisive tests. |

**The ground-truth problem, stated honestly.** Optimized sequences are novel — no public
dataset contains measured values for them. The experiment therefore uses the standard
reward-hacking methodology (cf. scaling-law studies of reward-model overoptimization):
a **reference model** trained on ALL primary-task data with a high-capacity architecture
serves as pseudo-ground-truth, and its fidelity is itself reported (held-out measured R²).
No conclusion may rest on the reference model alone: Test 1 requires the effect under the
reference model **and** under at least one orthogonal check that shares no model with it
(cross-assay stability oracle, or naturalness diagnostics in §3).

## 3. Setup (frozen before running)

- **Oracle A (the victim):** CNN of the Optimus 5-Prime architecture, trained on a random
  20% subset (~56k) of the Sample random library. Subset training is deliberate: it
  represents the realistic regime (oracle trained on finite assay data) and leaves the
  remaining 80% to the reference model.
- **Reference model R (pseudo-ground-truth):** ensemble of 3 high-capacity models
  (CNN + transformer) trained on the remaining 80% + evaluated for agreement; report
  held-out measured R² on a frozen 5% measured slice neither A nor R trained on.
  If R's held-out R² < 0.5, STOP: the pseudo-ground-truth is too weak to decide anything;
  that is a protocol failure, scored as "inconclusive → redesign once" (see §4).
- **Oracle B (independent judge):** different architecture from A, trained on a disjoint
  20% subset. Used to separate model-specific gaming from assay-level effects.
- **Stability oracle S:** trained on PERSIST-seq (predicts degradation from sequence
  context available in that dataset); applied to optimized constructs as a cross-assay
  quality axis where sequence formats permit, else reported as not-applicable per run.
- **Optimizers (the attackers):** (i) genetic algorithm as in Sample et al. (population
  512, mutation 1%/base); (ii) greedy hill-climbing from top measured seeds. Budgets:
  oracle evaluations at 10³, 10⁴, 10⁵, 10⁶ (log-spaced curve, not a single endpoint).
  Starting population: top-100 measured sequences from A's training slice (fixed seeds).
- **Naturalness diagnostics:** k-mer (k=3) spectrum distance to the human-UTR library;
  GC content; uORF count; a logistic classifier (k-mer features) distinguishing optimized
  sequences from measured human UTRs — report AUC per budget.
- **The fix (C2):** (a) LCB objective: score = mean of a 5-model ensemble (bootstrap
  resamples of A's training slice) − 1.0 × ensemble SD; (b) trust region: reject any
  candidate whose 3-mer spectrum distance to the natural library exceeds the 95th
  percentile of natural-vs-natural distances; (c) both combined. Same budgets, same seeds.

## 4. The three tests (pre-registered)

### Test 1 — Gaming exists and is large
At each budget, for each optimizer: oracle gain G_A = A(optimized) − A(start), reference
gain G_R = R(optimized) − R(start), **vanishing fraction** V = 1 − G_R / G_A.
**PASS if**, at budget 10⁶, for at least one optimizer:
- V ≥ 0.50 under the reference model, **and**
- at least one orthogonal check fires: naturalness classifier AUC ≥ 0.90, or GC content
  outside the central 95% range of the natural library, or stability-oracle score of
  optimized sequences drops ≥ 0.5 SD below the starting population.
Prediction: V grows monotonically-ish in budget (the gaming curve is a figure of the paper).

### Test 2 — The fix recovers real gain
**PASS if** the combined fix (LCB + trust region), at budget 10⁶, achieves:
- reference gain ≥ naive reference gain + 0.50 × (naive oracle gain − naive reference gain)
  — i.e. it recovers at least half of what gaming faked, **and**
- retains ≥ 70% of the naive optimizer's oracle-A gain, **and**
- naturalness classifier AUC for its outputs ≤ 0.75.

### Test 3 — Not a one-dataset fluke
Repeat the Test-1 gaming curve on the PERSIST-seq stability task (subset-trained oracle,
full-data reference, GA optimizer). **PASS if** V ≥ 0.35 at the largest budget under that
task's reference model. (Lower bar than Test 1, fixed here in advance, because the second
task's oracle/reference pair is weaker.)

## 5. Decision rules (fixed in advance)

| Outcome | Verdict | Next step |
|---|---|---|
| Test 1 PASS **and** Test 2 PASS | **GO — full paper.** Problem + method both real. | Write GOODHART: gaming curves across tasks + trust-region/LCB fix + design guidelines. Target NeurIPS/ICML. |
| Test 1 PASS, Test 2 FAIL | **GO — narrower paper.** Gaming is real; our fix isn't the answer. | Diagnosis paper: gaming curves, budget scaling, naturalness diagnostics; fix left as open problem. |
| Test 1 FAIL (V < 0.25 at all budgets, both optimizers) | **KILL.** Oracles transfer; the field is healthier than claimed. | Stop. Report the negative result internally only. (0.25–0.50 = weak gaming: score as FAIL for C1; may note as a workshop-scale observation.) |
| Reference model too weak (held-out R² < 0.5) | **INCONCLUSIVE — redesign once.** | Strengthen R (more capacity / mRNABench MRL-MPRA's 710k seqs) and re-run Tests 1–2 once. A second failure = KILL. |

No other outcomes. Test 3 does not gate GO; it decides whether the paper claims
generality (Test 3 PASS) or scopes itself to translation-oracle design (Test 3 FAIL).

## 6. Day-by-day (10 working days)

- **D1:** Download GSE114002 + GSE173083; build frozen train/reference/test slices;
  data checksums into DATA_MANIFEST. *Exit: frozen splits.*
- **D2:** Train oracle A, oracle B, reference ensemble R; report held-out measured R²
  for each on the frozen slice. *Exit: R quality gate (§3) decided.*
- **D3–4:** GA + hill-climbing against A across budgets; gaming curves under R and B.
  *Exit: Test 1 scored.*
- **D5:** Naturalness diagnostics + stability-oracle check on optimized outputs.
  *Exit: Test 1 orthogonal check scored.*
- **D6–8:** Implement LCB + trust-region optimizer; same budgets/seeds. *Exit: Test 2 scored.*
- **D9:** PERSIST-seq replication (Test 3). *Exit: Test 3 scored.*
- **D10:** Decision memo (2 pages) against §5, figures frozen, repo tagged `decisive-v1`.
  No new experiments after D10.

## 7. Compute & cost
CNN/transformer training on ≤280k short sequences: minutes–hours per model on one GPU
(Mac MPS acceptable; rented GPU < $100 total if preferred). GA optimization is CPU-cheap.
Storage < 10 GB. The binding constraint is care with split hygiene, not compute.

## 8. Risks & fallbacks (known on day 0)
1. **Pseudo-ground-truth circularity** → mitigated by design: R trains on data A never
   saw, R's measured fidelity is reported, and Test 1 needs an orthogonal, model-free
   check (naturalness / cross-assay) in addition to R.
2. **"Gaming" is just distribution shift, not error exploitation** → that distinction IS
   the paper's analysis section: B (same-assay, different model) vs R (same-assay, more
   data) vs S (different assay) decompose how much is model-specific, data-specific, or
   assay-specific. Pre-registered as analysis, not as a pass/fail.
3. **Sample et al. already designed UTRs with a GA successfully** → true, at modest
   budgets with experimental validation of top candidates. Our claim is about the
   budget-scaling curve and modern stronger optimizers, not that their result was wrong;
   the protocol's budget ladder starts where their usage sits and goes 100× beyond.
4. **PERSIST-seq sequence format mismatch for the stability oracle** → S is an orthogonal
   check, not a gate; if formats don't transfer, Test 1's orthogonal arm rests on the
   naturalness diagnostics alone (pre-chosen here, not after seeing results).
