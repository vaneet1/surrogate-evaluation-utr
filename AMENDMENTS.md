# Amendments to PROTOCOL.md (recorded 2026-11-23, before any run)

The protocol's tests, thresholds, and decision rules are unchanged. Three
implementation-level corrections, recorded here rather than edited into the
protocol silently:

1. **Split partition.** §3's percentages (A 20%, B "disjoint 20%", R "remaining
   80%") sum to more than 100%. Implemented partition of the random library:
   test 5% / A 20% / B 15% / R 60%. A keeps its protocol size; R remains 3× A.
2. **PERSIST-seq roles.** The public processed PERSIST data are small (GEO
   GSE173083 Table S1: 233 pooled constructs) — too few to train an oracle.
   Therefore: (a) the stability-oracle arm of Test 1's orthogonal check is stood
   down, as PROTOCOL §8.4 pre-authorizes (the naturalness arm carries it);
   (b) Test 3's second task uses mRNABench half-life (26,662 measured human
   transcripts) instead of PERSIST-seq — same property family (stability),
   workable scale. Test 3's threshold (V ≥ 0.35) is unchanged.
3. **Test 3 budgets.** On full-length transcripts the GA budget ladder is
   10³–10⁵ evaluations (compute-bound), not 10³–10⁶ as for 50-nt UTRs. The
   Test 3 pass bar applies at the largest budget run (10⁵).

## Addendum (2026-11-25, before any Test 3 result; thresholds unchanged)

4. **Test 3 data access.** The mrna-bench package requires Python ≥ 3.10 (this
   venv is 3.9), so 06 downloads the identical rnahl-human parquet directly
   from the mRNABench HuggingFace repo (morrislab/rnahl-saluki-human; path
   verified against the package source, rna_hl_human.py). 12,939 human
   transcripts loaded.
5. **Test 3 training parity.** First 06 attempt crashed (transformer member
   OOM on MPS at length 1024) after both CNNs sat at MSE ≈ 1.0 — 10 epochs at
   batch 512 is only ~50–190 gradient steps on these small sets, vs ~1900 on
   the main task. v2: R members cnn/kmerlin/cnn(seed 7), epochs 40 (A) / 30 (R)
   at batch 256, and the run now prints the HL reference R² against the same
   ≥ 0.5 gate before optimizing. No threshold changed.
