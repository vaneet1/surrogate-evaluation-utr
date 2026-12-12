#!/usr/bin/env bash
# GOODHART_mrna — download all public data into data/raw/. Idempotent.
# Sources verified 2026-11-23 (see data/DATA_MANIFEST.md).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw/geo data/raw/repos

# --- Sample et al. 2019, GSE114002: RAW.tar holds per-library count CSVs ---
# GSM3130435/36 egfp_unmod_1/2 = main random 50-nt 5'UTR library (replicates)
# GSM3130443 designed_library = human 5'UTR library (natural reference)
if [ ! -f data/raw/geo/GSE114002_RAW.tar ]; then
  curl -L -o data/raw/geo/GSE114002_RAW.tar \
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE114nnn/GSE114002/suppl/GSE114002_RAW.tar"
fi
tar -xf data/raw/geo/GSE114002_RAW.tar -C data/raw/geo/

# --- Leppek et al. 2022, GSE173083: Table S1 (233 pooled constructs) ---
curl -L -o "data/raw/geo/GSE173083_Table_S1.xlsx" \
  "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE173nnn/GSE173083/suppl/GSE173083_Table_S1_-_Attributes_for_pooled_233_sequences.xlsx" || \
  echo "WARN: Table S1 download failed (optional; see AMENDMENTS.md)"

# --- Reference code repos (architecture reference only; not data) ---
[ -d data/raw/repos/human_5utr_modeling ] || \
  git clone --depth 1 https://github.com/pjsample/human_5utr_modeling data/raw/repos/human_5utr_modeling
[ -d data/raw/repos/persist ] || \
  git clone --depth 1 https://github.com/barnalab/persist data/raw/repos/persist

echo "Downloads complete:"
ls -la data/raw/geo/
