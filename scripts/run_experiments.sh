#!/usr/bin/env bash
# Full experimental protocol for the paper. Edit the data paths, then:
#   bash scripts/run_experiments.sh
# Fast pass (deadline mode):  EPOCHS=8 SEEDS="0 1 2" ARCHS="resnet50" bash scripts/run_experiments.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}

CNMC=${CNMC:-"data/C-NMC_Leukemia/C-NMC 2019 (PKG)/C-NMC_training_data"}   # fold_0/1/2 with all/ and hem/
ALLIDB2=${ALLIDB2:-data/ALL_IDB2}                  # ImXXX_Y.tif files
ARIA=${ARIA:-data/ALL_Aria}                        # Original/{Benign,Early,Pre,Pro}
EPOCHS=${EPOCHS:-15}
SEEDS=${SEEDS:-"0 1 2 3 4"}
ARCHS=${ARCHS:-"resnet50 efficientnet_b0"}

members () { for s in $SEEDS; do printf "runs/%s_s%s " "$1" "$s"; done; }

# --- E1: leakage study -- patient-level vs image-level split on C-NMC ---------
for SPLIT in patient image; do
  for ARCH in $ARCHS; do
    for S in $SEEDS; do
      R=runs/cnmc_${SPLIT}_${ARCH}_s${S}
      [ -f "$R/model.pt" ] || $PY -m allpred.train --dataset cnmc --root "$CNMC" --split $SPLIT \
          --arch $ARCH --seed $S --epochs $EPOCHS --out "$R"
    done
    $PY -m allpred.evaluate --runs $(members cnmc_${SPLIT}_${ARCH}) \
        --out results/E1_cnmc_${SPLIT}_${ARCH}.json
  done
done

# --- E2: external validation (train C-NMC patient split -> other datasets) ----
for ARCH in $ARCHS; do
  if [ -d "$ALLIDB2" ]; then $PY -m allpred.evaluate --runs $(members cnmc_patient_${ARCH}) \
      --eval-dataset allidb2 --eval-root "$ALLIDB2" --out results/E2_cnmc_to_allidb2_${ARCH}.json
  else echo "[skip] ALL-IDB2 not found at $ALLIDB2"; fi
  if [ -d "$ARIA" ]; then $PY -m allpred.evaluate --runs $(members cnmc_patient_${ARCH}) \
      --eval-dataset aria --eval-root "$ARIA" --out results/E2_cnmc_to_aria_${ARCH}.json
  else echo "[skip] Aria PBS dataset not found at $ARIA"; fi
done

# --- E3: uncertainty (ensemble vs MC dropout) + selective referral ------------
ARCH0=$(echo $ARCHS | awk '{print $1}')
$PY -m allpred.evaluate --runs $(members cnmc_patient_${ARCH0}) --mc-passes 20 \
    --target-risk 0.02 --out results/E3_cnmc_uncertainty_${ARCH0}.json

# --- Tables + figure for the paper --------------------------------------------
$PY scripts/make_tables.py --results results --out paper/tables
echo "Done. Recompile paper/main.tex."
