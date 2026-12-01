# Leakage-aware, uncertainty-aware detection of acute lymphoblastic leukaemia

Code for the paper *"Beyond Leaky Benchmarks: Patient-Level Evaluation and Uncertainty-Aware Triage for Acute Lymphoblastic Leukaemia Detection"* (Adekunle Precious Oreoluwa), submitted to W3PHIAI-27, the 11th International Workshop on Health Intelligence at AAAI-27. The paper is in [paper/main.pdf](paper/main.pdf).

## Motivation
Published deep-learning classifiers for acute lymphoblastic leukaemia (ALL) in blood-smear images often report 98–100% accuracy. Most of them split small datasets **per image**, so cells from the same patient appear in both training and test data. This project measures what that leakage does, and uses calibrated uncertainty to decide when a model should hand a case to a haematologist.

## Results (C-NMC 2019: 10,625 cells, 72 subjects; 3-member ResNet-50 ensemble)

| Protocol | Balanced acc. [95% CI] | AUC | Cells auto-reported at 2% target error |
|---|---|---|---|
| Image-level split (leaky) | 94.5% [92.2, 96.1] | 0.989 | **75.1%** |
| Patient-level split (11 unseen test subjects) | 92.5% [90.7, 95.7] | 0.982 | **36.1%** |

- **Leakage barely changes accuracy (about 2 points), but it roughly doubles how much work the model appears able to automate safely.**
- Under the honest patient-level protocol, the triage workflow auto-reports 36.1% of cells with **0.15% error**. The cells it refers to a human contain **99.3% of all errors**.
- Temperature scaling fitted on a small subject-disjoint validation set *worsened* calibration (ECE 0.018 → 0.064). A deep ensemble beat single-model MC dropout for selective prediction (AURC 0.0140 vs 0.0242).

Confidence intervals come from bootstrapping over **subjects**, not images. Every number in the paper is generated from `results/*.json` by `scripts/make_tables.py`.

## Design
```
allpred/
  data.py          dataset indexers (C-NMC, ALL-IDB2, Aria PBS); patient- vs image-level
                   stratified splits; automatic check that no patient is shared between splits
  models.py        torchvision backbones with a dropout head; MC-dropout mode (BatchNorm frozen)
  train.py         trains one ensemble member (AdamW, one-cycle LR, class weighting, AMP on CUDA)
  evaluate.py      ensemble / MC-dropout inference, temperature scaling, ECE / Brier / AURC,
                   subject-level bootstrap CIs, validation-frozen referral thresholds
  uncertainty.py   calibration and uncertainty maths (entropy, mutual information, risk-coverage)
  metrics.py       classification metrics and grouped bootstrap
  triage.py        auditable human-in-the-loop workflow:
                   quality check -> classify -> uncertainty gate -> report or refer (JSON + Markdown)
scripts/
  run_experiments.sh   full protocol: leakage study, external validation, uncertainty
  make_tables.py       results/*.json -> LaTeX tables + risk-coverage figure
  make_synthetic.py    synthetic cell images for a quick end-to-end test
results/           evaluation outputs behind the paper's tables
paper/             LaTeX source (AAAI-27 template), bibliography, generated tables, PDF
literature/        annotated review of 15 related papers
```

Key design choices:
- **No silent leakage.** Splits are grouped by subject and stratified by label, and `leakage_report()` checks that splits are disjoint before training starts.
- **Thresholds are never tuned on test data.** The referral threshold is chosen on validation data for a target risk, then frozen.
- **Reproducible.** Split seeds are fixed across ensemble members, each split is saved as `split.csv`, and tables are generated from the results files rather than typed in by hand.
- **The model never makes a final decision.** The triage workflow is rule-based and fully logged, and every output is routed to a human, either as a draft report or as a referral.

## Usage
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# quick end-to-end test on synthetic images (no downloads, about 1 minute)
.venv/bin/python scripts/make_synthetic.py data_synthetic
.venv/bin/python -m allpred.train --dataset cnmc --root data_synthetic/cnmc --arch resnet18 \
    --no-pretrained --epochs 2 --batch-size 16 --workers 0 --out runs/smoke_s0
.venv/bin/python -m allpred.evaluate --runs runs/smoke_s0 --workers 0 --out results_smoke/smoke.json

# full experiments (after downloading the data, see below)
EPOCHS=8 SEEDS="0 1 2" ARCHS="resnet50" bash scripts/run_experiments.sh

# triage report for new cell images
.venv/bin/python -m allpred.triage \
    --calibration results/E3_cnmc_uncertainty_resnet50.calibration.json \
    --images path/to/cells/*.bmp --out reports/triage
```

## Data (not included; download separately)
| Dataset | Role | Expected layout |
|---|---|---|
| C-NMC 2019 (TCIA) | training + internal test | `data/C-NMC_Leukemia/C-NMC 2019 (PKG)/C-NMC_training_data/fold_*/{all,hem}/UID_*.bmp` |
| ALL-IDB2 | external test (future work) | `data/ALL_IDB2/ImXXX_Y.tif` |
| Aria ALL PBS (Kaggle) | external test (future work) | `data/ALL_Aria/Original/{Benign,Early,Pre,Pro}/*` |

## Limitations
- The patient-level test set has only 11 subjects, so the confidence intervals are wide.
- One backbone, three seeds and eight epochs were used, because of limited compute (Apple-silicon laptop).
- External validation is implemented but has not yet been run.

*Research prototype for decision support only. Not a medical device.*
