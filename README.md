# Selective Adaptation of a Shared Graph Model for Cross-Cohort Seizure-Onset-Zone Localization

This repository evaluates how a multilayer graph convolutional network (MGCN) transfers across cohorts for seizure onset zone (SOZ) localization from stereo-EEG. The model learns from resting-state recordings in D1. Two external cohorts test how selective fine-tuning affects patient-level AUPRC.

To regenerate the [figures and tables](#figures-and-tables), install the package and use the included results. To train the model or repeat the transfer experiments, start with [data preparation](data/README.md).

## Contents

| Directory | Contents |
|---|---|
| `src/soz_transfer/` | Signal processing and model evaluation, including training and statistical analysis |
| `configs/` | Seeds and training configurations |
| `checkpoints/` | D1 source ensembles |
| `data/atlas/` | ROI definitions and lobar assignments |
| `data/cohort/` | Included BIDS subjects and trial identifiers |
| `results/` | Patient-level or model-level analysis tables and statistical summaries |
| `figures/` | Figure and table scripts |
| `tests/` | Synthetic numerical and workflow tests |

## Installation

Python 3.11 or newer is required. The supplied environment pins the numerical dependencies used for the reported results. Run the following commands from the repository root.

```bash
conda env create -f environment.yml
conda activate soz-transfer
python -m pip install -e . --no-deps
```

The figure scripts select Arial by family name. Install Arial in the plotting environment to embed that font in PDF output.

## Data

| Cohort | Source | Local input |
|---|---|---|
| D1 | HUP & MNI normative iEEG data, Bernabei et al., *Brain* (2022), doi:10.1093/brain/awab480 | `data/raw/D1/`, in the [D1 MATLAB format](data/README.md#d1-matlab-input-directory) |
| D2 | OpenNeuro ds005169, doi:10.18112/openneuro.ds005169.v1.0.0 | BIDS root at `data/raw/D2/` |
| D3 | OpenNeuro ds006519, doi:10.18112/openneuro.ds006519.v1.0.0 | BIDS root at `data/raw/D3/` |

[Data preparation](data/README.md) specifies the D1 input format and the supplied anatomical resources. Target preprocessing writes `data/processed/D2.npz` and `data/processed/D3.npz`. Training outputs reside in `runs/`. Git excludes local datasets and run outputs.

D2 and D3 share one participant. Each target cohort is analyzed separately. D2 has 15 evaluable patients out of 18 and D3 has 12 out of 17. Update analyses include all 180 and 170 patient–seed fits, respectively. See [cohort counts](results/performance/cohort_summary.csv).

## Method definitions

**AUPRC** is the average precision across channels for one held-out patient, with SOZ as the positive class. The calculation uses `sklearn.metrics.average_precision_score` and requires both channel classes. Each seed contributes the mean across evaluable patients. The reported AUPRC is the mean ± sample SD across seeds 42–51. The chance reference is the mean fraction of SOZ channels across evaluable patients.

**Relative power** is Welch power in 1–80 Hz divided by total Welch power. Feature extraction uses `nperseg=min(256, T)` at 200 Hz. The model uses the following feature order.

```text
relative_power, peak_frequency, spectral_entropy, spectral_centroid,
spectral_bandwidth, hjorth_activity, hjorth_mobility, zero_crossing_rate
```

| MGCN module | Function |
|---|---|
| W1 | First graph convolution |
| W2 | Second graph convolution |
| P | Projection |
| C1 | First classifier layer |
| C2 | Output classifier layer |

The projection layer P combines eight channel features with 32 graph-embedding values. Each source ensemble contains five members.

Each outer split holds out one target patient. Three-fold validation on the remaining patients selects the learning rate and training duration for each candidate mask. SF compares 603 partial masks. FTall uses one full mask with the same hyperparameter grid.

Random masks select a fraction of the eligible rows or columns. Each matrix or block has three draws per fraction (`1/8`, `1/4`, `1/2`). Row masks include the corresponding biases.

| Arm | Definition |
|---|---|
| S0 | D1 MGCN applied directly with its source scaler and graph templates |
| SF | Selective fine-tuning with a partial mask chosen by inner validation |
| FTall | Fine-tuning of all five MGCN modules, with nested hyperparameter selection |
| T0 | MGCN trained on target adaptation patients |
| M0 | Channel-feature MLP trained on target adaptation patients |
| P0 | MGCN trained on pooled source and target data. The D1 folds come from `checkpoints/source_fixed.pt` |
| RF_S | Source random forest, fitted once with seed 9001 and D1 patient groups defined by seed 42, then evaluated across all target seeds |
| RF_T | Random forest fitted on target adaptation patients |

The P0 source folds and the single RF_S fit are specified in `configs/baselines.yaml`.

## Reproduction

The commands below run from the repository root. The anatomical inputs are specified in [data/atlas/README.md](data/atlas/README.md). The example limits CPU execution to one numerical thread.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""

python -m soz_transfer.preprocessing.connectome \
  --source data/raw/connectome95.npz \
  --sequence data/raw/ROI_95_atlas_index_in_atlas95_sequence.mat \
  --output data/processed/connectome.npz

python scripts/01_preprocess_d2.py \
  --bids-root data/raw/D2 \
  --aal-volume data/raw/AAL116_WM.nii \
  --roi95-volume data/raw/Combined_Atlas.nii.gz \
  --connectome data/processed/connectome.npz

python scripts/02_preprocess_d3.py \
  --bids-root data/raw/D3 \
  --aal-volume data/raw/AAL116_WM.nii \
  --roi95-volume data/raw/Combined_Atlas.nii.gz \
  --connectome data/processed/connectome.npz

python scripts/03_train_source_d1.py --d1-dir data/raw/D1

python scripts/04_run_transfer.py --dataset D2 --d1-dir data/raw/D1 \
  --connectome data/processed/connectome.npz --workers 1
python scripts/04_run_transfer.py --dataset D3 --d1-dir data/raw/D1 \
  --connectome data/processed/connectome.npz --workers 1

python scripts/05_run_analyses.py --d1-dir data/raw/D1
python scripts/06_run_stats.py
```

### Workflow and outputs

| Step | What the script does |
|---|---|
| 01–02 | Process each stimulation trial and average observations within patients. |
| 03 | Train five ensemble members per seed with early stopping. |
| 04 | Evaluate candidate configurations in each outer split. This step takes the most time. |
| 05 | Analyze the fitted models and estimate feature associations by patient bootstrap. |
| 06 | Fit mixed models and run 10,000 ROI permutations per edge comparison. |

Script 03 writes `source_seed42.pt` through `source_seed51.pt`. To reuse the [supplied checkpoints](checkpoints/README.md), skip step 03 after preparing the data.

Script 04 saves predictions for all eight methods and the adapted model parameters. Each fit also records the inner scores and selected configuration. A rerun skips fits that already have a prediction file.

To load `data/processed/D1.npz` in step 05, omit `--d1-dir`. This file follows the target NPZ schema and stores D1 features in float64.

In step 06, `lmm_converged` records whether the optimizer converged for each mixed-model contrast. Each node neutralization contrast uses 5,000 paired patient bootstrap draws with the generator reset to seed 2026.

## Figures and tables

Run these commands directly with the included results to regenerate the plots without training. The scripts reproduce the analyses and panel numbering. Typography and manual layout adjustments can differ from the manuscript PDF.

```bash
python figures/fig2_transfer_performance.py
python figures/fig3_regional_representation.py
python figures/fig4_parameter_adaptation.py
python figures/fig5_edge_contributions.py
python figures/fig6_relative_power.py
python figures/supp_figures.py
python figures/tables.py
```

The scripts write vector plots (SVG and PDF) and CSV tables to `figures/output/`. Change the destination with `--output`. Use `--results` and `--atlas` to select input directories. The atlas file `data/atlas/roi40.csv` supplies anatomical labels.

| Element | Script | Inputs under `results/` |
|---|---|---|
| Fig. 1 | `figures/fig1_architecture/Fig1_matrix.svg` | Static architecture schematic |
| Fig. 2 | `figures/fig2_transfer_performance.py` | `performance/patient_seed_ap.csv`, `performance/summary.csv`, `stats/performance_contrasts.json` |
| Fig. 3 | `figures/fig3_regional_representation.py` | `attribution/input_substitution.csv`, `attribution/patient_roi_category_means.csv`, `attribution/lobe_sign_agreement.csv`, `performance/roi_soz_share.csv`, `performance/dominant_soz_lobe.csv`, `performance/lobar_enrichment.csv`, `stats/regional_representation.json` |
| Fig. 4 | `figures/fig4_parameter_adaptation.py` | `adaptation/tensor_updates.csv`, `adaptation/inner_family_comparison.csv`, `adaptation/fits.csv`, `adaptation/qualified_columns.csv`, `adaptation/column_consistency.csv` |
| Fig. 5 | `figures/fig5_edge_contributions.py` | `stats/edge_means.csv`, `stats/edge_comparisons.json`, `performance/roi_soz_share.csv` |
| Fig. 6 | `figures/fig6_relative_power.py` | `attribution/signal_differences.csv`, `attribution/feature_sensitivity.csv`, `attribution/logistic_directions.csv`, `adaptation/column_reversion.csv`, `stats/signal_gain.json`, `stats/column_reversion.csv` |
| Fig. S1 | `figures/supp_figures.py` | `performance/patient_seed_ap.csv`, `stats/supplementary_contrasts.json` |
| Fig. S2 | `figures/supp_figures.py` | `attribution/node_patient_ap.csv`, `stats/node_neutralisation.json` |
| Fig. S3 | `figures/supp_figures.py` | `adaptation/projection_blocks.csv` |
| Table I | `figures/tables.py` | Six lobe groups from `data/atlas/roi40.csv` |
| Table II A | `figures/tables.py` | `adaptation/masks.csv` |
| Table II B–C | `figures/tables.py` | `configs/source_d1.yaml`, `configs/finetune_grid.yaml`, `configs/baselines.yaml` |

Table I uses six groups. Fig. 3d–e pool occipital and parietal/central ROIs. Table II is exported as three CSV files. All neural models use full-batch Adam with weighted cross-entropy. The SOZ class weight is the training ratio of non-SOZ to SOZ channels.

Fig. S1 uses the same ΔAUPRC metric as Fig. 2b,d. The stars refer to FDR-adjusted mixed-model tests. Cohen’s d_z remains available in the contrast JSON. The node neutralization analysis compares the full ensemble with the member whose validation fold included the patient. The script retains this diagnostic as Fig. S2 for earlier manuscript versions. In Fig. S3 and Fig. 4a, the upper axis counts fits with positive member-mean updates. Fig. S1 and Fig. S3 are single-column plots. Older exploratory plots remain available separately via `figures/additional_analyses.py`.

### Reading the reported values

* Fig. 4b compares the best inner-validation AUPRC allowing graph updates with the best score for projection-only updates within each fit. The median difference was −0.003 in D2 and −0.047 in D3. These are validation contrasts.
* Fig. 6a uses D1 SD units. In `signal_differences.csv`, average `diff` for feature 0 to obtain −0.034 in D2 and 0.711 in D3. Averaging `diff * sd` recovers the raw differences reported in the text (−0.003 and 0.064).
* Fig. 6d displays all three cohorts. Its coefficients use within-cohort standardization.

## Tests

```bash
python -m pytest -q tests
```

The figure tests check exports against the included results. Synthetic cohorts exercise the full transfer workflow and its statistical analyses.

## Citation

Citation metadata is provided in [CITATION.cff](CITATION.cff). The MGCN conference paper is Pan et al., “Graph Priors Improve Seizure Onset Zone Identification in a Graph Convolutional Network of StereoEEG,” *AIiH 2026*, pp. 79–93, doi:10.1007/978-3-032-35387-0_6.
