# Data inputs

| Cohort | Source and reference | Location |
|---|---|---|
| D1 | HUP & MNI normative iEEG data. Bernabei et al., “Normative intracranial EEG maps epileptogenic tissues in focal epilepsy,” *Brain* 145(6), 1949–1961 (2022), doi:10.1093/brain/awab480 | `data/raw/D1/` |
| D2 | OpenNeuro ds005169, doi:10.18112/openneuro.ds005169.v1.0.0 | `data/raw/D2/`, the BIDS dataset root |
| D3 | OpenNeuro ds006519, doi:10.18112/openneuro.ds006519.v1.0.0 | `data/raw/D3/`, the BIDS dataset root |

The source recordings are resting-state segments. Target trials involve visual-percept reporting at rest (D2) or sustained voluntary movement (D3). Target subjects and trial prefixes are selected by `data/cohort/D2_cohort.json` and `data/cohort/D3_cohort.json`.
Because identical T1-weighted MRI scans were shared by sub-14/sub-15 and sub-17/sub-18 in D2, and by sub-15/sub-16 and sub-20/sub-21/sub-22/sub-23 in D3, we retained sub-15 and sub-17 in D2 and sub-15 and sub-23 in D3 for analysis.

## D1 MATLAB input directory

`soz_transfer.io.load_d1` reads the following files from `--d1-dir`. Arrays share the original concatenated channel order. Let N denote the number of channels before filtering.

| Filename | MATLAB variable | Shape and interpretation |
|---|---|---|
| `node_features_d1.mat` | `X_feat` | N × 8 unstandardized features in `FEATURE_NAMES` order |
| `all_abnormal_ch_binary.mat` | `all_abnormal_ch` | N binary SOZ labels |
| `patient_id.mat` | `all_pts` | N integer patient identifiers, starting at 1 |
| `allchan_40roi_atlas_index.mat` | `new_roi` | N ROI-40 identifiers. Zero marks channels outside the atlas |
| `strict_label_mask.mat` | `mask_allchan` | N Boolean entries selecting channels with valid labels |
| `allchan_95roi_atlas_index.mat` | `labels` | N structural-atlas labels |
| `structural_connectivity_95roi.mat` | `stru_conn_allchan_stline` | N × N structural connectivity. NaN denotes missing entries |
| `all_adj_coh_delta_May25.mat` | `all_pt_adj` | 1 × patients MATLAB cell array of channel-by-channel FC matrices |
| `all_adj_coh_theta_May25.mat` | `all_pt_adj` | Same layout for theta FC |
| `all_adj_coh_alpha_May25.mat` | `all_pt_adj` | Same layout for alpha FC |
| `all_adj_coh_beta_May25.mat` | `all_pt_adj` | Same layout for beta FC |
| `all_adj_coh_gamma_May25.mat` | `all_pt_adj` | Same layout for gamma FC |

Cell position p contains patient p's matrix in that patient's original channel order. The loader retains channels with `new_roi > 0` and `mask_allchan == True`, applying the same selection to every aligned input. D1 `channel_index` is the zero-based position before selection. The retained cohort contains 154 patients and 2,414 channels, including 246 SOZ channels.

The public D1 signals are 1-minute segments at 200 Hz after 60-Hz notch and 0.5–80-Hz band-pass filtering. Feature values in `X_feat` precede training-fold standardization. The eight feature definitions are implemented in `soz_transfer.features`.

## Target BIDS inputs

Each BIDS root supplies BrainVision recordings with channel metadata and electrode coordinates. Cohort JSON values are trial prefixes, including run identifiers where present. The command-line `--subjects` option selects a subset while preserving the full cohort's patient identifiers.

The preprocessors read bipolar signals and use the minuend contact's label and coordinate. Notch filtering uses 50 Hz and Q 35. Fourth-order zero-phase 0.1–80-Hz filtering precedes resampling to 200 Hz. Channel features are averaged over available trials within each patient.

## Atlas and structural connectivity

[Atlas inputs and construction](atlas/README.md) specifies the user-supplied NIfTI volumes and connectome table. The CSV files in `data/atlas/` define the 40 ROIs and their lobar assignments. Place the anatomical input files under `data/raw/` and build `data/processed/connectome.npz` with the command in that guide.

## Processed cohort schema

Scripts 01 and 02 write compressed NPZ files. The table lists the arrays that `soz_transfer.io.load_cohort` reads.

| Key | Contents |
|---|---|
| `x` | Channel × 8 unstandardized patient-mean features |
| `y` | Binary channel SOZ labels |
| `pid` | Patient identifiers aligned to channels |
| `roi` | ROI-40 identifiers in 1–40 |
| `channel_index` | One-based target channel position before ROI filtering |
| `subjects` | Ordered BIDS subject identifiers |
| `sc` | Channel × channel structural connectivity |
| `roi95` | Structural-atlas labels aligned to channels |
| `fc_<band>_<patient>` | Patient-specific channel × channel FC matrix |

The `<band>` field accepts `delta`, `theta`, `alpha`, `beta`, and `gamma`. Each source ensemble member fits its own scaler on its training channels. The target files store unstandardized features. Prediction applies the selected model’s scaler.

For script 05, pass the D1 MATLAB directory with `--d1-dir` or supply `data/processed/D1.npz`. The D1 archive uses the same schema with zero-based source channel indices and float64 features.
