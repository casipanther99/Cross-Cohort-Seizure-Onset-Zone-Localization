# Atlas inputs and structural connectivity

`roi40.csv` defines the 40 ROI names and their six-group and five-group lobar assignments. `aal_to_roi40.csv` maps AAL volume intensities to these ROI indices. Index zero denotes an unassigned location.

Supply the anatomical files and BIDS root through the following options.

| CLI argument | Input |
|---|---|
| `--aal-volume` | `AAL116_WM.nii`, with intensities matching `aal_to_roi40.csv` |
| `--roi95-volume` | `Combined_Atlas.nii.gz`, the 95-region label volume |
| `--connectome` | NPZ containing `stline` and `labels`, built with the command below |
| `--bids-root` | The BIDS dataset containing the subjects and trials in the cohort JSON |

### Coordinate convention

The dataset metadata labels the electrode coordinates as ScanRAS. The analysis uses these values directly as MNI RAS coordinates in millimeters. The inverse NIfTI affine maps them to zero-based voxel indices.

For an empty AAL voxel, the preprocessor searches spheres with radii from 1 to 6 voxels. It uses the most frequent positive label in the first sphere with a match. The smallest label breaks ties.

For the 95-region atlas, a Gaussian-weighted vote uses a 1-mm sphere sampled on a 0.1-mm grid. The Gaussian standard deviation is 3 mm and the threshold for label zero is 0.90.

### Structural connectivity

The connectome builder reads the streamline matrix `stline` from an NPZ file. Column two of the MATLAB cell array `ROI95_in_atlas_sequence` defines the label order for both matrix axes. The builder preserves missing entries as NaN. When constructing the channel graph, the code fills each missing entry from its transpose if available.

```bash
python -m soz_transfer.preprocessing.connectome \
  --source data/raw/connectome95.npz \
  --sequence data/raw/ROI_95_atlas_index_in_atlas95_sequence.mat \
  --output data/processed/connectome.npz

python scripts/02_preprocess_d3.py \
  --bids-root data/raw/D3 \
  --aal-volume data/raw/AAL116_WM.nii \
  --roi95-volume data/raw/Combined_Atlas.nii.gz \
  --connectome data/processed/connectome.npz
```

Script `01_preprocess_d2.py` accepts the same arguments for D2. Cohort JSON keys are BIDS subject identifiers. Each value lists the included trial prefixes, without the `_ieeg.vhdr` suffix. `--subjects` selects a subset while preserving patient identifiers and the channel indices of the complete cohort.

Signals are read from the supplied bipolar rows. Labels and coordinates come from the minuend contact, whose metadata determines channel inclusion. Patient means use the trials in which each channel or channel pair is present.

See the [processed cohort schema](../README.md#processed-cohort-schema) for output fields. The channel index counts channels with known minuend metadata before ROI filtering.

### Signal processing

Each complete trial undergoes a 50-Hz notch filter (Q = 35) followed by a fourth-order zero-phase band-pass filter (0.1–80 Hz). Polyphase resampling yields 200-Hz signals. The preprocessor stores these signals in float32 before subtracting the trial mean. Feature extraction uses float64.

Functional connectivity uses magnitude-squared coherence at integer frequencies over consecutive 200-sample windows with a symmetric Hamming taper. The preprocessor rounds each trial matrix to float32 and averages available observations in float64. Graph inputs assign zero to unobserved functional pairs.
