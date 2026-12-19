import argparse
from pathlib import Path
import json

import numpy as np

from ..features import channel_features
from ..io import ROOT, load_connectome
from .atlas import AtlasMapper
from .brainvision import read_header, read_bipolar, read_tsv
from .connectivity import BANDS, segment_fft, coherence_bands, session_mean
from .connectome import structural_connectivity
from .temporal import temporal_preprocess, center_trial


def read_cohort(path):
    with Path(path).open() as handle:
        cohort = json.load(handle)
    for subject, trials in cohort.items():
        if not subject.startswith('sub-') or not trials or len(trials) != len(set(trials)):
            raise ValueError('Cohort entries require a BIDS subject and distinct trial identifiers')
        for trial in trials:
            if not trial.startswith(subject + '_') or '/' in trial or '\\' in trial:
                raise ValueError(f'Invalid BIDS trial identifier: {trial}')
    return cohort


def read_subject(bids_root, subject, trials):
    headers = []
    for trial in trials:
        session = next(part for part in trial.split('_') if part.startswith('ses-'))
        path = Path(bids_root) / subject / session / 'ieeg' / (trial + '_ieeg.vhdr')
        headers.append((path, read_header(path)))
    electrode_paths = sorted(headers[0][0].parent.glob('*_electrodes.tsv'))
    if len(electrode_paths) != 1:
        raise ValueError(f'Expected one electrodes table in {headers[0][0].parent}')
    electrodes = read_tsv(electrode_paths[0])
    contacts = {row['name']: row for row in electrodes}
    if len(contacts) != len(electrodes):
        raise ValueError('Duplicate electrode names')
    for row in electrodes:
        if row['SOZ'] not in ('0', '1') or not np.isfinite([float(row[k]) for k in 'xyz']).all():
            raise ValueError('Electrodes require finite MNI coordinates and binary SOZ labels')
    names = list(dict.fromkeys(c['name'] for _, header in headers for c in header['channels']))
    if any(len(name.split('-')) != 2 for name in names):
        raise ValueError('Expected supplied bipolar channel names A-B')
    # Include a D3 channel only when its minuend contact has metadata.
    names = [name for name in names if name.split('-')[0] in contacts]
    first = [contacts[name.split('-')[0]] for name in names]
    xyz = np.array([[float(row[key]) for key in 'xyz'] for row in first])
    y = np.array([int(row['SOZ']) for row in first])
    return headers, names, xyz, y


def preprocess_subject(headers, names):
    lookup = {name: i for i, name in enumerate(names)}
    features, connectivity = [], []
    for path, _ in headers:
        x, fs, recorded = read_bipolar(path)
        temporal = temporal_preprocess(x, fs).astype(np.float32)
        full = np.full((len(names), temporal.shape[1]), np.nan, dtype=np.float32)
        destination = [lookup[name] for name in recorded if name in lookup]
        source = [i for i, name in enumerate(recorded) if name in lookup]
        full[destination] = temporal[source]
        full = center_trial(full)
        available = np.isfinite(full).all(axis=1)
        trial_features = np.full((len(names), 8), np.nan)
        trial_features[available] = channel_features(full[available].astype(float), fs=200)
        features.append(trial_features)
        spectra = segment_fft(full[available].astype(np.float64))
        trial_fc = np.full((len(BANDS), len(names), len(names)), np.nan)
        index = np.flatnonzero(available)
        trial_fc[np.ix_(np.arange(len(BANDS)), index, index)] = coherence_bands(spectra)
        connectivity.append(trial_fc.astype(np.float32))
    x = session_mean(np.stack(features))
    fc = session_mean(np.stack(connectivity).astype(np.float64))
    return x, np.nan_to_num(fc, nan=0.0)


def preprocess_cohort(bids_root, cohort_path, aal_volume, roi95_volume, connectome_path, output, subjects=None):
    cohort = read_cohort(cohort_path)
    selected = set(cohort) if subjects is None else set(subjects)
    if not selected or selected - set(cohort):
        raise ValueError('Subjects must be a nonempty subset of the inclusion list')
    mapper = AtlasMapper(aal_volume, roi95_volume)
    connectome = load_connectome(connectome_path)
    packs, arrays, offset, used = [], {}, 0, []
    for patient, subject in enumerate(sorted(cohort), start=1):
        headers, names, xyz, y = read_subject(bids_root, subject, cohort[subject])
        channel_index = np.arange(offset + 1, offset + len(names) + 1)
        offset += len(names)
        if subject not in selected:
            continue
        roi, roi95 = mapper.assign(xyz)
        x, fc = preprocess_subject(headers, names)
        keep = roi > 0
        packs.append(dict(x=x[keep], y=y[keep], roi=roi[keep], roi95=roi95[keep],
                          pid=np.full(int(keep.sum()), patient), channel_index=channel_index[keep]))
        for band, (name, _, _) in enumerate(BANDS):
            arrays[f'fc_{name}_{patient}'] = fc[band][np.ix_(keep, keep)]
        used.append(subject)
        print(f'{subject}: {len(headers)} trials, {int(keep.sum())} channels', flush=True)
    for key in ('x', 'y', 'pid', 'roi', 'channel_index', 'roi95'):
        arrays[key] = np.concatenate([pack[key] for pack in packs])
    arrays['sc'] = structural_connectivity(arrays['roi95'], connectome)
    arrays['subjects'] = np.array(used, dtype=str)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    return arrays


def main(dataset):
    parser = argparse.ArgumentParser(description=f'Preprocess the {dataset} BIDS cohort')
    parser.add_argument('--bids-root', type=Path, required=True)
    parser.add_argument('--aal-volume', type=Path, required=True, help='AAL116_WM NIfTI label volume')
    parser.add_argument('--roi95-volume', type=Path, required=True, help='Combined 95-region NIfTI label volume')
    parser.add_argument('--connectome', type=Path, required=True, help='NPZ containing stline and labels')
    parser.add_argument('--cohort', type=Path, default=ROOT / 'data' / 'cohort' / f'{dataset}_cohort.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'data' / 'processed' / f'{dataset}.npz')
    parser.add_argument('--subjects', nargs='+', help='BIDS subject IDs to include')
    args = parser.parse_args()
    preprocess_cohort(args.bids_root, args.cohort, args.aal_volume, args.roi95_volume,
                      args.connectome, args.output, args.subjects)
