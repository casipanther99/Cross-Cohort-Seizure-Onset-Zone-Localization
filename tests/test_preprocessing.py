import csv
import json
from dataclasses import replace

import nibabel as nib
import numpy as np
import pytest
from scipy import signal
from scipy.io import savemat

from soz_transfer.features import channel_features
from soz_transfer.io import load_cohort, load_connectome, pool_cohorts
from soz_transfer.preprocessing.atlas import assign_roi40, assign_roi95
from soz_transfer.preprocessing.brainvision import read_bipolar
from soz_transfer.preprocessing.connectivity import BANDS, coherence_bands, segment_fft
from soz_transfer.preprocessing.connectome import build_connectome, structural_connectivity
from soz_transfer.preprocessing.pipeline import preprocess_cohort
from soz_transfer.preprocessing.temporal import temporal_preprocess, center_trial


def write_record(directory, prefix, values, names, fs=512., orientation='MULTIPLEXED', dtype='<f4', scales=None):
    directory.mkdir(parents=True, exist_ok=True)
    values = np.asarray(values, dtype=dtype)
    payload = values.T if orientation == 'MULTIPLEXED' else values
    payload.tofile(directory / (prefix + '_ieeg.eeg'))
    scales = [1.] * len(names) if scales is None else scales
    text = ['Brain Vision Data Exchange Header File Version 1.0', '[Common Infos]',
            f'DataFile={prefix}_ieeg.eeg', 'DataFormat=BINARY', f'DataOrientation={orientation}',
            f'NumberOfChannels={len(names)}', f'SamplingInterval={1e6 / fs}', '[Binary Infos]',
            'BinaryFormat=' + {'<f4': 'IEEE_FLOAT_32', '<i2': 'INT_16'}[dtype], '[Channel Infos]']
    text += [f'Ch{i+1}={name},named-reference,{scale},µV' for i, (name, scale) in enumerate(zip(names, scales))]
    header = directory / (prefix + '_ieeg.vhdr')
    header.write_bytes(('\n'.join(text) + '\n').encode('cp1252'))
    return header


@pytest.mark.parametrize('orientation', ['MULTIPLEXED', 'VECTORIZED'])
@pytest.mark.parametrize('dtype', ['<f4', '<i2'])
def test_brainvision_layout_units_and_resolution_field(tmp_path, orientation, dtype):
    data = np.arange(30).reshape(3, 10) - 9
    header = write_record(tmp_path, 'trial', data, ['A-B', 'B-C', 'C-D'], orientation=orientation,
                          dtype=dtype, scales=[.1, 2., 3.])
    actual, fs, names = read_bipolar(header)
    np.testing.assert_array_equal(actual, data * np.array([.1, 2., 3.])[:, None])
    assert fs == 512 and names == ['A-B', 'B-C', 'C-D']


def test_brainvision_rejects_incomplete_binary_frame(tmp_path):
    header = write_record(tmp_path, 'trial', np.ones((2, 20)), ['A-B', 'B-C'])
    with header.with_suffix('.eeg').open('ab') as handle:
        handle.write(b'\x00')
    with pytest.raises(ValueError, match='complete frame'):
        read_bipolar(header)


def test_temporal_passband_notch_and_sample_count():
    fs = 512.
    time = np.arange(8193) / fs
    x = np.sin(2 * np.pi * 5 * time) + np.sin(2 * np.pi * 50 * time)
    y = temporal_preprocess(x[None], fs)[0]
    assert len(y) == int(np.ceil(len(x) * 200 / fs))
    t = np.arange(len(y)) / 200
    keep = (t >= 4) & (t < 12)
    amplitude = lambda frequency: 2 * abs(np.mean(y[keep] * np.exp(-2j * np.pi * frequency * t[keep])))
    assert .97 < amplitude(5) < 1.03
    assert amplitude(50) < .02
    centered = center_trial(np.array([[1., 2., 6.], [np.nan, np.nan, np.nan]], dtype=np.float32))
    np.testing.assert_array_equal(centered[0], [-2., -1., 3.])
    assert centered.dtype == np.float32 and np.isnan(centered[1]).all()


def test_fc_matches_welch_coherence_with_symmetric_hamming():
    rng = np.random.default_rng(55)
    x = rng.normal(size=(2, 1607))
    x[1] += .6 * x[0]
    actual = coherence_bands(segment_fft(x))
    freqs, power = signal.coherence(x[0], x[1], fs=200, window=signal.windows.hamming(200, sym=True),
                                    nperseg=200, noverlap=0, nfft=200, detrend=False)
    expected = [power[(freqs >= low) & (freqs <= high)].mean() for _, low, high in BANDS]
    np.testing.assert_allclose(actual[:, 0, 1], expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual[:, 1, 0], expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual[:, 0, 0], 1, rtol=0, atol=1e-14)


def test_roi40_affine_zero_based_nearest_sphere_and_intensity_tie():
    volume = np.zeros((20, 20, 20), dtype=np.int16)
    volume[5, 5, 5] = 2001
    volume[10, 10, 9], volume[10, 10, 11] = 2001, 2002
    volume[10, 12, 10] = 2002
    volume[15, 15, 15] = 9000
    affine = np.diag([2., 2., 2., 1.])
    affine[:3, 3] = [-20., -20., -20.]
    voxels = np.array([[5, 5, 5], [10, 10, 10], [15, 15, 15], [-1, 5, 5]])
    xyz = nib.affines.apply_affine(affine, voxels)
    actual = assign_roi40(xyz, volume, affine, {2001: 2, 2002: 1})
    np.testing.assert_array_equal(actual, [2, 2, 0, 0])


def test_roi95_weighted_vote_retains_small_nonzero_regions():
    volume = np.zeros((12, 12, 12), dtype=np.int16)
    volume[5, 5, 5] = 11
    xyz = np.array([[5., 5., 5.], [6.2, 5., 5.], [-5., -5., -5.]])
    np.testing.assert_array_equal(assign_roi95(xyz, volume, np.eye(4)), [11, 0, 0])


def test_connectome_conversion_and_missing_pairs(tmp_path):
    table = np.array([[1., np.nan], [2., 3.]])
    np.savez(tmp_path / 'source.npz', stline=table)
    sequence = np.empty((2, 2), dtype=object)
    sequence[:, 0] = ['region A', 'region B']
    sequence[:, 1] = [np.array([[11]]), np.array([[22]])]
    savemat(tmp_path / 'sequence.mat', {'ROI95_in_atlas_sequence': sequence})
    build_connectome(tmp_path / 'source.npz', tmp_path / 'sequence.mat', tmp_path / 'connectome.npz')
    connectome = load_connectome(tmp_path / 'connectome.npz')
    np.testing.assert_array_equal(connectome[0], table)
    np.testing.assert_array_equal(connectome[1], [11, 22])
    expected = [[1., 2., np.nan], [2., 3., np.nan], [np.nan, np.nan, np.nan]]
    np.testing.assert_array_equal(structural_connectivity(np.array([11, 22, 0]), connectome), expected)


def test_pooled_sc_preserves_supplied_blocks_without_consistency_check(cohorts):
    source, target, connectome = cohorts
    supplied = source.sc.copy()
    supplied[0, 0] += 9
    supplied[0, 1] = np.nan
    pooled, _ = pool_cohorts(replace(source, sc=supplied), target, connectome)
    np.testing.assert_array_equal(pooled.sc[:len(source.y), :len(source.y)], supplied)
    np.testing.assert_array_equal(pooled.sc[len(source.y):, len(source.y):], target.sc)


def test_bids_to_cohort_minuend_labels_missing_channels_and_trial_averages(tmp_path):
    bids = tmp_path / 'bids'
    fs = 512.
    t = np.arange(4096) / fs
    recordings = [np.stack([np.sin(2*np.pi*11*t), np.sin(2*np.pi*17*t), np.cos(2*np.pi*23*t)]),
                  np.stack([2*np.sin(2*np.pi*11*t), np.cos(2*np.pi*27*t)])]
    channel_names = [['A-B', 'C-Missing', 'Unknown-B'], ['A-B', 'D-B']]
    trials = []
    for i, (data, names) in enumerate(zip(recordings, channel_names), 1):
        prefix = f'sub-01_ses-{i:02d}_task-dcs'
        directory = bids / 'sub-01' / f'ses-{i:02d}' / 'ieeg'
        write_record(directory, prefix, data, names, fs=fs)
        with (directory / f'sub-01_ses-{i:02d}_electrodes.tsv').open('w', newline='') as handle:
            writer = csv.writer(handle, delimiter='\t')
            writer.writerow(['name', 'x', 'y', 'z', 'SOZ'])
            writer.writerows([['A', 5, 5, 5, 0], ['B', 5, 5, 5, 1], ['C', 5, 5, 5, 1], ['D', 5, 5, 5, 0]])
        trials.append(prefix)
    cohort = tmp_path / 'cohort.json'
    cohort.write_text(json.dumps({'sub-01': trials}))
    for name, label in [('aal', 2001), ('roi95', 11)]:
        nib.save(nib.Nifti1Image(np.full((12, 12, 12), label, dtype=np.int16), np.eye(4)), tmp_path / f'{name}.nii.gz')
    np.savez(tmp_path / 'connectome.npz', stline=[[2.]], labels=[11])
    result = preprocess_cohort(bids, cohort, tmp_path / 'aal.nii.gz', tmp_path / 'roi95.nii.gz',
                               tmp_path / 'connectome.npz', tmp_path / 'processed.npz')
    loaded = load_cohort(tmp_path / 'processed.npz')
    np.testing.assert_array_equal(result['y'], [0, 1, 0])
    np.testing.assert_array_equal(result['pid'], [1, 1, 1])
    np.testing.assert_array_equal(result['roi'], [1, 1, 1])
    np.testing.assert_array_equal(result['channel_index'], [1, 2, 3])
    np.testing.assert_array_equal(result['roi95'], [11, 11, 11])
    np.testing.assert_array_equal(result['sc'], np.full((3, 3), 2.))
    assert result['subjects'].tolist() == ['sub-01']
    trial_features = []
    for data in recordings:
        temporal = temporal_preprocess(data.astype(np.float32).astype(float), fs).astype(np.float32)
        temporal -= temporal.mean(axis=1, keepdims=True)
        trial_features.append(channel_features(temporal.astype(float)))
    expected = np.stack([(trial_features[0][0] + trial_features[1][0]) / 2,
                         trial_features[0][1], trial_features[1][1]])
    np.testing.assert_allclose(result['x'], expected, rtol=0, atol=1e-12)
    for name, _, _ in BANDS:
        assert loaded.fc[name][1][1, 2] == loaded.fc[name][1][2, 1] == 0
        np.testing.assert_allclose(np.diag(loaded.fc[name][1]), 1, rtol=0, atol=1e-7)
