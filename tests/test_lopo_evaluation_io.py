import json

import numpy as np
import torch
from scipy.io import savemat

from soz_transfer.evaluation import patient_auprc, chance_level, summarise
from soz_transfer.graph import BANDS
from soz_transfer.io import load_d1, load_cohort, read_config, pool_cohorts
from soz_transfer.training import run_lopo
from soz_transfer.training.masks import enumerate_masks


def test_metrics_exclude_single_class_patients():
    y = np.array([1, 0, 1, 0, 0, 1, 0, 0, 1, 1])
    p = np.array([.9, .8, .7, .6, .8, .7, .1, .2, .1, .2])
    pid = np.array([1, 1, 1, 1, 2, 2, 3, 3, 4, 4])
    metrics = patient_auprc(y, p, pid)
    assert metrics.pid.tolist() == [1, 2]
    np.testing.assert_allclose(metrics.auprc, [(1 + 2/3) / 2, .5], rtol=0, atol=1e-15)
    assert chance_level(y, pid) == .5


def test_summary_weights_seeds_equally(tmp_path):
    for seed, patient, p in [(42, 1, [.1, .9]), (42, 2, [.9, .1]), (43, 1, [.1, .9])]:
        folder = tmp_path / f'seed{seed}' / f'patient{patient:03d}'
        folder.mkdir(parents=True)
        np.savez(folder / 'predictions.npz', y=[0, 1], pid=[patient, patient], prob_S0=p)
    result = summarise(tmp_path)
    np.testing.assert_array_equal(result['seeds'].auprc, [.75, 1.])
    row = result['summary'].iloc[0]
    assert row['mean'] == .875
    np.testing.assert_allclose(row.sd, .25 / np.sqrt(2), rtol=0, atol=1e-15)


def test_complete_lopo_all_arms(cohorts, source, tmp_path):
    d1, target, connectome = cohorts
    cfg = read_config('baselines.yaml')
    cfg.update(max_epochs=2, patience=2)
    cfg['RF'] = {'n_estimators': 5, 'max_depth': [2], 'min_samples_leaf': [1], 'max_features': ['sqrt']}
    all_specs = enumerate_masks()
    specs = [all_specs[2], next(s for s in all_specs if s.full)]
    paths = run_lopo(target, 42, source, d1, source, connectome, tmp_path / 'D2',
                     specs=specs, lrs=[.001], epochs=[1, 2], baseline_cfg=cfg)
    assert len(paths) == len(target.patients)
    arms = {'S0', 'SF', 'FTall', 'T0', 'M0', 'P0', 'RF_S', 'RF_T'}
    for patient, path in zip(target.patients, paths):
        with np.load(path / 'predictions.npz') as data:
            assert {k.removeprefix('prob_') for k in data.files if k.startswith('prob_') and not k.startswith('prob_members_')} == arms
            rows = target.pid == patient
            for key in ('pid', 'roi', 'y', 'channel_index'):
                np.testing.assert_array_equal(data[key], getattr(target, key)[rows])
            for arm in arms:
                assert np.isfinite(data['prob_' + arm]).all()
                assert ((data['prob_' + arm] >= 0) & (data['prob_' + arm] <= 1)).all()
            for arm in arms - {'RF_S', 'RF_T'}:
                assert data['prob_members_' + arm].shape == (5, int(rows.sum()))
                np.testing.assert_array_equal(data['prob_' + arm], data['prob_members_' + arm].mean(0))
        selected = json.loads((path / 'selection.json').read_text())
        assert selected['SF']['spec_id'] == specs[0].id
        assert selected['FTall']['spec_id'] == specs[1].id
        adapted = torch.load(path / 'adapted.pt', weights_only=True)
        assert set(adapted) == {'SF', 'FTall', 'masks'}
        for arm in ('SF', 'FTall'):
            assert len(adapted[arm]) == len(adapted['masks'][arm]) == 5
            for original, state, masks in zip(source['members'], adapted[arm], adapted['masks'][arm]):
                for name in state:
                    assert torch.equal(state[name][~masks[name]], original['state'][name][~masks[name]])
    summary = summarise(tmp_path / 'D2')
    assert len(summary['patients']) == len(target.patients) * len(arms)
    assert len(summary['seeds']) == len(arms)
    assert summary['summary']['sd'].isna().all()
    # Identical repeated seeds have zero between-seed SD.
    import shutil
    shutil.copytree(tmp_path / 'D2' / 'seed42', tmp_path / 'D2' / 'seed43')
    repeated = summarise(tmp_path / 'D2')['summary']
    np.testing.assert_array_equal(repeated.sd, np.zeros(len(arms)))


def test_target_npz_and_pooled_connectome(cohorts, tmp_path):
    d1, target, connectome = cohorts
    arrays = target.channels(slice(None))
    arrays.update(sc=target.sc, roi95=target.roi95)
    arrays.update({f'fc_{b}_{p}': target.fc[b][int(p)] for b in BANDS for p in target.patients})
    path = tmp_path / 'target.npz'
    np.savez(path, **arrays)
    loaded = load_cohort(path)
    np.testing.assert_array_equal(loaded.x, target.x)
    pooled, offset = pool_cohorts(d1, loaded, connectome)
    assert offset == int(d1.pid.max())
    n = len(d1.y)
    np.testing.assert_array_equal(pooled.sc[:n, :n], d1.sc)
    np.testing.assert_array_equal(pooled.sc[n:, n:], target.sc)
    np.testing.assert_array_equal(pooled.sc[:n, n:], connectome[0][np.ix_(d1.roi95 - 1, target.roi95 - 1)])


def test_d1_reader_filters_channels_and_indexes_patient_cells(tmp_path):
    # Keep the cell for patient 2 empty to preserve patient indexing.
    pid = np.array([1, 1, 1, 3, 3])
    roi = np.array([1, 0, 2, 2, 1])
    y = np.array([0, 1, 1, 0, 1])
    strict = np.array([1, 1, 1, 1, 0])
    x = np.arange(40).reshape(5, 8).astype(float)
    files = {
        'patient_id.mat': {'all_pts': pid},
        'allchan_40roi_atlas_index.mat': {'new_roi': roi},
        'all_abnormal_ch_binary.mat': {'all_abnormal_ch': y},
        'strict_label_mask.mat': {'mask_allchan': strict},
        'node_features_d1.mat': {'X_feat': x},
        'structural_connectivity_95roi.mat': {'stru_conn_allchan_stline': np.eye(5)},
        'allchan_95roi_atlas_index.mat': {'labels': np.ones(5, dtype=int)},
    }
    for name, value in files.items():
        savemat(tmp_path / name, value)
    cells = np.empty((1, 3), dtype=object)
    cells[0, 0], cells[0, 1], cells[0, 2] = np.ones((3, 3)), np.empty((0, 0)), np.full((2, 2), 3.)
    for band in BANDS:
        savemat(tmp_path / f'all_adj_coh_{band}_May25.mat', {'all_pt_adj': cells})
    actual = load_d1(tmp_path)
    np.testing.assert_array_equal(actual.x, x[[0, 2, 3]])
    np.testing.assert_array_equal(actual.pid, [1, 1, 3])
    np.testing.assert_array_equal(actual.channel_index, [0, 2, 3])
    np.testing.assert_array_equal(actual.fc['delta'][3], [[3.]])
