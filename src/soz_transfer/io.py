from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
from scipy.io import loadmat
import torch
import yaml

from .features import FEATURE_NAMES
from .graph import BANDS

ROOT = Path(__file__).resolve().parents[2]


def read_config(name):
    with (ROOT / 'configs' / name).open() as handle:
        return yaml.safe_load(handle)


def save_source(source, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = ('state', 'mean', 'std', 'h', 'af', 'asc', 'rois', 'train_patients', 'val_patients')
    clean = {'seed': int(source['seed']), 'feature_names': list(FEATURE_NAMES),
             'members': [{key: member[key] for key in keys} for member in source['members']]}
    torch.save(clean, path)


def load_source(path):
    source = torch.load(path, map_location='cpu', weights_only=True)
    if source['feature_names'] != FEATURE_NAMES:
        raise ValueError('Checkpoint feature order does not match FEATURE_NAMES')
    return source


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


@dataclass
class Cohort:
    x: np.ndarray
    y: np.ndarray
    pid: np.ndarray
    roi: np.ndarray
    channel_index: np.ndarray
    sc: np.ndarray
    fc: dict
    roi95: np.ndarray

    @property
    def patients(self):
        return np.unique(self.pid)

    def channels(self, rows):
        return {key: getattr(self, key)[rows] for key in ('x', 'y', 'pid', 'roi', 'channel_index')}


def _validate_cohort(cohort):
    n = len(cohort.y)
    if cohort.x.shape != (n, 8) or not np.isfinite(cohort.x).all():
        raise ValueError('Features must be a finite (n_channels, 8) array')
    if any(getattr(cohort, k).shape != (n,) for k in ('y', 'pid', 'roi', 'channel_index', 'roi95')):
        raise ValueError('Channel metadata must be aligned one-dimensional arrays')
    if not np.isin(cohort.y, [0, 1]).all() or not np.isin(cohort.roi, np.arange(1, 41)).all():
        raise ValueError('Labels must be binary and ROI labels must be in 1..40')
    if cohort.sc.shape != (n, n) or np.isinf(cohort.sc).any():
        raise ValueError('SC must be channel-by-channel with finite or missing observations')
    for band in BANDS:
        for p in cohort.patients:
            size = int(np.sum(cohort.pid == p))
            a = cohort.fc[band][int(p)]
            if a.shape != (size, size) or not np.isfinite(a).all():
                raise ValueError('FC must be a finite square matrix for each patient and band')
    return cohort


def load_cohort(path):
    with np.load(path, allow_pickle=False) as data:
        pid = data['pid'].astype(int)
        fc = {b: {int(p): np.nan_to_num(data[f'fc_{b}_{p}'].astype(float), nan=0.0)
                  for p in np.unique(pid)} for b in BANDS}
        cohort = Cohort(data['x'].astype(np.float32), data['y'].astype(int), pid, data['roi'].astype(int),
                        data['channel_index'].astype(int), data['sc'].astype(float), fc, data['roi95'].astype(int))
    return _validate_cohort(cohort)


def load_d1(directory):
    directory = Path(directory)
    def vector(filename, key):
        return np.asarray(loadmat(directory / filename)[key]).ravel()
    y = vector('all_abnormal_ch_binary.mat', 'all_abnormal_ch').astype(int)
    pid = vector('patient_id.mat', 'all_pts').astype(int)
    roi = vector('allchan_40roi_atlas_index.mat', 'new_roi').astype(int)
    strict = vector('strict_label_mask.mat', 'mask_allchan').astype(bool)
    keep = (roi > 0) & strict
    x = np.asarray(loadmat(directory / 'node_features_d1.mat')['X_feat'], float)
    sc = np.asarray(loadmat(directory / 'structural_connectivity_95roi.mat')['stru_conn_allchan_stline'], float)
    roi95 = vector('allchan_95roi_atlas_index.mat', 'labels').astype(int)
    fc = {}
    for b in BANDS:
        cells = loadmat(directory / f'all_adj_coh_{b}_May25.mat')['all_pt_adj']
        fc[b] = {}
        for p in np.unique(pid[keep]):
            local = keep[pid == p]
            a = np.asarray(cells[0, p - 1], float)
            if a.shape != (len(local), len(local)):
                raise ValueError(f'FC dimensions do not match patient {p}')
            fc[b][int(p)] = np.nan_to_num(a[np.ix_(local, local)], nan=0.0)
    return _validate_cohort(Cohort(x[keep], y[keep], pid[keep], roi[keep], np.flatnonzero(keep),
                                   sc[np.ix_(keep, keep)], fc, roi95[keep]))


def load_connectome(path):
    with np.load(path, allow_pickle=False) as data:
        table, labels = data['stline'].astype(float), data['labels'].astype(int)
    if table.shape != (len(labels), len(labels)) or np.isinf(table).any():
        raise ValueError('Connectome dimensions must match its atlas labels')
    return table, labels


def pool_cohorts(source, target, connectome):
    table, labels = connectome
    table = table.copy()
    missing = ~np.isfinite(table) & np.isfinite(table.T)
    table[missing] = table.T[missing]
    roi95 = np.concatenate([source.roi95, target.roi95])
    lookup = {int(v): i for i, v in enumerate(labels)}
    unknown = set(roi95[roi95 > 0]) - set(lookup)
    if unknown:
        raise ValueError(f'Unrecognised connectome labels: {sorted(unknown)}')
    index = np.array([lookup.get(int(r), -1) for r in roi95])
    observed = np.flatnonzero(index >= 0)
    sc = np.full((len(index), len(index)), np.nan)
    sc[np.ix_(observed, observed)] = table[np.ix_(index[observed], index[observed])]
    n = len(source.y)
    for section, block in ((slice(0, n), source.sc), (slice(n, None), target.sc)):
        sc[section, section] = block
    offset = int(source.pid.max())
    fc = {b: {**source.fc[b], **{int(p) + offset: a for p, a in target.fc[b].items()}} for b in BANDS}
    return Cohort(np.concatenate([source.x, target.x]), np.concatenate([source.y, target.y]),
                  np.concatenate([source.pid, target.pid + offset]), np.concatenate([source.roi, target.roi]),
                  np.concatenate([source.channel_index, target.channel_index]), sc, fc, roi95), offset
