import numpy as np
import torch

from ..features import Scaler
from ..graph import (ROIS, BANDS, aggregate_sc, empirical_fc, prior_fc, gap_fill,
                     normalize_adjacency, roi_prototypes)
from ..models import MGCN


def tensor(a):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32)


def load_model(state=None, dropout=0.0):
    model = MGCN(dropout=dropout)
    if state is not None:
        model.load_state_dict(state)
    return model


def clone_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def transformed(member, raw, roi):
    x = (tensor(raw) - member['mean']) / member['std']
    t = tensor(np.asarray(roi)[:, None] == member['rois'].numpy()[None, :])
    return x, t


def forward(model, member, x, t):
    return model(member['h'], x, t, member['af'], member['asc'])


def make_context(cohort, patients, rows, x, normalizer=normalize_adjacency):
    fc = {b: [cohort.fc[b][int(p)] for p in patients] for b in BANDS}
    roi_cells = [cohort.roi[cohort.pid == p] for p in patients]
    abnormal = [np.flatnonzero(cohort.y[cohort.pid == p] == 1) for p in patients]
    sc = aggregate_sc(cohort.sc[np.ix_(rows, rows)], cohort.roi[rows], ROIS)
    filled = gap_fill(empirical_fc(fc, roi_cells), prior_fc(fc, roi_cells, abnormal), sc)
    scaler = Scaler().fit(x)
    h = roi_prototypes(scaler.transform(x), cohort.roi[rows], ROIS)
    return dict(mean=tensor(scaler.mean), std=tensor(scaler.std), h=tensor(h), af=tensor(normalizer(filled)),
                asc=tensor(normalizer(sc)), rois=torch.tensor(ROIS))


def crossvaldsplit(n, k, seed):
    index = np.random.default_rng(seed).permutation(n)
    size = n // k
    return [index[i * size:(i + 1) * size] if i < k - 1 else index[(k - 1) * size:] for i in range(k)]


def inner_splits(patients, seed):
    shuffled = np.random.default_rng(seed).permutation(np.sort(patients))
    return [(np.setdiff1d(patients, val), val) for val in np.array_split(shuffled, 3)]
