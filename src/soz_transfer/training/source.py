import numpy as np
import torch
from torch.nn.functional import cross_entropy
from sklearn.metrics import average_precision_score

from ..features import FEATURE_NAMES
from ..io import read_config
from .common import (tensor, load_model, clone_state, transformed, forward, make_context, crossvaldsplit)


def train_source(d1, seed, cfg=None):
    cfg = read_config('source_d1.yaml') if cfg is None else cfg
    members = []
    patients = d1.patients
    folds = crossvaldsplit(len(patients), cfg['members'], seed)
    for mi, positions in enumerate(folds):
        val_patients = patients[positions]
        train_patients = patients[~np.isin(patients, val_patients)]
        tr, va = np.isin(d1.pid, train_patients), np.isin(d1.pid, val_patients)
        member = make_context(d1, train_patients, np.flatnonzero(tr), d1.x[tr])
        member.update(train_patients=train_patients.tolist(), val_patients=val_patients.tolist())
        torch.manual_seed(seed + mi)
        model = load_model(dropout=cfg['dropout'])
        xt, tt = transformed(member, d1.x[tr], d1.roi[tr])
        xv, tv = transformed(member, d1.x[va], d1.roi[va])
        y = d1.y[tr]
        yt = torch.tensor(y, dtype=torch.long)
        weight = tensor([1.0, (y == 0).sum() / (y == 1).sum()])
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
        best, stale = -1.0, 0
        for _ in range(cfg['max_epochs']):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = cross_entropy(forward(model, member, xt, tt), yt, weight=weight)
            loss.backward()
            optimizer.step()
            model.eval()
            with torch.no_grad():
                p = forward(model, member, xv, tv).softmax(1)[:, 1].numpy()
            ap = float(average_precision_score(d1.y[va], p))
            if ap > best:
                best, stale, best_state = ap, 0, clone_state(model)
            else:
                stale += 1
            if stale >= cfg['patience']:
                break
        member['state'] = best_state
        members.append(member)
    return {'seed': int(seed), 'feature_names': list(FEATURE_NAMES), 'members': members}


def predict_members(source, target):
    predictions = []
    for member in source['members']:
        model = load_model(member['state'])
        model.eval()
        x, t = transformed(member, target['x'], target['roi'])
        with torch.no_grad():
            predictions.append(forward(model, member, x, t).softmax(1)[:, 1].numpy())
    return np.stack(predictions)


def predict_zero_shot(source, target):
    return predict_members(source, target).mean(axis=0)
