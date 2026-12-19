import itertools

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from sklearn.ensemble import RandomForestClassifier

from ..evaluation import macro_ap
from ..graph import normalize_baseline_adjacency
from ..io import read_config
from ..models import MLP
from .common import (tensor, load_model, clone_state, transformed, forward, make_context, inner_splits)


def train_scratch(ctx, x, roi, y, val_x, val_roi, val_y, val_pid, seed, graph_free=False, cfg=None):
    cfg = read_config('baselines.yaml') if cfg is None else cfg
    torch.manual_seed(seed)
    model = MLP(dropout=cfg['dropout']) if graph_free else load_model(dropout=cfg['dropout'])
    xt, tt = transformed(ctx, x, roi)
    xv, tv = transformed(ctx, val_x, val_roi)
    run = (lambda xx, _t: model(xx)) if graph_free else (lambda xx, tm: forward(model, ctx, xx, tm))
    yt = torch.tensor(y, dtype=torch.long)
    weight = tensor([1.0, (y == 0).sum() / (y == 1).sum()])
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    best, stale = -1.0, 0
    for epoch in range(1, cfg['max_epochs'] + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        cross_entropy(run(xt, tt), yt, weight=weight).backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            p = run(xv, tv).softmax(1)[:, 1].numpy()
        ap = macro_ap(val_y, p, val_pid)
        if ap > best:
            best, stale, best_state = ap, 0, clone_state(model)
        else:
            stale += 1
        if stale >= cfg['patience']:
            break
    model.load_state_dict(best_state)
    model.eval()
    return run


def neural_baselines(target, pooled, offset, fixed_source, seed, fold_index, held_out, cfg=None):
    cfg = read_config('baselines.yaml') if cfg is None else cfg
    data = target.channels(slice(None))
    adapt = target.patients[target.patients != held_out]
    groups = [val for _, val in inner_splits(adapt, seed)]
    test = np.flatnonzero(target.pid == held_out)
    out = {arm: [] for arm in ('T0', 'M0', 'P0')}
    for mi, member in enumerate(fixed_source['members']):
        val_p = np.sort(groups[mi % 3])
        train_p = np.sort(np.setdiff1d(adapt, val_p))
        tr = np.flatnonzero(np.isin(target.pid, train_p))
        va = np.flatnonzero(np.isin(target.pid, val_p))
        ctx = make_context(target, train_p, tr, data['x'][tr].astype(np.float64), normalize_baseline_adjacency)
        xt, tt = transformed(ctx, data['x'][test], data['roi'][test])
        for arm, base_seed, free in (('T0', 2000, False), ('M0', 6000, True)):
            run = train_scratch(ctx, data['x'][tr], data['roi'][tr], data['y'][tr],
                                data['x'][va], data['roi'][va], data['y'][va], data['pid'][va],
                                base_seed * seed + 10 * fold_index + mi, graph_free=free, cfg=cfg)
            with torch.no_grad():
                out[arm].append(run(xt, tt).softmax(1)[:, 1].numpy())
        source_patients = np.array(sorted(member['train_patients']))
        pooled_patients = np.concatenate([source_patients, train_p + offset])
        rows = np.flatnonzero(np.isin(pooled.pid, pooled_patients))
        x = pooled.x[rows].astype(np.float64)
        ctx = make_context(pooled, pooled_patients, rows, x, normalize_baseline_adjacency)
        run = train_scratch(ctx, x.astype(np.float32), pooled.roi[rows], pooled.y[rows],
                            data['x'][va], data['roi'][va], data['y'][va], data['pid'][va],
                            4000 * seed + 10 * fold_index + mi, cfg=cfg)
        xt, tt = transformed(ctx, data['x'][test], data['roi'][test])
        with torch.no_grad():
            out['P0'].append(run(xt, tt).softmax(1)[:, 1].numpy())
    return {arm: np.stack(p) for arm, p in out.items()}


def rf_grid(cfg):
    return [dict(max_depth=d, min_samples_leaf=l, max_features=f)
            for d, l, f in itertools.product(cfg['max_depth'], cfg['min_samples_leaf'], cfg['max_features'])]


def make_rf(params, seed, n_estimators):
    return RandomForestClassifier(n_estimators=n_estimators, class_weight='balanced_subsample',
                                  random_state=seed, n_jobs=1, **params)


def select_rf(x, y, pid, groups, seed, cfg):
    grid, scores = rf_grid(cfg), []
    for params in grid:
        oof = np.empty(y.size)
        for group in groups:
            va = np.isin(pid, group)
            model = make_rf(params, seed, cfg['n_estimators']).fit(x[~va], y[~va])
            oof[va] = model.predict_proba(x[va])[:, 1]
        scores.append(macro_ap(y, oof, pid))
    selected = grid[int(np.argmax(scores))]
    return make_rf(selected, seed, cfg['n_estimators']).fit(x, y)


def fit_rf_source(d1, cfg=None):
    cfg = read_config('baselines.yaml') if cfg is None else cfg
    groups = [val for _, val in inner_splits(d1.patients, cfg['RF_S']['groups_seed'])]
    return select_rf(d1.x, d1.y, d1.pid, groups, cfg['RF_S']['seed'], cfg['RF'])


def predict_rf_target(target, held_out, seed, fold_index, cfg=None):
    cfg = read_config('baselines.yaml') if cfg is None else cfg
    train = target.pid != held_out
    adapt = np.unique(target.pid[train])
    groups = [val for _, val in inner_splits(adapt, seed)]
    x = target.x.astype(np.float64)
    model = select_rf(x[train], target.y[train], target.pid[train], groups, 7000 * seed + fold_index, cfg['RF'])
    return model.predict_proba(x[~train])[:, 1]
