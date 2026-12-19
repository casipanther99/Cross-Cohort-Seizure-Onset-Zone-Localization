from concurrent.futures import ProcessPoolExecutor
from functools import partial
import io
import itertools
import multiprocessing

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from ..evaluation import macro_ap
from .common import tensor, load_model, transformed, forward, inner_splits
from .masks import build_mask, apply_mask, effective_state


def fit_member(member, spec, member_index, data, train, eval, lr, epochs):
    epochs = [epochs] if isinstance(epochs, int) else list(epochs)
    model = load_model(member['state'])
    masks = build_mask(spec, model, member_index)
    apply_mask(model, masks)
    xt, tt = transformed(member, data['x'][train], data['roi'][train])
    xv, tv = transformed(member, data['x'][eval], data['roi'][eval])
    y = data['y'][train]
    yt = torch.tensor(y, dtype=torch.long)
    weight = tensor([1.0, (y == 0).sum() / (y == 1).sum()])
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    predictions = {}
    for epoch in range(1, max(epochs) + 1):
        optimizer.zero_grad(set_to_none=True)
        cross_entropy(forward(model, member, xt, tt), yt, weight=weight).backward()
        optimizer.step()
        if epoch in epochs:
            with torch.no_grad():
                predictions[epoch] = forward(model, member, xv, tv).softmax(1)[:, 1].numpy()
    return predictions, effective_state(model), masks


def _score_candidate(task, source, data, splits, epochs):
    spec, lr = task
    oof = {epoch: np.empty(len(data['y']), dtype=np.float32) for epoch in epochs}
    for trp, vap in splits:
        tr, va = np.isin(data['pid'], trp), np.isin(data['pid'], vap)
        ensemble = {epoch: [] for epoch in epochs}
        for mi, member in enumerate(source['members']):
            predictions, _, _ = fit_member(member, spec, mi, data, tr, va, lr, epochs)
            for epoch in epochs:
                ensemble[epoch].append(predictions[epoch])
        for epoch in epochs:
            oof[epoch][va] = np.mean(ensemble[epoch], axis=0)
    return {'spec_id': spec.id, 'lr': float(lr),
            'scores': [{'epochs': epoch, 'inner_score': macro_ap(data['y'], oof[epoch], data['pid'])} for epoch in epochs]}


def choose(results, specs, full):
    lookup = {spec.id: spec for spec in specs}
    options = [dict(spec_id=r['spec_id'], lr=r['lr'], **score) for r in results
               if lookup[r['spec_id']].full == full for score in r['scores']]
    best = max(v['inner_score'] for v in options)
    tied = [v for v in options if best - v['inner_score'] <= 1e-8]
    return min(tied, key=lambda v: (lookup[v['spec_id']].trainable_parameters, v['epochs'], v['lr'], v['spec_id']))


_WORK = None


def _init_worker(source_bytes, data, splits, epochs):
    global _WORK
    torch.set_num_threads(1)
    source = torch.load(io.BytesIO(source_bytes), map_location='cpu', weights_only=True)
    _WORK = (source, data, splits, epochs)


def _worker(task):
    return _score_candidate(task, *_WORK)


def select(adapt, source, specs, lrs, epochs, seed, workers=1):
    splits = inner_splits(np.unique(adapt['pid']), seed)
    worker = partial(_score_candidate, source=source, data=adapt, splits=splits, epochs=list(epochs))
    tasks = list(itertools.product(specs, lrs))
    if workers == 1:
        results = [worker(task) for task in tasks]
    else:
        serialized = io.BytesIO()
        torch.save(source, serialized)
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                                 initializer=_init_worker,
                                 initargs=(serialized.getvalue(), adapt, splits, list(epochs))) as pool:
            results = list(pool.map(_worker, tasks))
    selected = {'SF': choose(results, specs, False), 'FTall': choose(results, specs, True)}
    return selected, results
