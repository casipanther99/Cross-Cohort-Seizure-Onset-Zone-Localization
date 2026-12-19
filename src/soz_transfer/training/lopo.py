from pathlib import Path

import numpy as np
import torch

from ..io import pool_cohorts, read_config, write_json
from .baselines import neural_baselines, fit_rf_source, predict_rf_target
from .finetune import select, fit_member
from .masks import enumerate_masks
from .source import predict_members


def run_lopo(dataset, seed, source, d1, fixed_source, connectome, output, specs=None, lrs=None,
             epochs=None, workers=1, baseline_cfg=None, patients=None, rf_source=None):
    specs = enumerate_masks() if specs is None else specs
    grid = read_config('finetune_grid.yaml')
    lrs = grid['lrs'] if lrs is None else lrs
    epochs = grid['epochs'] if epochs is None else epochs
    pooled, offset = pool_cohorts(d1, dataset, connectome)
    rf_source = fit_rf_source(d1, baseline_cfg) if rf_source is None else rf_source
    data = dataset.channels(slice(None))
    lookup = {spec.id: spec for spec in specs}
    paths = []
    for k, patient in enumerate(dataset.patients, start=1):
        if patients is not None and patient not in patients:
            continue
        dest = Path(output) / f'seed{seed}' / f'patient{patient:03d}'
        paths.append(dest)
        if (dest / 'predictions.npz').exists():
            continue
        dest.mkdir(parents=True, exist_ok=True)
        train, test = dataset.pid != patient, dataset.pid == patient
        selected, scores = select(dataset.channels(train), source, specs, lrs, epochs, seed, workers)
        predictions = {'S0': predict_members(source, dataset.channels(test))}
        states, masks = {}, {}
        for arm, config in selected.items():
            states[arm], masks[arm], members = [], [], []
            for mi, member in enumerate(source['members']):
                p, state, mask = fit_member(member, lookup[config['spec_id']], mi, data, train, test,
                                            config['lr'], config['epochs'])
                members.append(p[config['epochs']])
                states[arm].append(state)
                masks[arm].append(mask)
            predictions[arm] = np.stack(members)
        predictions.update(neural_baselines(dataset, pooled, offset, fixed_source, seed, k, patient, baseline_cfg))
        arrays = {f'prob_{arm}': p.mean(axis=0) for arm, p in predictions.items()}
        arrays.update({f'prob_members_{arm}': p for arm, p in predictions.items()})
        arrays['prob_RF_S'] = rf_source.predict_proba(dataset.x[test].astype(np.float64))[:, 1]
        arrays['prob_RF_T'] = predict_rf_target(dataset, patient, seed, k, baseline_cfg)
        arrays.update({key: data[key][test] for key in ('y', 'pid', 'roi', 'channel_index')})
        write_json(dest / 'selection.json', selected)
        write_json(dest / 'inner_scores.json', scores)
        torch.save(dict(states, masks=masks), dest / 'adapted.pt')
        np.savez_compressed(dest / 'predictions.npz', **arrays)
    return paths
