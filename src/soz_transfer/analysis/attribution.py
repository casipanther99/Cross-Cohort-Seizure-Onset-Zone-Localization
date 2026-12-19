import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from ..training.common import load_model, transformed, forward
from .common import evaluable, load_adapted


def edge_attribution(state, member, x, t, y):
    """Combine gradient × input scores from FC and SC for each undirected ROI pair (II-D3)."""
    model = load_model(state).eval()
    af = member['af'].clone().requires_grad_(True)
    asc = member['asc'].clone().requires_grad_(True)
    output = model(member['h'], x, t, af, asc)
    z = output[:, 1] - output[:, 0]
    positive = torch.as_tensor(y == 1)
    (z[positive].mean() - z[~positive].mean()).backward()
    iu = np.triu_indices(len(af), 1)
    result = []
    for a in (af, asc):
        g = (a * a.grad).detach().numpy()
        result.append((g + g.T)[iu])
    return np.stack(result)


def edge_contributions(cohorts, sources, runs):
    by_seed = []
    for seed, source in sources.items():
        rows = {}
        for dataset, data in cohorts.items():
            for patient in evaluable(data):
                keep = data.pid == patient
                states = {'S0': [m['state'] for m in source['members']]}
                if dataset == 'D3':
                    states['SF'] = load_adapted(runs, dataset, seed, patient)['SF']
                for arm, members in states.items():
                    values = []
                    for state, member in zip(members, source['members']):
                        x, t = transformed(member, data.x[keep], data.roi[keep])
                        values.append(edge_attribution(state, member, x, t, data.y[keep]))
                    rows[dataset, arm, patient] = np.mean(values, 0)
        by_seed.append(rows)
    keys = sorted(by_seed[0])
    return dict(values=np.stack([np.mean([rows[key] for rows in by_seed], 0) for key in keys]),
                n_seed=np.full(len(keys), len(sources)), cohort=np.array([k[0] for k in keys]),
                arm=np.array([k[1] for k in keys]), patient=np.array([k[2] for k in keys]), iu=np.stack(np.triu_indices(40, 1)))


def feature_sensitivity(data, sources, runs, performance):
    """Average local feature sensitivities across members and seeds for each D3 patient (II-D4)."""
    patients = evaluable(data)
    values = {(p, arm): [] for p in patients for arm in ('S0', 'SF')}
    for seed, source in sources.items():
        for patient in patients:
            keep = data.pid == patient
            adapted = load_adapted(runs, 'D3', seed, patient)['SF']
            for member, state in zip(source['members'], adapted):
                for arm, weights in [('S0', member['state']), ('SF', state)]:
                    model = load_model(weights).eval()
                    x, t = transformed(member, data.x[keep], data.roi[keep])
                    x.requires_grad_(True)
                    probability = forward(model, member, x, t).softmax(1)[:, 1]
                    gradient = torch.autograd.grad(probability.sum(), x)[0].numpy()
                    # Reduce each column separately to preserve the float32 summation order.
                    values[patient, arm].append(np.array([.1 * gradient[:, j].mean() for j in range(8)]))
    sd = source['members'][0]['std'].numpy()
    means = performance[performance.dataset == 'D3'].groupby(['patient', 'arm']).ap.mean().unstack()
    result = []
    for feature in range(8):
        for patient in patients:
            rows = data.pid == patient
            x, y = data.x[rows, feature], data.y[rows]
            difference = (x[y == 1].mean() - x[y == 0].mean()) / sd[feature]
            result.append(dict(feature=feature, patient=patient, diff_sd=float(difference), diff_raw=float(difference * sd[feature]),
                               sens_S0=float(np.mean([v[feature] for v in values[patient, 'S0']])),
                               sens_SF=float(np.mean([v[feature] for v in values[patient, 'SF']])),
                               gain=float(means.loc[patient, 'SF'] - means.loc[patient, 'S0'])))
    return pd.DataFrame(result)


def column_reversion(data, sources, runs):
    """Measure each patient’s AUPRC loss after restoring one projection column to its source values (II-D4)."""
    records = []
    with torch.no_grad():
        for seed, source in sources.items():
            for patient in evaluable(data):
                adapted = load_adapted(runs, 'D3', seed, patient)['SF']
                keep = data.pid == patient
                predictions = {j: [] for j in range(-1, 8)}
                for member, state in zip(source['members'], adapted):
                    x, t = transformed(member, data.x[keep], data.roi[keep])
                    for feature in predictions:
                        weights = {k: v.clone() for k, v in state.items()}
                        if feature >= 0:
                            weights['proj.weight'][:, feature] = member['state']['proj.weight'][:, feature]
                        model = load_model(weights).eval()
                        predictions[feature].append(forward(model, member, x, t).softmax(1)[:, 1].numpy())
                ap = {f: average_precision_score(data.y[keep], np.mean(values, 0)) for f, values in predictions.items()}
                records.extend(dict(seed=seed, patient=patient, feature=f, loss=ap[-1] - ap[f]) for f in range(8))
    return pd.DataFrame(records)
