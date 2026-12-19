import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..training.masks import enumerate_masks
from .common import load_adapted


def parameter_adaptation(runs, sources):
    """Average tensor and column updates across ensemble members in each outer fit (II-D2)."""
    layers, columns, blocks, fits = [], [], [], []
    specs = {s.id: s for s in enumerate_masks()}
    for dataset in ('D2', 'D3'):
        for seed, source in sources.items():
            for folder in sorted((Path(runs) / dataset / f'seed{seed}').glob('patient*')):
                patient = int(folder.name.removeprefix('patient'))
                adapted = load_adapted(runs, dataset, seed, patient)['SF']
                selected = json.loads((folder / 'selection.json').read_text())['SF']
                metadata = dict(dataset=dataset, seed=seed, patient=patient)
                changed_modules = set()
                for key in source['members'][0]['state']:
                    delta, relative, counts = [], [], []
                    for member, state in zip(source['members'], adapted):
                        a, b = member['state'][key].numpy(), state[key].numpy()
                        d = b - a
                        delta.append(float(np.linalg.norm(d)))
                        relative.append(float(np.linalg.norm(d) / (np.linalg.norm(a) + 1e-12)))
                        counts.append(int((d != 0).sum()))
                    layers.append(dict(metadata, parameter=key, delta_norm=np.mean(delta), relative_norm=np.mean(relative), changed_coordinates=np.mean(counts)))
                    if max(counts) > 0:
                        changed_modules.add({'W1': 'W1', 'W2': 'W2', 'proj': 'P', 'classifier': 'head'}[key.split('.')[0]])
                for key in ('proj.weight', 'W1.weight'):
                    for j in range(8):
                        norms, relative = [], []
                        for member, state in zip(source['members'], adapted):
                            a, b = member['state'][key][:, j].numpy(), state[key][:, j].numpy()
                            norms.append(float(np.linalg.norm(b - a)))
                            relative.append(float(np.linalg.norm(b - a) / (np.linalg.norm(a) + 1e-12)))
                        columns.append(dict(metadata, parameter=key, feature=j, delta_norm=np.mean(norms), relative_norm=np.mean(relative)))
                for name, section in [('feature', slice(0, 8)), ('graph', slice(8, 40))]:
                    values = []
                    for member, state in zip(source['members'], adapted):
                        a = member['state']['proj.weight'].numpy()
                        d = state['proj.weight'].numpy() - a
                        values.append(np.linalg.norm(d[:, section]) / np.linalg.norm(a[:, section]))
                    blocks.append(dict(metadata, block=name, relative_norm=float(np.mean(values))))
                graph = bool(changed_modules & {'W1', 'W2'})
                kind = ('P + graph' if graph else 'P only') if 'P' in changed_modules else ('graph without P' if graph else 'head only')
                fits.append(dict(metadata, **selected, modules='+'.join(specs[selected['spec_id']].modules), update_block=kind))
    return pd.DataFrame(layers), pd.DataFrame(columns), pd.DataFrame(blocks), pd.DataFrame(fits)


def consistency_criteria(columns):
    """Identify consistently updated projection columns in D3 (II-D2).

    A seed qualifies when the column changes in more than half its fits.
    A column qualifies with at least five such seeds. Summary statistics
    use only positive update norms from qualifying seeds."""
    table = columns[(columns.dataset == 'D3') & (columns.parameter == 'proj.weight')].copy()
    table['changed'] = table.delta_norm > 0
    table['qual_seed'] = table.groupby(['seed', 'feature']).changed.transform('mean') > .5
    table['participates'] = table.qual_seed & table.changed
    table['value_plotted'] = table.delta_norm.where(table.participates, 0.)
    counts = table.drop_duplicates(['seed', 'feature']).groupby('feature').qual_seed.sum()
    table['n_qual_seeds'] = table.feature.map(counts).astype(int)
    summary = []
    for feature, group in table.groupby('feature'):
        values = group.loc[group.participates, 'delta_norm']
        summary.append(dict(feature=int(feature), n_qual_seeds=int(counts[feature]), included=bool(counts[feature] >= 5),
                            changed_fits=int(group.changed.sum()), participating_fits=len(values), mean=values.mean(), median=values.median()))
    return table, pd.DataFrame(summary)


def inner_validation(runs, sources):
    """Subtract the best projection-only validation AUPRC from the best score allowing graph updates (II-D2)."""
    specs = {s.id: s for s in enumerate_masks()}
    rows = []
    for dataset in ('D2', 'D3'):
        for seed in sources:
            for path in sorted((Path(runs) / dataset / f'seed{seed}').glob('patient*/inner_scores.json')):
                scores = json.loads(path.read_text())
                graph, projection = [], []
                for entry in scores:
                    spec = specs[entry['spec_id']]
                    if spec.full:
                        continue
                    values = [s['inner_score'] for s in entry['scores']]
                    if set(spec.modules) & {'W1', 'W2'}:
                        graph.extend(values)
                    if set(spec.modules) == {'P'}:
                        projection.extend(values)
                rows.append(dict(dataset=dataset, seed=seed, patient=int(path.parent.name.removeprefix('patient')),
                                 graph=max(graph), projection=max(projection), difference=max(graph) - max(projection)))
    return pd.DataFrame(rows)
