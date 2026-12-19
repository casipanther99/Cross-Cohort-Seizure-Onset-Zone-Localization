import numpy as np
import pandas as pd
from scipy import stats

from . import paired_contrast, mixed_model, bh_fdr, roi_permutation, spearman_bootstrap
from ..analysis.common import FEATURE_LABELS

PRIMARY = {'D2': [('S0', 'RF_S'), ('S0', 'RF_T'), ('S0', 'T0'), ('S0', 'P0'), ('S0', 'SF'), ('S0', 'FTall')],
           'D3': [('SF', 'RF_S'), ('SF', 'RF_T'), ('SF', 'T0'), ('SF', 'P0'), ('SF', 'S0'), ('SF', 'FTall')]}
EXTRA = {'D2': [('T0', 'M0'), ('P0', 'T0')], 'D3': [('T0', 'M0'), ('P0', 'T0'), ('S0', 'T0')]}


def performance_contrasts(table):
    # The main and supplementary comparisons use separately seeded bootstrap streams.
    initial = {'D2': [('S0', 'T0'), ('S0', 'RF_S'), ('S0', 'RF_T'), ('SF', 'S0')],
               'D3': [('SF', 'S0'), ('SF', 'RF_S'), ('SF', 'RF_T'), ('SF', 'T0'), ('SF', 'FTall')]}
    rng, cache = np.random.default_rng(2026), {}
    def calculate(dataset, a, b, generator):
        t = table[table.dataset == dataset]
        patients = t.groupby(['patient', 'arm']).ap.mean().unstack()
        seeds = t.groupby(['seed', 'arm']).ap.mean().unstack()
        result = paired_contrast(patients[a], patients[b], generator)
        result.update(mixed_model(t, a, b))
        result['seeds_positive'] = f'{int((seeds[a] > seeds[b]).sum())}/{len(seeds)}'
        return result
    for ds, pairs in initial.items():
        for a, b in pairs:
            cache[ds, a, b] = calculate(ds, a, b, rng)
    rng = np.random.default_rng(2026)
    outputs = []
    for families in (PRIMARY, EXTRA):
        result = {}
        for ds, pairs in families.items():
            result[ds] = {}
            for a, b in pairs:
                if (ds, a, b) in cache:
                    value = dict(cache[ds, a, b])
                elif (ds, b, a) in cache:
                    value = dict(cache[ds, b, a])
                    for key in ('mean', 'median', 'dz', 'lmm_delta', 'lmm_d'):
                        value[key] = -value[key]
                    for key in ('t_ci95', 'boot_ci95', 'dz_ci95', 'lmm_ci95'):
                        value[key] = [-value[key][1], -value[key][0]]
                    value['win'], value['loss'] = value['loss'], value['win']
                    seeds = table[table.dataset == ds].groupby(['seed', 'arm']).ap.mean().unstack()
                    value['seeds_positive'] = f'{int((seeds[a] > seeds[b]).sum())}/{len(seeds)}'
                else:
                    value = calculate(ds, a, b, rng)
                result[ds][a + '-' + b] = value
            corrected = bh_fdr([c['lmm_p'] for c in result[ds].values()])
            for c, q in zip(result[ds].values(), corrected):
                c['lmm_p_fdr'] = float(q)
        outputs.append(result)
    return outputs


def signal_gain_statistics(table):
    result = {FEATURE_LABELS[i]: {} for i in (0, 7, 2, 4, 6)}
    for ds in ('D2', 'D3'):
        for i in (0, 7, 2, 4, 6):
            group = table[(table.dataset == ds) & (table.feature == i)].sort_values('patient')
            difference, gain = group['diff'], group.gain
            sp = stats.spearmanr(gain, difference)
            result[FEATURE_LABELS[i]][ds] = dict(n=len(group), diff=difference.tolist(), gain=gain.tolist(), sd=float(group.sd.iloc[0]),
                raw_mean=float(difference.mean() * group.sd.iloc[0]), sd_units_mean=float(difference.mean()),
                dz=float(difference.mean() / difference.std(ddof=1)), pos=int((difference > 0).sum()),
                p_diff=float(stats.ttest_1samp(difference, 0).pvalue), rho=float(sp.statistic), p_rho=float(sp.pvalue))
        for key in ('p_diff', 'p_rho'):
            corrected = bh_fdr([result[FEATURE_LABELS[i]][ds][key] for i in (0, 7, 2, 4, 6)])
            for i, value in zip((0, 7, 2, 4, 6), corrected):
                result[FEATURE_LABELS[i]][ds][key + '_fdr'] = float(value)
    return result


def reversion_statistics(table, seed=5):
    means = table.groupby(['patient', 'feature']).loss.mean().unstack()
    rng, rows = np.random.default_rng(seed), []
    for feature in range(8):
        v = means[feature].to_numpy()
        boot = v[rng.integers(0, len(v), (10000, len(v)))].mean(1)
        low, high = np.percentile(boot, [2.5, 97.5])
        rows.append(dict(feature=feature, mean=float(v.mean()), ci_low=float(low), ci_high=float(high), dz=float(v.mean() / v.std(ddof=1))))
        # The plotted patient jitter shares the bootstrap generator.
        rng.uniform(-.15, .15, len(v))
    return pd.DataFrame(rows)


def node_neutralisation_statistics(table, seed=2026):
    """Reset the bootstrap generator for each paired node neutralization contrast."""
    result = {}
    for (dataset, template), group in table.groupby(['dataset', 'template']):
        key = dataset + '/' + template
        result[key] = paired_contrast(group.ap_full, group.ap_neutral, np.random.default_rng(seed))
        if dataset == 'D1':
            result[key + '/heldout'] = paired_contrast(group.ap_full_heldout, group.ap_neutral_heldout,
                                                      np.random.default_rng(seed))
    return result


def feature_intervention_statistics(reversion, sensitivity):
    means = reversion.groupby(['patient', 'feature']).loss.mean().unstack()
    rows = []
    for feature in (0, 7, 2, 4, 6):
        values = means[feature].to_numpy()
        rng = np.random.default_rng(20261112 + feature)
        boot = values[rng.integers(0, len(values), (10000, len(values)))].mean(1)
        low, high = np.percentile(boot, [2.5, 97.5])
        group = sensitivity[sensitivity.feature == feature].sort_values('patient')
        correlation = spearman_bootstrap(group.diff_sd, group.gain)
        rows.append(dict(feature=feature, loss=float(values.mean()), loss_low=float(low), loss_high=float(high),
                         rho=correlation['rho'], rho_low=correlation['ci95'][0], rho_high=correlation['ci95'][1]))
    return pd.DataFrame(rows)


def adaptation_statistics(layers, columns, fits, inner):
    result = {}
    for dataset in ('D2', 'D3'):
        tensors = {}
        for parameter, group in layers[layers.dataset == dataset].groupby('parameter'):
            tensors[parameter] = dict(median=float(group.relative_norm.median()), changed=int((group.relative_norm > 0).sum()), n=len(group))
        f = fits[fits.dataset == dataset]
        d = inner[inner.dataset == dataset].difference
        feature_columns = {}
        selected = columns[(columns.dataset == dataset) & (columns.parameter == 'proj.weight')]
        for feature, group in selected.groupby('feature'):
            feature_columns[FEATURE_LABELS[feature]] = dict(median=float(group.delta_norm.median()),
                                                          changed=int((group.delta_norm > 0).sum()), n=len(group))
        result[dataset] = dict(n=len(f), tensors=tensors, columns=feature_columns,
                               blocks={k: int(v) for k, v in f.update_block.value_counts().items()},
                               inner_graph_minus_proj=dict(median=float(d.median()), graph_better=int((d > 0).sum()), n=len(d)))
    return result


def edge_statistics(edges, atlas):
    keys = [('D1', 'S0'), ('D2', 'S0'), ('D3', 'S0'), ('D3', 'SF')]
    means, result, lobes = {}, {}, []
    iu = edges['iu']
    for ds, arm in keys:
        values = edges['values'][(edges['cohort'] == ds) & (edges['arm'] == arm)]
        m = values.sum(1).mean(0)
        means[ds + '_' + arm] = m
        ga, gb = atlas.lobe_group.loc[iu[0] + 1].to_numpy(), atlas.lobe_group.loc[iu[1] + 1].to_numpy()
        for group in atlas.lobe_group.unique():
            touching = (ga == group) | (gb == group)
            lobes.append(dict(dataset=ds, arm=arm, lobe=group, net=float(m[touching].sum()),
                              absolute_share=float(np.abs(m[touching]).sum() / np.abs(m).sum())))
    for a, b in [('D1_S0', 'D2_S0'), ('D1_S0', 'D3_S0'), ('D3_S0', 'D3_SF')]:
        x, y = means[a], means[b]
        value = roi_permutation(x * 1e3, y * 1e3, iu)
        topx, topy = set(np.argsort(-np.abs(x))[:30]), set(np.argsort(-np.abs(y))[:30])
        value.update(shared_top30=len(topx & topy), same_sign=int(sum(np.sign(x[i]) == np.sign(y[i]) for i in topx & topy)))
        result[a + '~' + b] = value
    edge_rows = [dict(dataset=ds, arm=arm, roi_a=int(iu[0, i] + 1), roi_b=int(iu[1, i] + 1), contribution=float(value))
                 for ds, arm in keys for i, value in enumerate(means[ds + '_' + arm])]
    return result, pd.DataFrame(lobes), pd.DataFrame(edge_rows)
