from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from soz_transfer.io import write_json
from soz_transfer.stats import paired_contrast
from soz_transfer.stats.summaries import (performance_contrasts, signal_gain_statistics, reversion_statistics,
                                         adaptation_statistics, edge_statistics, feature_intervention_statistics,
                                         node_neutralisation_statistics)
from soz_transfer.analysis.common import atlas_table


def main():
    parser = argparse.ArgumentParser(description='Statistical summaries of transfer and representation analyses')
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    parser.add_argument('--atlas', type=Path, default=ROOT / 'data/atlas')
    args = parser.parse_args()
    output = args.results / 'stats'
    output.mkdir(parents=True, exist_ok=True)
    def read(name):
        return pd.read_csv(args.results / name, float_precision='round_trip')
    main_stats, extra = performance_contrasts(read('performance/patient_seed_ap.csv'))
    write_json(output / 'performance_contrasts.json', main_stats)
    write_json(output / 'supplementary_contrasts.json', extra)
    print('Performance contrasts complete', flush=True)
    adaptation = adaptation_statistics(read('adaptation/tensor_updates.csv'), read('adaptation/column_updates.csv'),
                                       read('adaptation/fits.csv'), read('adaptation/inner_family_comparison.csv'))
    write_json(output / 'adaptation.json', adaptation)
    reversion_statistics(read('adaptation/column_reversion.csv')).to_csv(output / 'column_reversion.csv', index=False)
    write_json(output / 'signal_gain.json', signal_gain_statistics(read('attribution/signal_differences.csv')))
    with np.load(args.results / 'attribution/edge_contributions.npz', allow_pickle=False) as edges:
        comparisons, lobes, mean_edges = edge_statistics(edges, atlas_table(args.atlas))
    write_json(output / 'edge_comparisons.json', comparisons)
    lobes.to_csv(output / 'edge_lobe_contributions.csv', index=False)
    mean_edges.to_csv(output / 'edge_means.csv', index=False)
    print('Edge permutations and signal comparisons complete', flush=True)
    ranking = read('attribution/patient_roi_rank_correlations.csv')
    means = read('attribution/patient_roi_category_means.csv')
    regional = dict(rank_rho_median=float(ranking.rho.median()), rank_n=len(ranking), soz_minus_non={})
    for template in ('shared', 'indiv_hfc'):
        wide = means.pivot(index='patient', columns='soz_roi', values=template).dropna()
        regional['soz_minus_non'][template] = paired_contrast(wide[True], wide[False])
    nodes = read('attribution/patient_roi_node_weights.csv')
    d1 = nodes[(nodes.dataset == 'D1') & (nodes.template == 'shared')].groupby('roi').node_weight.agg(['mean', 'size'])
    shares = read('performance/roi_soz_share.csv').query('dataset == "D1"').set_index('roi').soz_share
    regional['profile_all_roi_rho'] = float(spearmanr(d1['mean'], shares.loc[d1.index]).statistic)
    regional['profile_all_roi_n'] = len(d1)
    d1 = d1[d1['size'] >= 3]
    regional['profile_soz_rho'] = float(spearmanr(d1['mean'], shares.loc[d1.index]).statistic)
    regional['profile_n_rois'] = len(d1)
    write_json(output / 'regional_representation.json', regional)
    node_ap = read('attribution/node_patient_ap.csv')
    write_json(output / 'node_neutralisation.json', node_neutralisation_statistics(node_ap))
    sensitivity = read('attribution/feature_sensitivity.csv')
    records = []
    for feature, group in sensitivity.groupby('feature'):
        d = group.sens_SF - group.sens_S0
        records.append(dict(feature=feature, S0=group.sens_S0.mean(), SF=group.sens_SF.mean(),
                            difference=d.mean(), dz=d.mean() / d.std(ddof=1), positive=int((d > 0).sum()), n=len(d)))
    pd.DataFrame(records).to_csv(output / 'sensitivity.csv', index=False)
    feature_intervention_statistics(read('adaptation/column_reversion.csv'), sensitivity).to_csv(
        output / 'feature_interventions.csv', index=False)
    print('Representation and sensitivity summaries complete', flush=True)


if __name__ == '__main__':
    main()
