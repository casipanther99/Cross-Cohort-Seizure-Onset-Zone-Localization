from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from soz_transfer.analysis import (performance, node_weights, input_substitution, parameter_adaptation,
    consistency_criteria, inner_validation, edge_contributions, feature_sensitivity, column_reversion,
    cohort_descriptors, signal_differences, logistic_directions)
from soz_transfer.analysis.common import load_data, load_sources, atlas_table
from soz_transfer.io import load_source
from soz_transfer.training.masks import enumerate_masks


def main():
    parser = argparse.ArgumentParser(description='Compute patient-level and model-level analysis tables')
    parser.add_argument('--runs', type=Path, default=ROOT / 'runs')
    parser.add_argument('--processed', type=Path, default=ROOT / 'data/processed')
    parser.add_argument('--d1-dir', type=Path, help='D1 MATLAB directory. Omit this option to load D1.npz from the processed data directory.')
    parser.add_argument('--checkpoints', type=Path, default=ROOT / 'checkpoints')
    parser.add_argument('--atlas', type=Path, default=ROOT / 'data/atlas')
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    torch.set_num_threads(1)
    for name in ('performance', 'adaptation', 'attribution', 'stats'):
        (args.output / name).mkdir(parents=True, exist_ok=True)
    def save(frame, name):
        frame.to_csv(args.output / name, index=False)
    data, sources, atlas = load_data(args.processed, args.d1_dir), load_sources(args.checkpoints), atlas_table(args.atlas)
    ap, summary = performance(args.runs, data)
    save(ap, 'performance/patient_seed_ap.csv')
    save(summary, 'performance/summary.csv')
    print('Performance tables complete', flush=True)
    weights, node_ap, contrast = node_weights(data, load_source(args.checkpoints / 'source_fixed.pt'))
    save(weights, 'attribution/patient_roi_node_weights.csv')
    save(node_ap, 'attribution/node_patient_ap.csv')
    save(contrast, 'attribution/node_patient_contrasts.csv')
    wide, agreement, correlations, means = input_substitution(weights, atlas)
    for frame, name in [(wide, 'input_substitution'), (agreement, 'lobe_sign_agreement'),
                        (correlations, 'patient_roi_rank_correlations'), (means, 'patient_roi_category_means')]:
        save(frame, f'attribution/{name}.csv')
    print('Node neutralisation and input substitution complete', flush=True)
    layers, columns, blocks, fits = parameter_adaptation(args.runs, sources)
    for frame, name in [(layers, 'tensor_updates'), (columns, 'column_updates'), (blocks, 'projection_blocks'), (fits, 'fits')]:
        save(frame, f'adaptation/{name}.csv')
    qualified, columns_summary = consistency_criteria(columns)
    save(qualified, 'adaptation/qualified_columns.csv')
    save(columns_summary, 'adaptation/column_consistency.csv')
    save(inner_validation(args.runs, sources), 'adaptation/inner_family_comparison.csv')
    masks = pd.DataFrame([dict(id=s.id, family=s.family, modules='+'.join(s.modules), parameters=s.trainable_parameters, full=s.full)
                          for s in enumerate_masks()])
    save(masks, 'adaptation/masks.csv')
    print('Parameter and inner-validation analyses complete', flush=True)
    edges = edge_contributions(data, sources, args.runs)
    np.savez_compressed(args.output / 'attribution/edge_contributions.npz', **edges)
    sensitivity = feature_sensitivity(data['D3'], sources, args.runs, ap)
    save(sensitivity, 'attribution/feature_sensitivity.csv')
    save(column_reversion(data['D3'], sources, args.runs), 'adaptation/column_reversion.csv')
    print('Attribution and parameter intervention complete', flush=True)
    for frame, name in zip(cohort_descriptors(data, atlas), ('roi_soz_share', 'lobar_enrichment', 'dominant_soz_lobe', 'cohort_summary')):
        save(frame, f'performance/{name}.csv')
    save(signal_differences(data, sensitivity, ap), 'attribution/signal_differences.csv')
    save(logistic_directions(data), 'attribution/logistic_directions.csv')
    print('Cohort descriptors complete', flush=True)


if __name__ == '__main__':
    main()
