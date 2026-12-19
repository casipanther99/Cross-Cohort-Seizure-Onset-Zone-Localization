import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from soz_transfer.io import load_cohort, load_connectome, load_d1, load_source, read_config
from soz_transfer.training import run_lopo
from soz_transfer.training.baselines import fit_rf_source
from soz_transfer.training.masks import enumerate_masks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['D2', 'D3'], required=True)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--d1-dir', type=Path, required=True)
    parser.add_argument('--connectome', type=Path, required=True, help='NPZ with stline and labels arrays')
    parser.add_argument('--checkpoints', type=Path, default=ROOT / 'checkpoints')
    parser.add_argument('--fixed-source', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs')
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--patients', type=int, nargs='+')
    parser.add_argument('--spec-ids', nargs='+')
    parser.add_argument('--lrs', type=float, nargs='+')
    parser.add_argument('--epochs', type=int, nargs='+')
    args = parser.parse_args()
    if args.workers < 1 or (args.lrs is not None and min(args.lrs) <= 0) or (args.epochs is not None and min(args.epochs) < 1):
        parser.error('Workers, learning rates and epochs must be positive')
    specs = enumerate_masks()
    if args.spec_ids is not None:
        if set(args.spec_ids) - {s.id for s in specs}:
            parser.error('Unknown mask identifier')
        specs = [s for s in specs if s.id in args.spec_ids]
        if not any(s.full for s in specs) or not any(not s.full for s in specs):
            parser.error('Selection requires full and selective masks')
    torch.set_num_threads(1)
    dataset = load_cohort(args.data if args.data is not None else ROOT / 'data' / 'processed' / f'{args.dataset}.npz')
    if args.patients is not None and set(args.patients) - set(dataset.patients):
        parser.error('Unknown patient identifier')
    d1 = load_d1(args.d1_dir)
    connectome = load_connectome(args.connectome)
    cfg = read_config('baselines.yaml')
    fixed = load_source(args.fixed_source if args.fixed_source is not None else ROOT / cfg['P0']['source_folds'])
    rf_source = fit_rf_source(d1, cfg)
    seeds = read_config('seeds.yaml')['seeds'] if args.seeds is None else args.seeds
    for seed in seeds:
        source = load_source(args.checkpoints / f'source_seed{seed}.pt')
        run_lopo(dataset, seed, source, d1, fixed, connectome, args.output / args.dataset,
                 specs=specs, lrs=args.lrs, epochs=args.epochs, workers=args.workers,
                 baseline_cfg=cfg, patients=args.patients, rf_source=rf_source)


if __name__ == '__main__':
    main()
