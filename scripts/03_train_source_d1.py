import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from soz_transfer.io import load_d1, read_config, save_source
from soz_transfer.training import train_source


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--d1-dir', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--output', type=Path, default=ROOT / 'checkpoints')
    args = parser.parse_args()
    torch.set_num_threads(1)
    seeds = read_config('seeds.yaml')['seeds'] if args.seeds is None else args.seeds
    d1 = load_d1(args.d1_dir)
    cfg = read_config('source_d1.yaml')
    for seed in seeds:
        source = train_source(d1, seed, cfg)
        save_source(source, args.output / f'source_seed{seed}.pt')


if __name__ == '__main__':
    main()
