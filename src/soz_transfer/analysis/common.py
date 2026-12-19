from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..io import load_cohort, load_d1, load_source

FEATURE_LABELS = ['relative power 1–80 Hz', 'peak frequency', 'spectral entropy', 'spectral centroid',
                  'spectral bandwidth', 'Hjorth activity', 'Hjorth mobility', 'zero-crossing rate']
SEEDS = range(42, 52)
ARMS = ('S0', 'SF', 'FTall', 'T0', 'M0', 'P0', 'RF_S', 'RF_T')
GROUPS = ('MTL', 'LatTemp', 'Frontal', 'Ins/Cing', 'Par/Cen/Occ')


def load_data(directory, d1_directory=None):
    if d1_directory is None:
        d1 = load_cohort(Path(directory) / 'D1.npz')
        with np.load(Path(directory) / 'D1.npz', allow_pickle=False) as raw:
            d1 = replace(d1, x=raw['x'].astype(np.float64))
    else:
        d1 = load_d1(d1_directory)
    data = {'D1': d1}
    data.update({ds: load_cohort(Path(directory) / f'{ds}.npz') for ds in ('D2', 'D3')})
    return data


def load_sources(directory, seeds=SEEDS):
    return {seed: load_source(Path(directory) / f'source_seed{seed}.pt') for seed in seeds}


def load_adapted(runs, dataset, seed, patient):
    return torch.load(Path(runs) / dataset / f'seed{seed}' / f'patient{patient:03d}' / 'adapted.pt',
                      map_location='cpu', weights_only=True)


def evaluable(data):
    return [int(p) for p in data.patients if len(np.unique(data.y[data.pid == p])) == 2]


def atlas_table(directory):
    return pd.read_csv(Path(directory) / 'roi40.csv').set_index('roi')
