import numpy as np
import pytest
import torch

from soz_transfer.graph import BANDS
from soz_transfer.io import Cohort, read_config
from soz_transfer.training import train_source


@pytest.fixture(scope='session', autouse=True)
def cpu_threads():
    torch.set_num_threads(1)


@pytest.fixture(scope='session')
def cohorts():
    rng = np.random.default_rng(117)
    table = rng.uniform(0.1, 1, (4, 4))
    table = (table + table.T) / 2
    def make(n_patients, target=False):
        pid = np.repeat(np.arange(1, n_patients + 1), 8)
        roi = np.tile(np.arange(1, 5), 2 * n_patients)
        y = np.tile([0, 0, 1, 0, 1, 0, 0, 1], n_patients)
        x = rng.normal(size=(len(y), 8)) + y[:, None] * 0.4
        if target:
            x = x.astype(np.float32)
        fc = {b: {} for b in BANDS}
        for b in BANDS:
            for p in np.unique(pid):
                a = rng.uniform(0.1, 0.9, (8, 8))
                fc[b][int(p)] = (a + a.T) / 2
        return Cohort(x, y, pid, roi, np.arange(len(y)), table[np.ix_(roi - 1, roi - 1)], fc, roi.copy())
    return make(10), make(5, True), (table, np.arange(1, 5))


@pytest.fixture(scope='session')
def source(cohorts):
    cfg = dict(read_config('source_d1.yaml'), max_epochs=2, patience=2)
    return train_source(cohorts[0], 42, cfg)
