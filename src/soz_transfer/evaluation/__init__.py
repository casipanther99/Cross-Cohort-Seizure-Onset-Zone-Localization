from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def patient_auprc(y, p, pid):
    y, p, pid = np.asarray(y), np.asarray(p), np.asarray(pid)
    rows = [(int(q), float(average_precision_score(y[pid == q], p[pid == q])))
            for q in np.unique(pid) if len(np.unique(y[pid == q])) == 2]
    return pd.DataFrame(rows, columns=['pid', 'auprc'])


def macro_ap(y, p, pid):
    return float(patient_auprc(y, p, pid)['auprc'].mean())


def chance_level(y, pid):
    y, pid = np.asarray(y), np.asarray(pid)
    return float(np.mean([y[pid == p].mean() for p in np.unique(pid) if len(np.unique(y[pid == p])) == 2]))


def summarise(dataset):
    rows = []
    for path in sorted(Path(dataset).glob('seed*/patient*/predictions.npz')):
        seed = int(path.parent.parent.name.removeprefix('seed'))
        with np.load(path, allow_pickle=False) as data:
            for key in data.files:
                if key.startswith('prob_') and not key.startswith('prob_members_'):
                    table = patient_auprc(data['y'], data[key], data['pid'])
                    rows.extend(dict(seed=seed, arm=key.removeprefix('prob_'), pid=int(row.pid), auprc=row.auprc)
                                for row in table.itertuples())
    patients = pd.DataFrame(rows, columns=['seed', 'arm', 'pid', 'auprc'])
    seeds = patients.groupby(['seed', 'arm'], as_index=False)['auprc'].mean()
    summary = seeds.groupby('arm', as_index=False)['auprc'].agg(mean='mean', sd='std')
    return {'patients': patients, 'seeds': seeds, 'summary': summary}
