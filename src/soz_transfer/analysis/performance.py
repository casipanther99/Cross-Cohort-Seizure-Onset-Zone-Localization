from pathlib import Path

import pandas as pd

from ..evaluation import summarise, chance_level


def performance(runs, cohorts):
    patients, summaries = [], []
    for dataset in ('D2', 'D3'):
        result = summarise(Path(runs) / dataset)
        patients.append(result['patients'].rename(columns={'pid': 'patient', 'auprc': 'ap'}).assign(dataset=dataset))
        summaries.append(result['summary'].assign(dataset=dataset, chance=chance_level(cohorts[dataset].y, cohorts[dataset].pid)))
    table = pd.concat(patients, ignore_index=True)
    order = {a: i for i, a in enumerate(('S0', 'SF', 'FTall', 'T0', 'M0', 'P0', 'RF_S', 'RF_T'))}
    table['_arm_order'] = table.arm.map(order)
    table['_family'] = table._arm_order // 3
    table = table.sort_values(['dataset', 'seed', '_family', 'patient', '_arm_order']).drop(columns=['_family', '_arm_order'])
    return table.reset_index(drop=True), pd.concat(summaries, ignore_index=True)
