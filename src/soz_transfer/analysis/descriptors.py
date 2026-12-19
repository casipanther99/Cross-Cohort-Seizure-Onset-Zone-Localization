import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .common import GROUPS, evaluable


def cohort_descriptors(cohorts, atlas):
    """Summarize electrode coverage and the anatomical distribution of SOZ channels (II-D1)."""
    roi_rows, lobes, dominant, summary = [], [], [], []
    for dataset, data in cohorts.items():
        labels = pd.DataFrame(dict(patient=data.pid, roi=data.roi, y=data.y))
        labels['lobe'] = labels.roi.map(atlas.lobe_group5)
        positive = labels[labels.y == 1]
        counts = positive.groupby('patient').lobe.agg(lambda s: s.value_counts().index[0]).value_counts()
        for group in GROUPS:
            dominant.append(dict(dataset=dataset, lobe=group, count=int(counts.get(group, 0)), n_patients=int(counts.sum())))
            soz_share = float((positive.lobe == group).mean())
            channel_share = float((labels.lobe == group).mean())
            lobes.append(dict(dataset=dataset, lobe=group, soz_share=soz_share, channel_share=channel_share,
                              enrichment=soz_share / channel_share))
        for roi in atlas.index:
            local = data.roi == roi
            roi_rows.append(dict(dataset=dataset, roi=int(roi), channels=int(local.sum()),
                                 soz_channels=int(data.y[local].sum()), soz_share=float(data.y[local].sum() / data.y.sum())))
        summary.append(dict(dataset=dataset, patients=len(data.patients), evaluable_patients=len(evaluable(data)),
                            soz_positive_patients=positive.patient.nunique(), channels=len(data.y), soz_channels=int(data.y.sum()),
                            covered_rois=len(np.unique(data.roi))))
    return pd.DataFrame(roi_rows), pd.DataFrame(lobes), pd.DataFrame(dominant), pd.DataFrame(summary)


def signal_differences(cohorts, sensitivity, performance):
    rows = []
    for dataset in ('D2', 'D3'):
        data = cohorts[dataset]
        gain = performance[performance.dataset == dataset].groupby(['patient', 'arm']).ap.mean().unstack()
        for feature in (0, 7, 2, 4, 6):
            s = sensitivity[sensitivity.feature == feature]
            sd = float((s.diff_raw / s.diff_sd).iloc[0])
            for patient in evaluable(data):
                x, y = data.x[data.pid == patient, feature], data.y[data.pid == patient]
                difference = (x[y == 1].mean() - x[y == 0].mean()) / sd
                rows.append(dict(dataset=dataset, feature=feature, patient=patient, sd=sd, diff=float(difference),
                                 gain=float(gain.loc[patient, 'SF'] - gain.loc[patient, 'S0'])))
    return pd.DataFrame(rows)


def logistic_directions(cohorts, draws=500, seed=11):
    """Fit L2-regularized logistic models within each cohort and bootstrap patients (II-D4)."""
    def fit(x, y):
        standardized = (x - x.mean(0)) / (x.std(0) + 1e-10)
        return LogisticRegression(C=10., class_weight='balanced', max_iter=5000).fit(standardized, y).coef_[0]
    rng, rows = np.random.default_rng(seed), []
    for dataset, data in cohorts.items():
        x = data.x.astype(np.float64)
        coefficient = fit(x, data.y)
        boot = []
        for _ in range(draws):
            patients = rng.choice(data.patients, len(data.patients))
            index = np.concatenate([np.flatnonzero(data.pid == p) for p in patients])
            if data.y[index].min() == data.y[index].max():
                continue
            boot.append(fit(x[index], data.y[index]))
        boot = np.array(boot)
        for feature, value in enumerate(coefficient):
            low, high = np.percentile(boot[:, feature], [2.5, 97.5])
            rows.append(dict(dataset=dataset, feature=feature, coef=float(value), ci_low=float(low), ci_high=float(high),
                             frac_positive=float((boot[:, feature] > 0).mean()), n_boot=len(boot)))
    return pd.DataFrame(rows)
