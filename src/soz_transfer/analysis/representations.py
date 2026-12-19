import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from ..graph import BANDS, ROIS, aggregate_sc, empirical_fc, prior_fc, gap_fill, normalize_adjacency
from ..training.common import load_model, tensor, transformed

TEMPLATES = ('shared', 'indiv_h', 'rebuilt', 'indiv_hfc')


def node_embedding(model, h, af, asc):
    return torch.relu(model.W2(asc @ torch.relu(model.W1(af @ h))))


def logit_probability(model, x, t, u):
    output = model.classifier(torch.relu(model.proj(torch.cat([x, t @ u], 1))))
    return ((output[:, 1] - output[:, 0]).numpy().astype(np.float64),
            output.softmax(1)[:, 1].numpy().astype(np.float64))


def node_weights(cohorts, source):
    """Estimate ROI contributions and patient AUPRC after embedding replacement (II-D1)."""
    d1 = cohorts['D1']
    fc_all = {b: list(d1.fc[b].values()) for b in BANDS}
    roi_cells = [d1.roi[d1.pid == p] for p in d1.patients]
    labels = [np.flatnonzero(d1.y[d1.pid == p]) for p in d1.patients]
    sc = aggregate_sc(d1.sc, d1.roi, ROIS)
    prior = prior_fc(fc_all, roi_cells, labels)
    def graph(fc, roi):
        return tensor(normalize_adjacency(gap_fill(empirical_fc(fc, roi), prior, sc)))
    rebuilt = graph(fc_all, roi_cells)
    counts = np.bincount(d1.roi, minlength=41)[1:].astype(float)
    members = source['members']
    models = [load_model(m['state']).eval() for m in members]
    heldout = {p: i for i, m in enumerate(members) for p in m['val_patients']}
    roi_rows, ap_rows, contrasts = [], [], []
    with torch.no_grad():
        for dataset, data in cohorts.items():
            for patient in data.patients:
                rows = data.pid == patient
                y, roi = data.y[rows], data.roi[rows]
                if len(np.unique(y)) < 2:
                    continue
                individual = graph({b: [data.fc[b][int(patient)]] for b in BANDS}, [roi])
                values = {t: {k: [] for k in ('prob', 'neutral', 'weight')} for t in TEMPLATES}
                for member, model in zip(members, models):
                    x, t = transformed(member, data.x[rows], roi)
                    h_ind = member['h'].clone()
                    for r in np.unique(roi):
                        h_ind[r - 1] = x[roi == r].mean(0)
                    context = {'shared': (member['h'], member['af']), 'indiv_h': (h_ind, member['af']),
                               'rebuilt': (member['h'], rebuilt), 'indiv_hfc': (h_ind, individual)}
                    for template, (h, af) in context.items():
                        u = node_embedding(model, h, af, member['asc'])
                        base = context['shared' if template in ('shared', 'indiv_h') else 'rebuilt']
                        neutral = tensor(counts @ node_embedding(model, *base, member['asc']).numpy() / counts.sum())
                        logits, probability = logit_probability(model, x, t, u)
                        _, neutral_probability = logit_probability(model, x, t, neutral.expand_as(u))
                        weight = np.empty(len(y))
                        for r in np.unique(roi):
                            modified = u.clone()
                            modified[r - 1] = neutral
                            local = roi == r
                            weight[local] = logits[local] - logit_probability(model, x[local], t[local], modified)[0]
                        for key, value in [('prob', probability), ('neutral', neutral_probability), ('weight', weight)]:
                            values[template][key].append(value)
                for template in TEMPLATES:
                    v = {k: np.array(a) for k, a in values[template].items()}
                    weight = v['weight'].mean(0)
                    record = dict(dataset=dataset, patient=int(patient), template=template, n=len(y), n_soz=int(y.sum()),
                                  ap_full=average_precision_score(y, v['prob'].mean(0)),
                                  ap_neutral=average_precision_score(y, v['neutral'].mean(0)),
                                  ap_node_only=average_precision_score(y, weight), prevalence=float(y.mean()))
                    if dataset == 'D1':
                        i = heldout[patient]
                        record.update(ap_full_heldout=average_precision_score(y, v['prob'][i]),
                                      ap_neutral_heldout=average_precision_score(y, v['neutral'][i]),
                                      ap_node_only_heldout=average_precision_score(y, v['weight'][i]))
                    ap_rows.append(record)
                    contrasts.append(dict(dataset=dataset, patient=int(patient), template=template,
                                          difference=weight[y == 1].mean() - weight[y == 0].mean()))
                    # Store one mean per patient and ROI.
                    local = pd.DataFrame({'roi': roi, 'node_weight': weight, 'label': y})
                    summary = local.groupby('roi').agg(node_weight=('node_weight', 'mean'), soz_fraction=('label', 'mean'), n=('label', 'size'))
                    roi_rows.extend(dict(dataset=dataset, template=template, patient=int(patient), roi=int(r), **row.to_dict())
                                    for r, row in summary.iterrows())
    return pd.DataFrame(roi_rows), pd.DataFrame(ap_rows), pd.DataFrame(contrasts)


def input_substitution(weights, atlas):
    """Compare ROI weights across graph inputs and by SOZ status within patients (II-D1)."""
    d1 = weights[weights.dataset == 'D1']
    wide = d1.pivot_table(index=['patient', 'roi'], columns='template', values='node_weight').dropna().reset_index()
    wide = wide.merge(d1[d1.template == 'shared'][['patient', 'roi', 'soz_fraction']], on=['patient', 'roi'])
    wide['lobe'] = wide.roi.map(atlas.lobe_group5)
    wide['agree'] = np.sign(wide.shared) == np.sign(wide.indiv_hfc)
    agreement = wide.groupby('lobe').agg(n=('agree', 'size'), sign_agree=('agree', 'mean')).reset_index()
    correlations = pd.DataFrame([dict(patient=int(p), rho=spearmanr(g.shared, g.indiv_hfc).statistic, n_roi=len(g))
                                 for p, g in wide.groupby('patient') if len(g) >= 3])
    means = wide.assign(soz_roi=wide.soz_fraction > 0).groupby(['patient', 'soz_roi'])[['shared', 'indiv_hfc']].mean().reset_index()
    return wide, agreement, correlations, means
