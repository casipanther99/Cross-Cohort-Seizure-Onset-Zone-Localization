from pathlib import Path
import argparse
import json
import logging

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['relative power', 'peak frequency', 'spectral entropy', 'spectral centroid', 'spectral bandwidth',
            'Hjorth activity', 'Hjorth mobility', 'zero-crossing rate']
FEATURE_LABELS = ['relative power 1–80 Hz'] + FEATURES[1:]
FEATURE_COLORS = ['#0072B2', '#E69F00', '#6A51A3', '#56B4E9', '#AA6F39', '#CC79A7', '#7F7F7F', '#222222']
COHORT_COLORS = {'D1': '#555555', 'D2': '#0072B2', 'D3': '#D55E00'}
LOBE_COLORS = {'Frontal': '#E69F00', 'Ins/Cing': '#56B4E9', 'MTL': '#6A51A3', 'LatTemp': '#CC79A7',
               'Par/Cen': '#888888', 'Occ': '#CCCCCC', 'Par/Cen/Occ': '#888888'}
LOBE_LABELS = {'Frontal': 'frontal', 'Ins/Cing': 'insula / cingulate', 'MTL': 'mesial temporal',
               'LatTemp': 'lateral / basal temporal', 'Par/Cen': 'parietal / central', 'Occ': 'occipital',
               'Par/Cen/Occ': 'parietal / central / occipital'}
plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none', 'pdf.fonttype': 42})
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    parser.add_argument('--atlas', type=Path, default=ROOT / 'data/atlas')
    parser.add_argument('--output', type=Path, default=ROOT / 'figures/output')
    return parser.parse_args()


def read_json(path):
    return json.loads(Path(path).read_text())


def save(fig, name, output, tight=True):
    output.mkdir(parents=True, exist_ok=True)
    for suffix in ('svg', 'pdf'):
        fig.savefig(output / f'{name}.{suffix}', bbox_inches='tight' if tight else None)
    plt.close(fig)


def panel(ax, letter, title):
    ax.set_title(title, loc='left', pad=13)
    ax.annotate(letter, (0, 1), xytext=(-20, 13), xycoords='axes fraction', textcoords='offset points',
                fontsize=11, fontweight='bold', va='baseline')


def se(values):
    return np.std(values, ddof=1) / np.sqrt(len(values))


def stars(p):
    return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else 'n.s.'


def signal_panel(ax, feature, differences, statistics):
    for dataset, marker in [('D2', 'o'), ('D3', '^')]:
        g = differences[(differences.dataset == dataset) & (differences.feature == feature)]
        v = statistics[FEATURE_LABELS[feature]][dataset]
        ax.scatter(g.gain, g['diff'], s=20, marker=marker, edgecolors=FEATURE_COLORS[feature],
                   facecolors='none' if dataset == 'D2' else FEATURE_COLORS[feature],
                   label=f"{dataset}: ρ {v['rho']:+.2f}, q {v['p_rho_fdr']:.3f}")
        slope, intercept = np.polyfit(g.gain, g['diff'], 1)
        xx = np.array([g.gain.min(), g.gain.max()])
        ax.plot(xx, slope * xx + intercept, color=FEATURE_COLORS[feature], ls='--' if dataset == 'D2' else '-', lw=.8)
    ax.axhline(0, color='#aaa', lw=.6)
    ax.axvline(0, color='#aaa', lw=.6)
    ax.set_xlabel('AUPRC gain, SF − S0')
    ax.set_ylabel(f'SOZ − non-SOZ {FEATURES[feature]}\n(D1 SD units)')
    ax.legend(frameon=False, fontsize=7)


def sensitivity_panel(ax, feature, data):
    g = data[data.feature == feature]
    for row in g.itertuples():
        ax.plot([0, 1], [row.sens_S0, row.sens_SF], color=FEATURE_COLORS[feature], alpha=.5, marker='o', ms=2)
    ax.plot([0, 1], [g.sens_S0.mean(), g.sens_SF.mean()], color='black', lw=1.8)
    d = g.sens_SF - g.sens_S0
    ax.text(.02, .98, f'$d_z$ {d.mean()/d.std(ddof=1):+.2f}', transform=ax.transAxes, va='top', fontsize=7)
    ax.set_xticks([0, 1], ['S0', 'SF'])
    ax.set_xlim(-.3, 1.3)
    ax.set_ylabel('ΔP(SOZ) per +0.1 SD')
    ax.axhline(0, color='#aaa', lw=.6)


def coefficient_panel(ax, feature, coefficients):
    for i, dataset in enumerate(('D1', 'D2', 'D3')):
        row = coefficients[(coefficients.dataset == dataset) & (coefficients.feature == feature)].iloc[0]
        ax.errorbar(row.coef, 2-i, xerr=[[row.coef-row.ci_low], [row.ci_high-row.coef]], fmt='o',
                    color=COHORT_COLORS[dataset], ms=4, capsize=2)
    ax.set_yticks([2, 1, 0], ['D1', 'D2', 'D3'])
    ax.axvline(0, color='#aaa', lw=.7)
    ax.set_xlabel('Standardized L2-logistic coefficient\n(95% patient bootstrap)')


def update_strip(ax, rows, dataset, rng):
    """Plot relative updates below and count fits with positive updates from the right."""
    counts = [int((v > 0).sum()) for v in rows]
    n = len(rows[0])
    if not n or any(len(v) != n for v in rows):
        raise ValueError(f'Inconsistent fit counts for {dataset}')
    top = ax.twiny()
    top.set_xlim(n, 0)
    top.set_xticks([n, n // 2, 0])
    top.spines['top'].set_visible(True)
    top.set_zorder(ax.get_zorder() - 1)
    ax.patch.set_visible(False)
    top.barh(range(len(rows)), counts, height=.54, color='#dfdfdf')
    ax.text(1.04, .5, f'Changed {dataset} fits', transform=ax.transAxes,
            rotation=90, va='center', ha='left')
    for j, values in enumerate(rows):
        ax.scatter(values, j + rng.uniform(-.16, .16, n), s=5.3, lw=0,
                   color={'D2': '#2a78d6', 'D3': '#d1495b'}[dataset], alpha=.49)
        ax.vlines(np.median(values), j-.28, j+.28, color='black', lw=1.45)
    ax.set_ylim(len(rows)-.5, -.5)
    ax.set_xlabel(r'$R_\theta$')
    return top
