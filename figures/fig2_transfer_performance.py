from matplotlib.lines import Line2D
from style import *


def main():
    args = arguments('Transfer performance and paired method comparisons')
    table = pd.read_csv(args.results / 'performance/patient_seed_ap.csv')
    summary = pd.read_csv(args.results / 'performance/summary.csv')
    contrasts = read_json(args.results / 'stats/performance_contrasts.json')
    arms = ['S0', 'RF_S', 'RF_T', 'T0', 'M0', 'P0', 'SF', 'FTall']
    colors = ['#0072B2', '#6A51A3', '#AA91C2', '#888888', '#AAAAAA', '#E69F00', '#D55E00', '#EEAB87']
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), gridspec_kw={'width_ratios': [1.5, 1]})
    rng = np.random.default_rng(7)
    for row, dataset in enumerate(('D2', 'D3')):
        t = table[table.dataset == dataset]
        seeds = t.groupby(['seed', 'arm']).ap.mean().unstack()
        patients = t.groupby(['patient', 'arm']).ap.mean().unstack()
        ax = axes[row, 0]
        for i, (arm, color) in enumerate(zip(arms, colors)):
            v = seeds[arm]
            ax.bar(i, v.mean(), .62, color=color, alpha=.35)
            ax.errorbar(i, v.mean(), yerr=v.std(ddof=1), color='black', capsize=3)
            ax.scatter(i + rng.uniform(-.2, .2, len(patients)), patients[arm], color=color, s=14, edgecolor='black', lw=.25)
        chance = summary[summary.dataset == dataset].chance.iloc[0]
        ax.axhline(chance, color='#444', ls='--', label=f'Random level {chance:.3f}')
        ax.set_xticks(range(8), arms)
        ax.set_ylim(-.02, 1.02)
        ax.set_ylabel('Patient AUPRC')
        ax.legend(frameon=False, fontsize=7)
        panel(ax, 'ac'[row], f'{dataset}: model performance')
        ax = axes[row, 1]
        values = contrasts[dataset]
        for i, (name, c) in enumerate(values.items()):
            y = len(values)-1-i
            a, b = name.split('-')
            d = seeds[a]-seeds[b]
            ax.plot([d.min(), d.max()], [y+.22]*2, color='#ccc', lw=4)
            ax.errorbar(c['mean'], y, xerr=[[c['mean']-c['boot_ci95'][0]], [c['boot_ci95'][1]-c['mean']]],
                        fmt='o', color='#777', mfc='white', capsize=2)
            ax.errorbar(c['lmm_delta'], y-.22, xerr=[[c['lmm_delta']-c['lmm_ci95'][0]], [c['lmm_ci95'][1]-c['lmm_delta']]],
                        fmt='s', color='black', capsize=2, ms=4)
            ax.text(1.02, y-.22, stars(c['lmm_p_fdr']), transform=ax.get_yaxis_transform(), va='center')
        ax.set_yticks(range(len(values)), [n.replace('-', ' − ') for n in list(values)[::-1]])
        ax.axvline(0, color='#888', ls='--', lw=.8)
        ax.set_xlabel('ΔAUPRC')
        panel(ax, 'bd'[row], f'{dataset}: paired contrasts')
    fig.legend(handles=[Line2D([], [], color='#ccc', lw=4, label='Range across seeds'),
                        Line2D([], [], marker='o', mfc='white', color='#777', label='Patient mean and 95% bootstrap CI'),
                        Line2D([], [], marker='s', color='black', label='Mixed-model estimate and 95% CI')],
               loc='lower center', ncol=3, frameon=False)
    fig.text(.5, .05, 'Bars: seed mean ± SD; points: patient means. *** q < .001; ** q < .01; * q < .05; n.s. otherwise.', ha='center', fontsize=7)
    fig.tight_layout(rect=(0, .08, .97, 1), h_pad=3, w_pad=3)
    save(fig, 'Fig2', args.output)


if __name__ == '__main__':
    main()
