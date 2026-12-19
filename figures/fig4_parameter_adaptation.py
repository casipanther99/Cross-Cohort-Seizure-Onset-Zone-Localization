from style import *


def main():
    args = arguments('Parameter update magnitudes and selected adaptation blocks')
    layers = pd.read_csv(args.results / 'adaptation/tensor_updates.csv')
    inner = pd.read_csv(args.results / 'adaptation/inner_family_comparison.csv')
    fits = pd.read_csv(args.results / 'adaptation/fits.csv')
    points = pd.read_csv(args.results / 'adaptation/qualified_columns.csv')
    summary = pd.read_csv(args.results / 'adaptation/column_consistency.csv').set_index('feature')
    tensors = [f'{module}.{kind}' for module in ('W1', 'W2', 'proj', 'classifier.0', 'classifier.3') for kind in ('weight', 'bias')]
    labels = [t.replace('proj', 'P').replace('classifier.0', 'C1').replace('classifier.3', 'C2') for t in tensors]
    fig = plt.figure(figsize=(12, 7))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.4], height_ratios=[1.5, 1], wspace=.7, hspace=.65)
    rng = np.random.default_rng(2026)
    for i, dataset in enumerate(('D2', 'D3')):
        ax = fig.add_subplot(gs[0, i])
        rows = [layers.loc[(layers.dataset == dataset) & (layers.parameter == tensor), 'relative_norm']
                for tensor in tensors]
        update_strip(ax, rows, dataset, rng)
        ax.set_yticks(range(10), labels if i == 0 else [])
        if i == 0:
            ax.text(-.22, 1.05, 'a', transform=ax.transAxes, fontsize=11, weight='bold')
    b = fig.add_subplot(gs[1, 0])
    for i, dataset in enumerate(('D2', 'D3')):
        values = inner[inner.dataset == dataset].difference
        b.scatter(values, i+rng.uniform(-.15, .15, len(values)), color=COHORT_COLORS[dataset], s=6, alpha=.5)
        b.vlines(values.median(), i-.3, i+.3, color='black', lw=1.5)
        b.text(.98, i-.4, f'Median {values.median():+.3f}; {int((values>0).sum())}/{len(values)} > 0',
               transform=b.get_yaxis_transform(), ha='right', fontsize=6)
    b.axvline(0, color='#888', ls='--', lw=.7)
    b.set_yticks([0, 1], ['D2', 'D3']); b.set_ylim(1.5, -.65)
    b.set_xlabel('Inner AUPRC: graph − projection-only')
    panel(b, 'b', 'Inner-validation comparison')
    c = fig.add_subplot(gs[1, 1])
    categories = ['P only', 'P + graph', 'graph without P', 'head only']
    for i, dataset in enumerate(('D2', 'D3')):
        counts = fits[fits.dataset == dataset].update_block.value_counts()
        left = 0
        for category, color in zip(categories, ['#0072B2', '#E69F00', '#6A51A3', '#999999']):
            count = counts.get(category, 0)
            width = count/counts.sum()
            c.barh(i, width, left=left, color=color, ec='white', label=category if i == 0 else None)
            if count:
                x = left + width/2
                if width > .07:
                    c.text(x, i, str(count), ha='center', va='center', fontsize=7)
                else:
                    shift = -5 if category in ('P + graph', 'graph without P') and left+width < .999 else 4
                    c.annotate(str(count), (x, i+.4), xytext=(shift, 5),
                               textcoords='offset points', ha='center', fontsize=7,
                               arrowprops=dict(arrowstyle='-', lw=.5, shrinkA=0, shrinkB=0))
            left += width
    c.set_yticks([0, 1], ['D2', 'D3']); c.set_xlim(0, 1); c.set_ylim(-.5, 1.75)
    c.set_xlabel('Fraction of outer fits')
    c.legend(frameon=False, fontsize=6, ncol=2, loc='lower left', bbox_to_anchor=(-.1, -.65))
    panel(c, 'c', 'Selected update blocks')
    d = fig.add_subplot(gs[:, 2])
    rng = np.random.default_rng(4)
    top4 = set(summary[summary.included].sort_values('mean', ascending=False).head(4).index)
    for feature in range(8):
        g = points[points.feature == feature]
        values = g.value_plotted.to_numpy()
        if np.ptp(values) > 0:
            violin = d.violinplot(values, positions=[feature], orientation='horizontal', widths=.8, showextrema=False)
            for body in violin['bodies']:
                body.set_facecolor(FEATURE_COLORS[feature]); body.set_alpha(.25)
        d.scatter(values, feature+rng.uniform(-.13, .13, len(values)), s=6, color=FEATURE_COLORS[feature], alpha=.5)
        record = summary.loc[feature]
        d.vlines(record['median'] if record.included else 0, feature-.33, feature+.33, color='black', lw=1.5)
        if record.included:
            d.vlines(record['mean'], feature-.33, feature+.33, color='black', lw=1, ls=':')
    d.set_yticks(range(8), [f'{FEATURES[i]}\n[{summary.loc[i,"participating_fits"]}, {summary.loc[i,"n_qual_seeds"]}]' for i in range(8)])
    for i, label in enumerate(d.get_yticklabels()):
        label.set_color(FEATURE_COLORS[i]); label.set_fontweight('bold' if i in top4 else 'normal')
    d.invert_yaxis(); d.set_xlabel('Column update ‖ΔP column‖₂\nSolid: median; dotted: mean in qualifying changed fits')
    panel(d, 'd', 'D3 channel-feature columns\n[qualifying fits, qualifying seeds]')
    fig.subplots_adjust(left=.12, bottom=.18, top=.91, right=.98)
    save(fig, 'Fig4', args.output)


if __name__ == '__main__':
    main()
