from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from style import *


def main():
    args = arguments('Regional representations and cohort SOZ distributions')
    atlas = pd.read_csv(args.atlas / 'roi40.csv').set_index('roi')
    wide = pd.read_csv(args.results / 'attribution/input_substitution.csv')
    share = pd.read_csv(args.results / 'performance/roi_soz_share.csv').query('dataset == "D1"').set_index('roi').soz_share
    region = read_json(args.results / 'stats/regional_representation.json')
    profile = wide.groupby('roi').agg(shared=('shared', 'mean'), individual=('indiv_hfc', 'mean'),
        shared_se=('shared', se), individual_se=('indiv_hfc', se), n=('patient', 'size'))
    profile = profile[profile.n >= 3].sort_values('shared', ascending=False)
    fig = plt.figure(figsize=(12, 10))
    gs = fig.add_gridspec(3, 4, width_ratios=[1.5, .5, .2, 1.9], height_ratios=[1, 1, 1.05], hspace=.65, wspace=.5)
    a, b = fig.add_subplot(gs[:2, 0]), fig.add_subplot(gs[:2, 1])
    for i, (roi, row) in enumerate(profile.iterrows()):
        color = LOBE_COLORS[atlas.loc[roi, 'lobe_group']]
        a.plot([row.shared, row.individual], [i, i], color=color, lw=1)
        a.errorbar(row.shared, i, xerr=row.shared_se, fmt='o', color=color, ms=4)
        a.errorbar(row.individual, i, xerr=row.individual_se, fmt='o', color=color, mfc='white', ms=4)
        b.barh(i, share.loc[roi], color=color)
    a.set_yticks(range(len(profile)), [atlas.loc[r, 'name'].replace('_All', '').replace('_', ' ') for r in profile.index], fontsize=7)
    a.invert_yaxis(); b.invert_yaxis(); b.set_yticks([])
    a.axvline(0, color='#aaa', ls='--', lw=.7)
    a.set_xlabel('Node weight (mean ± SE)')
    a.legend(handles=[Line2D([], [], color='#444', marker='o', ls='', label='Group template'),
                      Line2D([], [], color='#444', marker='o', mfc='white', ls='', label='Patient-specific inputs')],
             frameon=False, fontsize=6, loc='lower right')
    b.set_xlabel('Share of D1\nSOZ channels')
    panel(a, 'a', 'D1 ROI node weights')
    b.set_title('SOZ share', pad=13)
    c = fig.add_subplot(gs[0, 3])
    for lobe, group in wide.groupby('lobe'):
        c.scatter(group.shared, group.indiv_hfc, s=12, color=LOBE_COLORS[lobe], alpha=.7, label=LOBE_LABELS[lobe])
    limits = [min(wide.shared.min(), wide.indiv_hfc.min())-.1, max(wide.shared.max(), wide.indiv_hfc.max())+.1]
    c.plot(limits, limits, color='#999', ls='--', lw=.8)
    c.set_xlabel('Group template'); c.set_ylabel('Patient-specific inputs')
    c.text(.03, .97, f"Median within-patient ρ = {region['rank_rho_median']:.2f}\n(n = {region['rank_n']} patients)", transform=c.transAxes, va='top', fontsize=7)
    c.legend(frameon=False, fontsize=6, loc='lower right')
    panel(c, 'b', 'Within-patient ROI rankings')
    d = fig.add_subplot(gs[1, 3])
    means = pd.read_csv(args.results / 'attribution/patient_roi_category_means.csv')
    for i, template in enumerate(('shared', 'indiv_hfc')):
        t = means.pivot(index='patient', columns='soz_roi', values=template).dropna()
        for dx, soz in [(-.2, False), (.2, True)]:
            d.bar(i*2+dx, t[soz].mean(), .38, yerr=se(t[soz]), color='white', edgecolor='#222',
                  hatch='' if soz else '////', capsize=2, label=('SOZ ROIs' if soz else 'non-SOZ ROIs') if i == 0 else None)
        value = region['soz_minus_non'][template]
        d.text(i*2, t[True].mean()+se(t[True])+.05, f"Δ {value['mean']:+.2f}\n$d_z$ {value['dz']:.2f}", ha='center', fontsize=7)
    d.set_xticks([0, 2], ['Group template', 'Patient-specific inputs'])
    d.set_ylim(-.06, .95); d.set_ylabel('Node weight (mean ± SE)')
    d.legend(frameon=False, fontsize=7, loc='lower center')
    panel(d, 'c', 'SOZ and non-SOZ ROIs')
    e = fig.add_subplot(gs[2, :2])
    dom = pd.read_csv(args.results / 'performance/dominant_soz_lobe.csv')
    groups = ['MTL', 'LatTemp', 'Frontal', 'Ins/Cing', 'Par/Cen/Occ']
    for i, dataset in enumerate(('D1', 'D2', 'D3')):
        left = 0
        for group in groups:
            row = dom[(dom.dataset == dataset) & (dom.lobe == group)].iloc[0]
            value = row['count']/row.n_patients
            e.barh(i, value, left=left, color=LOBE_COLORS[group], ec='white')
            if value:
                e.text(left+value/2, i, str(int(row['count'])), ha='center', va='center', fontsize=7)
            left += value
    e.set_yticks(range(3), ['D1', 'D2', 'D3']); e.invert_yaxis()
    e.axvline(.719, ls='--', color='#555', lw=.8)
    e.text(.98, 1.02, 'Clinical temporal reference: 71.9% of 9,523 surgeries',
           transform=e.transAxes, ha='right', fontsize=6)
    e.set_xlabel('Fraction of SOZ-positive patients')
    panel(e, 'd', 'Dominant SOZ lobe')
    f = fig.add_subplot(gs[2, 3])
    agreement = pd.read_csv(args.results / 'attribution/lobe_sign_agreement.csv').set_index('lobe')
    enrichment = pd.read_csv(args.results / 'performance/lobar_enrichment.csv').query('dataset == "D1"').set_index('lobe').enrichment
    order = enrichment.sort_values(ascending=False).index
    for i, group in enumerate(order):
        value = agreement.loc[group, 'sign_agree']
        f.barh(i, value, color=LOBE_COLORS[group])
        f.text(value+.01, i, f'{value:.0%}', va='center', fontsize=7)
        f.text(1.3, i, f'×{enrichment[group]:.2f}', va='center', ha='center', fontsize=7)
    f.set_yticks(range(5), [LOBE_LABELS[g] for g in order], fontsize=7); f.invert_yaxis()
    f.set_xlim(0, 1.5); f.set_xticks([0, .5, 1]); f.set_xlabel('Node-weight sign agreement')
    f.text(1.3, -.8, 'D1 SOZ\nenrichment', ha='center', fontsize=7)
    panel(f, 'e', 'Lobar sign agreement and enrichment')
    fig.legend(handles=[Patch(fc=LOBE_COLORS[g], label=LOBE_LABELS[g]) for g in groups], loc='lower center', ncol=3, frameon=False)
    fig.subplots_adjust(bottom=.12, left=.17, right=.96)
    save(fig, 'Fig3', args.output)


if __name__ == '__main__':
    main()
