from matplotlib.lines import Line2D
from style import *


def contrasts(args):
    stats = read_json(args.results/'stats/supplementary_contrasts.json')
    ap = pd.read_csv(args.results/'performance/patient_seed_ap.csv')
    seeds = ap.groupby(['dataset', 'seed', 'arm']).ap.mean().unstack()
    fig, ax = plt.subplots(figsize=(3.5, 129/72))
    fig.subplots_adjust(left=.22, right=.91, bottom=.22, top=.89)
    order = [('D2', 'T0-M0'), ('D2', 'P0-T0'), ('D3', 'S0-T0'),
             ('D3', 'T0-M0'), ('D3', 'P0-T0')]
    positions = [4.3, 3.3, 2, 1, 0]
    for y, (ds, name) in zip(positions, order):
        c = stats[ds][name]
        a, b = name.split('-')
        diff = seeds.loc[ds, a] - seeds.loc[ds, b]
        if not np.isclose(diff.mean(), c['mean']):
            raise ValueError(f'Inconsistent AUPRC for {ds} {name}')
        ax.hlines(y+.24, diff.min(), diff.max(), color='#ccc', lw=2.8)
        for offset, key, ci, marker, color in [
                (0, 'mean', 'boot_ci95', 'o', '#808080'),
                (-.24, 'lmm_delta', 'lmm_ci95', 's', 'black')]:
            v = c[key]
            lo, hi = c[ci]
            ax.errorbar(v, y+offset, xerr=[[v-lo], [hi-v]], fmt=marker,
                        mfc='white' if marker == 'o' else color, color=color,
                        lw=.8, ms=3, capsize=1.5, mew=.7)
        ax.text(1.02, y-.24, stars(c['lmm_p_fdr']), transform=ax.get_yaxis_transform(),
                va='center', fontsize=7)
    for ds, y in [('D2', 4.3), ('D3', 2)]:
        ax.text(-.31, y, ds, transform=ax.get_yaxis_transform(), va='center', weight='bold', fontsize=7)
    ax.set_yticks(positions, [k.replace('-', ' − ') for _, k in order])
    ax.tick_params(labelsize=7, pad=2, length=2)
    ax.axvline(0, color='#999', ls='--', lw=.7, zorder=0)
    ax.set_xlabel('ΔAUPRC', labelpad=2)
    fig.legend(handles=[Line2D([], [], color='#ccc', lw=3, label='Δ across seeds'),
                        Line2D([], [], marker='o', mfc='white', color='#808080', label='Patient mean Δ'),
                        Line2D([], [], marker='s', color='black', label='Mixed-model Δ')],
               loc='upper center', ncol=3, frameon=False, fontsize=7, markerscale=.5,
               handlelength=1.3, handletextpad=.4, columnspacing=1.6, borderaxespad=0)
    save(fig, 'FigS1', args.output, tight=False)


def node_neutralisation(args):
    data = pd.read_csv(args.results/'attribution/node_patient_ap.csv').query('dataset == "D1" and template == "shared"')
    statistics = read_json(args.results/'stats/node_neutralisation.json')
    fig,(a,b)=plt.subplots(1,2,figsize=(8,3),gridspec_kw={'wspace':.7})
    for i,(label,suffix,key) in enumerate([('All members','','D1/shared'),('Held-out member','_heldout','D1/shared/heldout')]):
        for offset,field,color in [(-.17,'ap_full','#0072B2'),(.17,'ap_neutral','#BBC7D2')]:
            v=data[field+suffix]
            a.bar(i+offset,v.mean(),.32,yerr=se(v),color=color,capsize=2,label=('Source' if field=='ap_full' else 'Neutralised') if i==0 else None)
        c=statistics[key]
        b.errorbar(c['dz'],1-i,xerr=[[c['dz']-c['dz_ci95'][0]],[c['dz_ci95'][1]-c['dz']]],fmt='o',color='#444',capsize=3)
        b.text(1.03,1-i,f"Δ {c['mean']:+.3f}; $d_z$ {c['dz']:.2f}",transform=b.get_yaxis_transform(),va='center')
    a.set_xticks([0,1],['All members','Held-out member']);a.set_ylabel('Within-patient AUPRC')
    a.legend(frameon=False);a.set_ylim(0,1.15)
    b.set_yticks([1,0],['All members','Held-out member']);b.set_ylim(-.6,1.6)
    b.axvline(0,color='#aaa',ls='--');b.set_xlabel("Cohen's $d_z$ (source − neutralised)")
    panel(a,'a','D1 node neutralisation');panel(b,'b','D1 AUPRC loss')
    save(fig,'FigS2',args.output)


def projection_blocks(args):
    data = pd.read_csv(args.results/'adaptation/projection_blocks.csv')
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 129/72), sharex=True)
    fig.subplots_adjust(left=.14, right=.925, bottom=.21, top=.83, wspace=.4)
    rng = np.random.default_rng(42)
    for i, ds in enumerate(('D2', 'D3')):
        blocks = data[data.dataset == ds].pivot(index=['seed','patient'], columns='block', values='relative_norm')
        rows = [blocks[key] for key in ('feature', 'graph')]
        ax = axes[i]
        top = update_strip(ax, rows, ds, rng)
        ax.set_yticks([0, 1], [r'$P_{\mathrm{feat}}$'+'\n(8)', r'$P_{\mathrm{graph}}$'+'\n(32)'] if not i else [])
        ax.set_xticks([0, 1, 2])
        ax.xaxis.labelpad = 1
        for axis in (ax, top):
            axis.tick_params(length=2, pad=2, labelsize=7.5)
    save(fig, 'FigS3', args.output, tight=False)


if __name__ == '__main__':
    args = arguments('Supplementary figures S1–S3')
    contrasts(args)
    node_neutralisation(args)
    projection_blocks(args)
