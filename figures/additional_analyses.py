from style import *


def signal_differences(args):
    differences=pd.read_csv(args.results/'attribution/signal_differences.csv')
    statistics=read_json(args.results/'stats/signal_gain.json')
    fig,axes=plt.subplots(2,2,figsize=(9,7))
    for ax,feature,letter in zip(axes.ravel(),(7,2,4,6),'abcd'):
        signal_panel(ax,feature,differences,statistics)
        panel(ax,letter,FEATURES[feature].capitalize())
    fig.tight_layout(h_pad=4,w_pad=4);save(fig,'FigS4',args.output)


def feature_details(args):
    sensitivity=pd.read_csv(args.results/'attribution/feature_sensitivity.csv')
    coefficients=pd.read_csv(args.results/'attribution/logistic_directions.csv')
    losses=pd.read_csv(args.results/'adaptation/column_reversion.csv').groupby(['patient','feature']).loss.mean().unstack()
    statistics=pd.read_csv(args.results/'stats/feature_interventions.csv').set_index('feature')
    fig,axes=plt.subplots(4,4,figsize=(13,11),gridspec_kw={'width_ratios':[.8,1,1,1]})
    for row,feature in enumerate((7,4,2,6)):
        g=sensitivity[sensitivity.feature==feature]
        c=statistics.loc[feature]
        sensitivity_panel(axes[row,0],feature,sensitivity)
        axes[row,0].set_ylabel(FEATURES[feature]+'\nΔP(SOZ) per +0.1 SD',color=FEATURE_COLORS[feature])
        coefficient_panel(axes[row,1],feature,coefficients)
        ax=axes[row,2];v=losses[feature]
        rng=np.random.default_rng(20261112+feature)
        ax.scatter(v,rng.uniform(-.18,.18,len(v)),color=FEATURE_COLORS[feature],s=12)
        ax.errorbar(c.loss,0,xerr=[[c.loss-c.loss_low],[c.loss_high-c.loss]],fmt='D',color='black',capsize=2)
        ax.set_yticks([]);ax.axvline(0,color='#aaa',ls='--');ax.set_ylim(-.5,.5)
        ax.set_xlabel('AUPRC loss, SF − reverted')
        ax.text(.02,.98,f'{c.loss:+.3f} [{c.loss_low:+.3f}, {c.loss_high:+.3f}]',transform=ax.transAxes,va='top',fontsize=7)
        ax=axes[row,3]
        ax.scatter(g.diff_sd,g.gain,color=FEATURE_COLORS[feature],s=14)
        for record in g.itertuples():ax.annotate(str(record.patient),(record.diff_sd,record.gain),xytext=(2,2),textcoords='offset points',fontsize=5)
        ax.axhline(0,color='#aaa',lw=.6);ax.axvline(0,color='#aaa',lw=.6)
        ax.set_xlabel('SOZ − non-SOZ (D1 SD)');ax.set_ylabel('AUPRC gain, SF − S0')
        ax.text(.02,.98,f'ρ {c.rho:+.2f} [{c.rho_low:+.2f}, {c.rho_high:+.2f}]',transform=ax.transAxes,va='top',fontsize=7)
    for ax,letter,title in zip(axes[0],'abcd',['Model sensitivity','Feature direction','Column reversion','Signal difference vs gain']):panel(ax,letter,title)
    fig.tight_layout(h_pad=4,w_pad=3);save(fig,'FigS5',args.output)


if __name__ == '__main__':
    args = arguments('Optional exploratory plots outside the manuscript')
    signal_differences(args)
    feature_details(args)
