from style import *


def main():
    args = arguments('Analyze the contribution of relative power to adaptation gain')
    difference = pd.read_csv(args.results/'attribution/signal_differences.csv')
    signal_stats = read_json(args.results/'stats/signal_gain.json')
    sensitivity = pd.read_csv(args.results/'attribution/feature_sensitivity.csv')
    coefficients = pd.read_csv(args.results/'attribution/logistic_directions.csv')
    reversion = pd.read_csv(args.results/'adaptation/column_reversion.csv').groupby(['patient','feature']).loss.mean().unstack()
    summaries = pd.read_csv(args.results/'stats/column_reversion.csv').set_index('feature')
    fig,axes = plt.subplots(1,4,figsize=(13,3.6),gridspec_kw={'width_ratios':[1.2,1.3,.7,.9]})
    signal_panel(axes[0],0,difference,signal_stats)
    panel(axes[0],'a','Signal difference and\nadaptation gain')
    rng = np.random.default_rng(5)
    for feature in range(8):
        v = reversion[feature]
        s = summaries.loc[feature]
        axes[1].scatter(v,feature+rng.uniform(-.15,.15,len(v)),s=8,color=FEATURE_COLORS[feature],alpha=.6)
        axes[1].errorbar(s['mean'],feature,xerr=[[s['mean']-s.ci_low],[s.ci_high-s['mean']]],fmt='D',color='black',ms=3,capsize=2)
    axes[1].set_yticks(range(8),FEATURES);axes[1].invert_yaxis()
    for i,label in enumerate(axes[1].get_yticklabels()):label.set_color(FEATURE_COLORS[i])
    axes[1].axvline(0,color='#aaa',ls='--',lw=.7)
    axes[1].set_xlabel('AUPRC loss, SF − reverted')
    panel(axes[1],'b','Individual-column reversion\nin D3')
    sensitivity_panel(axes[2],0,sensitivity)
    panel(axes[2],'c','D3 relative-power\nsensitivity')
    coefficient_panel(axes[3],0,coefficients)
    panel(axes[3],'d','Relative-power direction\nwithin each cohort')
    fig.tight_layout(w_pad=3)
    save(fig,'Fig6',args.output)


if __name__=='__main__':
    main()
