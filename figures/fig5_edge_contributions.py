from matplotlib.patches import Wedge, PathPatch, Circle, Patch
from matplotlib.path import Path as PlotPath
from matplotlib.lines import Line2D
from style import *


def chord(ax, values, iu, share, atlas, scale):
    groups = ['Frontal', 'Ins/Cing', 'MTL', 'LatTemp', 'Par/Cen', 'Occ']
    bases = [name[:-2] for g in groups for name in atlas[atlas.lobe_group == g].name if name.endswith('_L')]
    angles = {}
    for i, name in enumerate(bases):
        fraction = (i+.5)/len(bases)
        for hemisphere, sign in [('L', 1), ('R', -1)]:
            roi = int(atlas[atlas.name == name+'_'+hemisphere].index[0])
            angles[roi] = np.pi/2+sign*(np.deg2rad(4)+fraction*(np.pi-2*np.deg2rad(4)))
    step = np.pi/20*.96
    for roi, angle in angles.items():
        degree = np.rad2deg(angle)
        low, high = degree-np.rad2deg(step)/2, degree+np.rad2deg(step)/2
        ax.add_patch(Wedge((0,0), 1.16, low, high, width=.07, fc=LOBE_COLORS[atlas.loc[roi,'lobe_group']], ec='white', lw=.3))
        ax.add_patch(Wedge((0,0), 1.075, low, high, width=.07, fc=plt.get_cmap('Greys')(.12+.88*min(share.get(roi,0)/.25,1)), ec='white', lw=.3))
        ax.text(1.21*np.cos(angle), 1.21*np.sin(angle), atlas.loc[roi,'name'].replace('_All','').replace('_',' '),
                rotation=degree if np.cos(angle)>=0 else degree+180, rotation_mode='anchor',
                ha='left' if np.cos(angle)>=0 else 'right', va='center', fontsize=5)
    for index in np.argsort(-np.abs(values))[:30][::-1]:
        p0 = np.array([np.cos(angles[iu[0,index]]),np.sin(angles[iu[0,index]])])
        p1 = np.array([np.cos(angles[iu[1,index]]),np.sin(angles[iu[1,index]])])
        path = PlotPath([p0,(p0+p1)/2*.25,p1], [PlotPath.MOVETO,PlotPath.CURVE3,PlotPath.CURVE3])
        value = values[index]
        ax.add_patch(PathPatch(path, fc='none', ec='#d1495b' if value>0 else '#0072B2',
                               lw=.3+3*abs(value)/scale, alpha=.35+.6*min(abs(value)/scale,1)))
    for angle in angles.values():
        ax.add_patch(Circle((np.cos(angle),np.sin(angle)),.015,color='#333'))
    ax.text(-1.8,1.5,'L',fontweight='bold'); ax.text(1.7,1.5,'R',fontweight='bold')
    ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-2,2); ax.set_ylim(-1.8,1.8)


def main():
    args = arguments('ROI–ROI edge contributions and correlations')
    atlas = pd.read_csv(args.atlas/'roi40.csv').set_index('roi')
    table = pd.read_csv(args.results/'stats/edge_means.csv')
    shares = pd.read_csv(args.results/'performance/roi_soz_share.csv')
    comparisons = read_json(args.results/'stats/edge_comparisons.json')
    means = {(ds,arm):g.contribution.to_numpy() for (ds,arm),g in table.groupby(['dataset','arm'])}
    iu = table[(table.dataset=='D1') & (table.arm=='S0')][['roi_a','roi_b']].to_numpy().T
    scale = max(np.abs(value).max() for value in means.values())
    fig, axes = plt.subplots(2,3,figsize=(13,8),gridspec_kw={'width_ratios':[1,1,.9]})
    configurations = [(('D1','S0'),('D2','S0')), (('D3','S0'),('D3','SF'))]
    for row,(first,second) in enumerate(configurations):
        for col,key in enumerate((first,second)):
            ax = axes[row,col]
            share = shares[shares.dataset==key[0]].set_index('roi').soz_share.to_dict()
            chord(ax,means[key],iu,share,atlas,scale)
            panel(ax,f'a.{row*2+col+1}',f'{key[0]} · {key[1]}')
        ax = axes[row,2]
        x,y = means[first]*1e3,means[second]*1e3
        top = set(np.argsort(-np.abs(x))[:30]) | set(np.argsort(-np.abs(y))[:30])
        ax.scatter(x,y,s=9,color=['#d1495b' if i in top else '#aaa' for i in range(len(x))],alpha=.7,lw=0)
        limit = max(abs(x).max(),abs(y).max())*1.08
        ax.plot([-limit,limit],[-limit,limit],color='#999',ls='--',lw=.7)
        ax.axhline(0,color='#ccc',lw=.6);ax.axvline(0,color='#ccc',lw=.6)
        ax.set_xlim(-limit,limit);ax.set_ylim(-limit,limit);ax.set_aspect('equal')
        key = '_'.join(first)+'~'+'_'.join(second)
        value = comparisons[key]
        p = 'P < .001' if value['p_node_permutation']<.001 else f"P = {value['p_node_permutation']:.3f}"
        ax.text(.97,.04,f"780 edges\nρ = {value['rho']:.2f}; {p}\nTop-30 overlap: {value['shared_top30']}",transform=ax.transAxes,ha='right',fontsize=7)
        ax.set_xlabel(f'{first[0]} {first[1]} contribution ×10³')
        ax.set_ylabel(f'{second[0]} {second[1]} contribution ×10³')
        panel(ax,f'b.{row+1}',f'{first[0]} {first[1]} vs {second[0]} {second[1]}')
    handles = [Line2D([],[],color='#d1495b',lw=2,label='Positive contribution'),Line2D([],[],color='#0072B2',lw=2,label='Negative contribution')]
    handles += [Patch(fc=LOBE_COLORS[g],label=LOBE_LABELS[g]) for g in ('Frontal','Ins/Cing','MTL','LatTemp','Par/Cen','Occ')]
    fig.legend(handles=handles,loc='lower center',ncol=4,frameon=False,fontsize=7)
    fig.text(.5,.085,'Largest 30 absolute edge contributions; inner ring: ROI share of cohort SOZ channels (0–25%).',ha='center',fontsize=7)
    fig.subplots_adjust(left=.02,right=.97,bottom=.15,top=.94,wspace=.3,hspace=.3)
    save(fig,'Fig5',args.output)


if __name__=='__main__':
    main()
