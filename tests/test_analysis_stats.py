from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch
from scipy import stats

from soz_transfer.analysis.adaptation import consistency_criteria
from soz_transfer.analysis.attribution import edge_attribution
from soz_transfer.analysis.descriptors import cohort_descriptors, logistic_directions
from soz_transfer.analysis.representations import input_substitution, node_weights
from soz_transfer.io import Cohort
from soz_transfer.models import MGCN
from soz_transfer.stats import paired_contrast, bh_fdr, roi_permutation, mixed_model
from soz_transfer.stats.summaries import reversion_statistics
from soz_transfer.training.common import transformed, load_model


def test_consistency_uses_strict_majority_and_five_seeds():
    rows=[]
    for feature in range(3):
        for seed in range(10):
            changed=9 if seed < (5 if feature==0 else 4) else 8
            for patient in range(17):
                rows.append(dict(dataset='D3',parameter='proj.weight',feature=feature,seed=seed,patient=patient,delta_norm=2. if patient<changed else 0.))
    points,summary=consistency_criteria(pd.DataFrame(rows))
    assert summary.included.tolist()==[True,False,False]
    assert summary.n_qual_seeds.tolist()==[5,4,4]
    assert points.loc[~points.qual_seed,'value_plotted'].eq(0).all()
    assert summary.loc[0,'participating_fits']==45
    assert summary.loc[0,'median']==2


def test_paired_bootstrap_preserves_pairs_and_rng_draw_order():
    a=np.array([.4,.7,.2,.8,.3,.1])
    b=np.array([.1,.2,.25,.3,.2,.15])
    difference=a-b
    result=paired_contrast(a,b,np.random.default_rng(123),draws=400)
    samples=difference[np.random.default_rng(123).integers(0,6,(400,6))]
    np.testing.assert_allclose(result['boot_ci95'],np.percentile(samples.mean(1),[2.5,97.5]),rtol=0,atol=1e-15)
    assert result['dz']==pytest.approx(difference.mean()/difference.std(ddof=1))
    assert result['p_t']==pytest.approx(stats.ttest_rel(a,b).pvalue)
    assert result['win']==4 and result['loss']==2


def test_bh_fdr_preserves_original_order():
    np.testing.assert_allclose(bh_fdr([.04,.001,.01,.2]),[.05333333333333334,.004,.02,.2])


def test_roi_permutation_permutes_incident_edges_together():
    iu=np.array(np.triu_indices(4,1))
    x=np.array([1,2,7,3,9,4.])
    y=np.array([2,1,4,3,5,8.])
    result=roi_permutation(x,y,iu,draws=40,seed=18)
    matrix=np.zeros((4,4));matrix[iu[0],iu[1]]=matrix[iu[1],iu[0]]=x
    rng=np.random.default_rng(18)
    expected=0
    for _ in range(40):
        order=rng.permutation(4)
        r=stats.spearmanr(matrix[np.ix_(order,order)][tuple(iu)],y).statistic
        expected+=abs(r)>=abs(result['rho'])-1e-12
    assert result['p_node_permutation']==(expected+1)/41


def test_mixed_model_recovers_crossed_fixed_effect():
    rng=np.random.default_rng(7)
    rows=[]
    patient=rng.normal(0,.04,12)
    seeds=rng.normal(0,.02,5)
    for p in range(12):
        for s in range(5):
            for arm,effect in [('A',.15),('B',0.)]:
                rows.append(dict(patient=p,seed=s,arm=arm,ap=.3+patient[p]+seeds[s]+effect+rng.normal(0,.005)))
    result=mixed_model(pd.DataFrame(rows),'A','B')
    assert result['lmm_delta']==pytest.approx(.15,abs=.003)
    assert result['lmm_ci95'][0]<.15<result['lmm_ci95'][1]


def member():
    torch.manual_seed(13)
    model=MGCN(dropout=0).eval()
    return dict(state=model.state_dict(),mean=torch.zeros(8),std=torch.ones(8),h=torch.rand(40,8),
                af=torch.eye(40),asc=torch.eye(40),rois=torch.arange(1,41),train_patients=[],val_patients=[1])


def test_edge_attribution_matches_finite_difference_and_is_symmetric():
    m=member()
    raw=np.arange(32,dtype=float).reshape(4,8)/100
    x,t=transformed(m,raw,np.array([1,2,1,2]))
    y=np.array([0,1,0,1])
    actual=edge_attribution(m['state'],m,x,t,y)
    # Off-diagonal identity inputs have zero gradient-times-input attribution.
    np.testing.assert_array_equal(actual,0.)
    m['af']=torch.full((40,40),.02)
    m['asc']=torch.full((40,40),.02)
    actual=edge_attribution(m['state'],m,x,t,y)
    model=load_model(m['state']).double().eval()
    def target(a):
        with torch.no_grad():
            output=model(m['h'].double(),x.double(),t.double(),a,m['asc'].double())
            z=output[:,1]-output[:,0]
            return float(z[y==1].mean()-z[y==0].mean())
    eps=1e-5
    plus,minus=m['af'].double().clone(),m['af'].double().clone()
    plus[0,1]+=eps;plus[1,0]+=eps
    minus[0,1]-=eps;minus[1,0]-=eps
    expected=.02*(target(plus)-target(minus))/(2*eps)
    assert actual.shape==(2,780)
    assert actual[0,0]==pytest.approx(expected,rel=1e-4,abs=1e-9)


def test_node_neutralisation_and_input_substitution_on_synthetic_cohort():
    rng=np.random.default_rng(2)
    roi=np.array([1,2,3,1,2,3])
    x=rng.normal(size=(6,8))
    data=Cohort(x,np.array([0,0,0,1,1,1]),np.ones(6,dtype=int),roi,np.arange(6),
                np.ones((6,6)),{band:{1:np.ones((6,6))} for band in ('delta','theta','alpha','beta','gamma')},roi)
    source=dict(members=[member()])
    weights,ap,contrasts=node_weights({'D1':data},source)
    assert len(weights)==12 and len(ap)==4 and len(contrasts)==4
    assert set(weights.template)=={'shared','indiv_h','rebuilt','indiv_hfc'}
    assert not {'logit','probability','channel_index'}&set(weights)
    np.testing.assert_allclose(weights.soz_fraction,.5)
    assert (weights.n==2).all()
    zero=replace(data,x=np.zeros_like(data.x))
    # A feature-independent head gives identical channels in an ROI the same contribution.
    m=member();m['state']['proj.weight'][:,:8]=0
    weights2,_,_=node_weights({'D1':zero},{'members':[m]})
    assert np.isfinite(weights2.node_weight).all()


def test_input_substitution_roi_categories_and_minimum_ranking_size():
    rows=[]
    for patient,rois in [(1,[1,2,3]),(2,[1,2])]:
        for roi in rois:
            for template in ('shared','indiv_h','rebuilt','indiv_hfc'):
                rows.append(dict(dataset='D1',patient=patient,roi=roi,template=template,node_weight=float(roi),soz_fraction=float(roi==3)))
    atlas=pd.DataFrame(dict(lobe_group5=['MTL','MTL','Frontal']),index=[1,2,3])
    wide,agreement,correlations,means=input_substitution(pd.DataFrame(rows),atlas)
    assert correlations.patient.tolist()==[1]
    assert correlations.rho.iloc[0]==1.
    assert (agreement.sign_agree==1.).all()
    assert means[(means.patient==1)&means.soz_roi].shared.iloc[0]==3.


def test_reversion_bootstrap_averages_seeds_within_patient():
    rows=[dict(patient=p,seed=s,feature=f,loss=(p-2)*.01+s*.001+f*.001) for p in range(6) for s in range(2) for f in range(8)]
    result=reversion_statistics(pd.DataFrame(rows))
    assert result['mean'].iloc[0]==pytest.approx(.0055)
    assert len(result)==8
    assert (result.ci_low<result['mean']).all() and (result.ci_high>result['mean']).all()


def test_logistic_directions_bootstrap_includes_whole_patients(cohorts):
    source=cohorts[0]
    result=logistic_directions({'D1':source},draws=8,seed=11)
    assert result.shape==(8,7)
    assert result.n_boot.eq(8).all()
    assert result.frac_positive.between(0,1).all()
    assert np.isfinite(result[['coef','ci_low','ci_high']]).all().all()
