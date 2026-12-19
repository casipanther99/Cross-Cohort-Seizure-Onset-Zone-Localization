import numpy as np
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests


def paired_contrast(a, b, rng=None, draws=5000):
    """Estimate paired effects and percentile bootstrap intervals across patients (II-E)."""
    rng = np.random.default_rng(2026) if rng is None else rng
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    sd = d.std(ddof=1)
    half = stats.t.ppf(.975, n - 1) * sd / np.sqrt(n)
    samples = d[rng.integers(0, n, (draws, n))]
    boot = samples.mean(1)
    boot_sd = samples.std(1, ddof=1)
    dz = np.divide(boot, boot_sd, out=np.full_like(boot, np.nan), where=boot_sd > 0)
    return dict(n=n, mean=float(d.mean()), median=float(np.median(d)), t_ci95=[float(d.mean() - half), float(d.mean() + half)],
                boot_ci95=np.percentile(boot, [2.5, 97.5]).tolist(), dz=float(d.mean() / sd),
                dz_ci95=np.nanpercentile(dz, [2.5, 97.5]).tolist(), p_t=float(stats.ttest_1samp(d, 0).pvalue),
                p_wilcoxon=float(stats.wilcoxon(d).pvalue), win=int((d > 0).sum()), loss=int((d < 0).sum()))


def mixed_model(table, a, b):
    """Fit AUPRC by method using REML with crossed random intercepts for patient and seed."""
    data = table[table.arm.isin([a, b])].copy()
    data['g'] = (data.arm == a).astype(float)
    data['one'] = 1
    fit = smf.mixedlm('ap ~ g', data, groups='one', re_formula='0',
                     vc_formula={'patient': '0+C(patient)', 'seed': '0+C(seed)'}).fit(reml=True)
    interval = fit.conf_int().loc['g'].to_numpy()
    return dict(lmm_delta=float(fit.params['g']), lmm_ci95=interval.tolist(), lmm_p=float(fit.pvalues['g']),
                lmm_d=float(fit.params['g'] / np.sqrt(fit.vcomp.sum() + fit.scale)), lmm_converged=bool(fit.converged))


def bh_fdr(p):
    return multipletests(p, method='fdr_bh')[1]


def roi_permutation(x, y, iu, draws=10000, seed=20261116):
    """Test Spearman correlation by permuting both axes of one ROI matrix together."""
    n = int(iu.max()) + 1
    matrix = np.zeros((n, n))
    matrix[iu[0], iu[1]] = matrix[iu[1], iu[0]] = x
    rho = stats.spearmanr(x, y).statistic
    rng, ranked, hits = np.random.default_rng(seed), stats.rankdata(y), 0
    for _ in range(draws):
        order = rng.permutation(n)
        permuted = matrix[order][:, order][iu[0], iu[1]]
        hits += abs(np.corrcoef(stats.rankdata(permuted), ranked)[0, 1]) >= abs(rho) - 1e-12
    return dict(rho=float(rho), p_node_permutation=float((hits + 1) / (draws + 1)),
                p_naive=float(stats.spearmanr(x, y).pvalue))


def spearman_bootstrap(x, y, draws=10000, seed=20261105):
    x, y = np.asarray(x), np.asarray(y)
    rng, boot = np.random.default_rng(seed), []
    for _ in range(draws):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) > 0 and np.ptp(y[i]) > 0:
            boot.append(stats.spearmanr(x[i], y[i]).statistic)
    return dict(rho=float(stats.spearmanr(x, y).statistic), ci95=np.percentile(boot, [2.5, 97.5]).tolist())
