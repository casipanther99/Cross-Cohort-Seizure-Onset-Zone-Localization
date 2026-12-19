import numpy as np

BANDS = ("delta", "theta", "alpha", "beta", "gamma")
ROIS = np.arange(1, 41)


def roi_prototypes(x_norm, roi, rois):
    t = (np.asarray(roi)[:, None] == np.asarray(rois)[None, :]).astype(float)
    return (t / (t.sum(axis=0, keepdims=True) + 1e-10)).T @ x_norm


def aggregate_sc(sc, roi, rois):
    result = np.zeros((len(rois), len(rois)))
    channels = [np.flatnonzero(roi == r) for r in rois]
    for i, ci in enumerate(channels):
        for j, cj in enumerate(channels):
            block = sc[np.ix_(ci, cj)]
            if np.isfinite(block).any():
                result[i, j] = np.nanmean(block)
    return result


def normalize_adjacency(a):
    a_hat = np.nan_to_num(a.copy(), nan=0.0) + np.eye(a.shape[0])
    d_inv = np.linalg.inv(np.sqrt(np.diag(a_hat.sum(axis=1)) + 1e-10))
    return d_inv @ a_hat @ d_inv


def normalize_baseline_adjacency(a):
    a_hat = a + np.eye(a.shape[0])
    scale = 1.0 / np.sqrt(a_hat.sum(axis=1))
    return scale[:, None] * a_hat * scale[None, :]


def sc_template(sc, roi, rois=ROIS):
    return normalize_adjacency(aggregate_sc(sc, roi, rois))


def empirical_fc(fc, roi_cells, rois=ROIS):
    matrices = []
    for band in BANDS:
        edges = [[[] for _ in rois] for _ in rois]
        for matrix, roi in zip(fc[band], roi_cells):
            channels = [np.flatnonzero(roi == r) for r in rois]
            for i, ci in enumerate(channels):
                for j in range(i, len(rois)):
                    edges[i][j].extend(matrix[np.ix_(ci, channels[j])].ravel())
        a = np.zeros((len(rois), len(rois)))
        for i in range(len(rois)):
            for j in range(i, len(rois)):
                if edges[i][j]:
                    a[i, j] = a[j, i] = np.mean(edges[i][j])
        matrices.append(a)
    return np.mean(np.stack(matrices), axis=0)


def prior_fc(fc, roi_cells, abnormal_cells, rois=ROIS, threshold=2):
    matrices = []
    for band in BANDS:
        a = np.full((len(rois), len(rois)), np.nan)
        for i, ri in enumerate(rois):
            for j in range(i, len(rois)):
                edges = []
                for matrix, roi, abnormal in zip(fc[band], roi_cells, abnormal_cells):
                    normal = np.ones(len(roi), dtype=bool)
                    normal[abnormal] = False
                    ci = np.flatnonzero((roi == ri) & normal)
                    cj = np.flatnonzero((roi == rois[j]) & normal)
                    edges.extend(matrix[np.ix_(ci, cj)].ravel())
                if len(edges) >= threshold:
                    a[i, j] = a[j, i] = np.mean(edges)
        np.fill_diagonal(a, np.nan)
        matrices.append(a)
    # Unsupported edges are missing observations in every band.
    stack = np.stack(matrices)
    observed = np.sum(~np.isnan(stack), axis=0)
    result = np.full_like(matrices[0], np.nan)
    np.divide(np.nansum(stack, axis=0), observed, out=result, where=observed > 0)
    return result


def gap_fill(empirical, prior, sc, fill=0.035):
    a = empirical.copy()
    for i in np.flatnonzero((empirical == 0).all(axis=1)):
        if not np.isnan(prior[i]).all():
            a[i] = np.nan_to_num(prior[i], nan=0.0)
    for i in np.flatnonzero((a == 0).all(axis=1)):
        row = np.where(sc[i] > 0, fill, 0.0)
        if not (row == 0).all():
            a[i] = row
    zero = a == 0
    np.fill_diagonal(zero, False)
    a[zero & (sc > 0)] = fill
    return a


def fc_template(fc, roi_cells, abnormal_cells, sc, rois=ROIS, threshold=2, fill=0.035):
    return normalize_adjacency(gap_fill(empirical_fc(fc, roi_cells, rois),
                                      prior_fc(fc, roi_cells, abnormal_cells, rois, threshold), sc, fill))
