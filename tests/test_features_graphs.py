import numpy as np

from soz_transfer.features import channel_features, Scaler, FEATURE_NAMES
from soz_transfer.graph import (roi_prototypes, aggregate_sc, normalize_adjacency,
                                normalize_baseline_adjacency, gap_fill, empirical_fc, prior_fc, BANDS)


def test_constant_and_sinusoid():
    n, fs, k = 256, 200, 16
    t = np.arange(n)
    sine = np.sin(2 * np.pi * k * t / n)
    actual = channel_features(np.stack([np.zeros(n), np.full(n, 7.0), sine]))
    constant = [1, (2 * fs / n) / 80, 0, 0, 0, 0, 0, 0]
    np.testing.assert_allclose(actual[:2], np.tile(constant, (2, 1)), atol=1e-14, rtol=0)
    # A bin-centred sinusoid has Hann-window power in its centre and two neighbouring bins.
    powers = np.array([1/6, 2/3, 1/6]) * (0.5 / (fs / n))
    frequencies = np.array([k - 1, k, k + 1]) * fs / n
    total = powers.sum() + 1e-10
    density = powers / total
    centroid = (frequencies * powers).sum() / total
    entropy = -(density * np.log2(density + 1e-10)).sum() / np.log2(102)
    omega = 2 * np.pi * k / n
    # Finite first-difference moments omit the last member of a complete periodic sequence.
    last = 2 * np.sin(omega / 2) * np.cos(omega / 2)
    variance_difference = (n * (1 - np.cos(omega)) - last**2) / (n - 1) - (last / (n - 1))**2
    expected = [1, (k * fs / n) / 80, entropy, centroid / 80,
                np.sqrt(((frequencies - centroid)**2 * powers).sum() / total) / 40,
                0.5, np.sqrt(variance_difference / (0.5 + 1e-10)), 2 * k / n]
    # Shift the phase to keep exact zeros from changing the crossing count.
    np.testing.assert_allclose(actual[2, :7], expected[:7], atol=1e-12, rtol=0)
    shifted = np.sin(omega * (t + 0.3))
    assert channel_features(shifted[None, :])[0, 7] == (2 * k - 1) / n
    mixture = sine + 2 * np.sin(2 * np.pi * 120 * t / n)
    expected_ratio = (0.5 / (fs / n) + 1e-10) / (2.5 / (fs / n) + 1e-10)
    np.testing.assert_allclose(channel_features(mixture[None, :])[0, 0], expected_ratio, rtol=0, atol=1e-12)
    assert len(FEATURE_NAMES) == 8


def test_scaler_uses_training_population_moments():
    train = np.array([[1., 2.], [3., 2.]])
    scaler = Scaler().fit(train)
    np.testing.assert_array_equal(scaler.mean, [2., 2.])
    np.testing.assert_array_equal(scaler.std, [1. + 1e-10, 1e-10])
    np.testing.assert_allclose(scaler.transform(np.array([[4., 2.]])), [[2. / (1. + 1e-10), 0.]])


def test_graph_aggregation_and_gap_fill():
    roi = np.array([1, 1, 2])
    rois = np.array([1, 2, 3])
    x = np.array([[1., 2.], [3., 4.], [6., 8.]])
    expected = np.array([[4., 6.], [6., 8.], [0., 0.]]) / np.array([[2. + 1e-10], [1. + 1e-10], [1e-10]])
    np.testing.assert_array_equal(roi_prototypes(x, roi, rois), expected)
    sc = np.array([[0., np.nan, 2.], [0., 3., 4.], [2., 4., np.nan]])
    np.testing.assert_array_equal(aggregate_sc(sc, roi, rois), [[1., 3., 0.], [3., 0., 0.], [0., 0., 0.]])
    empirical = np.array([[0., 0., 0.], [0., .4, 0.], [0., 0., 0.]])
    prior = np.array([[np.nan, .2, np.nan], [np.nan, np.nan, np.nan], [np.nan, np.nan, np.nan]])
    structural = np.array([[0., 1., 1.], [1., 0., 1.], [1., 1., 0.]])
    np.testing.assert_array_equal(gap_fill(empirical, prior, structural),
                                  [[0., .2, .035], [.035, .4, .035], [.035, .035, 0.]])
    np.testing.assert_array_equal(normalize_baseline_adjacency(np.zeros((3, 3))), np.eye(3))
    a = np.array([[0., 2.], [2., 0.]])
    inverse = np.linalg.inv(np.sqrt(np.array([[3., 0.], [0., 3.]]) + 1e-10))
    np.testing.assert_array_equal(normalize_adjacency(a), inverse @ (a + np.eye(2)) @ inverse)


def test_fc_edge_weighting_and_normal_prior():
    rois = np.array([1, 2])
    roi_cells = [np.array([1, 1, 2]), np.array([1, 2])]
    matrices = [np.array([[1., .1, .2], [.1, 1., .8], [.2, .8, 1.]]), np.array([[1., .5], [.5, 1.]])]
    fc = {band: matrices for band in BANDS}
    empirical = empirical_fc(fc, roi_cells, rois)
    np.testing.assert_allclose(empirical, [[3.2 / 5, .5], [.5, 1.]], atol=1e-15)
    prior = prior_fc(fc, roi_cells, [np.array([1]), np.array([], dtype=int)], rois)
    np.testing.assert_allclose(prior, [[np.nan, .35], [.35, np.nan]], atol=1e-15, equal_nan=True)
