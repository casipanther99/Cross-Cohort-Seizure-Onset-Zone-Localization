import numpy as np
from scipy.signal import welch

FEATURE_NAMES = [
    "relative_power", "peak_frequency", "spectral_entropy", "spectral_centroid",
    "spectral_bandwidth", "hjorth_activity", "hjorth_mobility", "zero_crossing_rate",
]


def channel_features(x, fs=200):
    x = np.asarray(x)
    c, t = x.shape
    features = np.zeros((c, 8))
    for ch in range(c):
        signal = x[ch]
        freqs, psd = welch(signal, fs=fs, nperseg=min(256, t))
        band = (freqs >= 1) & (freqs <= 80)
        f, power = freqs[band], psd[band]
        total = np.sum(power) + 1e-10
        features[ch, 0] = total / (np.sum(psd) + 1e-10)
        features[ch, 1] = f[np.argmax(power)] / 80.0
        density = power / total
        density = density[density > 0]
        features[ch, 2] = -np.sum(density * np.log2(density + 1e-10)) / np.log2(len(power) + 1)
        centroid = np.sum(f * power) / total
        features[ch, 3] = centroid / 80.0
        features[ch, 4] = np.sqrt(np.sum((f - centroid) ** 2 * power) / total) / 40.0
        activity = np.var(signal)
        features[ch, 5] = activity
        features[ch, 6] = np.sqrt(np.var(np.diff(signal)) / (activity + 1e-10))
        features[ch, 7] = np.sum(np.abs(np.diff(np.sign(signal))) > 0) / t
    return features


class Scaler:
    def fit(self, x):
        self.mean = x.mean(axis=0)
        self.std = x.std(axis=0) + 1e-10
        return self

    def transform(self, x):
        return (x - self.mean) / self.std

    def fit_transform(self, x):
        return self.fit(x).transform(x)
