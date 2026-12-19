import numpy as np
from scipy.signal.windows import hamming

BANDS = (('delta', 1, 4), ('theta', 5, 8), ('alpha', 9, 13), ('beta', 14, 30), ('gamma', 31, 80))
WINDOW = hamming(200, sym=True)


def segment_fft(x):
    count = x.shape[1] // 200
    segments = x[:, :count * 200].reshape(x.shape[0], count, 200) * WINDOW
    return np.fft.rfft(segments, axis=2)


def coherence_bands(spectra):
    n, count = spectra.shape[:2]
    result = np.zeros((len(BANDS), n, n))
    for band, (_, low, high) in enumerate(BANDS):
        total = np.zeros((n, n))
        for frequency in range(low, high + 1):
            values = spectra[:, :, frequency]
            cross = values @ values.conj().T / count
            power = cross.diagonal().real
            total += np.abs(cross) ** 2 / np.outer(power, power)
        result[band] = total / (high - low + 1)
    return result


def session_mean(values):
    count = np.isfinite(values).sum(axis=0)
    return np.divide(np.nansum(values, axis=0), count,
                     out=np.full(values.shape[1:], np.nan), where=count > 0)
