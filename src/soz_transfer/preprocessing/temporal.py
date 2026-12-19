from fractions import Fraction

import numpy as np
from scipy import signal


def temporal_preprocess(x, fs):
    x = np.asarray(x, dtype=np.float64)
    b, a = signal.iirnotch(50., 35., fs=fs)
    x = signal.filtfilt(b, a, x, axis=1)
    sos = signal.butter(4, (0.1, 80.), btype='bandpass', fs=fs, output='sos')
    x = signal.sosfiltfilt(sos, x, axis=1)
    ratio = Fraction('200.0') / Fraction(str(fs))
    return signal.resample_poly(x, ratio.numerator, ratio.denominator, axis=1)


def center_trial(x):
    centered = x.copy()
    available = np.isfinite(centered).all(axis=1)
    centered[available] -= centered[available].mean(axis=1, keepdims=True)
    return centered.astype(np.float32)
