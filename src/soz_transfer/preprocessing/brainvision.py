import csv
from pathlib import Path
import re

import numpy as np


def read_tsv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle, delimiter='\t'))


def read_header(path):
    path = Path(path)
    raw = path.read_bytes()
    # The supplied BrainVision headers include CP1252 microvolt unit symbols.
    try:
        text = raw.decode('utf-8-sig')
    except UnicodeDecodeError:
        text = raw.decode('cp1252')
    section, entries, channels = '', {}, {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(';'):
            continue
        if line.startswith('['):
            section = line
            continue
        if '=' not in line:
            continue
        key, value = line.split('=', 1)
        if section == '[Channel Infos]' and re.fullmatch(r'Ch\d+', key):
            index = int(key[2:])
            if index in channels:
                raise ValueError('Duplicate BrainVision channel index')
            fields = value.split(',')
            if len(fields) < 4:
                raise ValueError(f'Incomplete BrainVision channel entry: {line}')
            channels[index] = dict(name=fields[0].replace('\\1', ','),
                                   resolution=float(fields[2] or 1), unit=fields[3].strip())
        else:
            entries[key] = value.strip()
    n = int(entries['NumberOfChannels'])
    fs = 1e6 / float(entries['SamplingInterval'])
    if n <= 0 or not np.isfinite(fs) or fs <= 0:
        raise ValueError('Invalid channel count or sampling frequency')
    if sorted(channels) != list(range(1, n + 1)):
        raise ValueError('Incomplete BrainVision channel indices')
    if any(not np.isfinite(c['resolution']) or c['resolution'] <= 0 for c in channels.values()):
        raise ValueError('Invalid channel resolution')
    if entries['DataFormat'] != 'BINARY' or entries['DataOrientation'] not in ('MULTIPLEXED', 'VECTORIZED'):
        raise ValueError('Unsupported BrainVision layout')
    dtype = np.dtype({'IEEE_FLOAT_32': '<f4', 'INT_16': '<i2', 'INT_32': '<i4'}[entries['BinaryFormat']])
    data_path = path.parent / entries['DataFile']
    size = data_path.stat().st_size
    if size % (n * dtype.itemsize):
        raise ValueError('EEG binary byte count is not divisible by a complete frame')
    return dict(data_path=data_path, n_channels=n, n_samples=size // (n * dtype.itemsize),
                fs=fs, dtype=dtype, orientation=entries['DataOrientation'],
                channels=[channels[i] for i in range(1, n + 1)])


def read_bipolar(path):
    header = read_header(path)
    raw = np.memmap(header['data_path'], dtype=header['dtype'], mode='r')
    if header['orientation'] == 'MULTIPLEXED':
        raw = raw.reshape(header['n_samples'], header['n_channels']).T
    else:
        raw = raw.reshape(header['n_channels'], header['n_samples'])
    factors = {'µV': 1., 'μV': 1., 'uV': 1., 'mV': 1e3, 'V': 1e6, 'nV': 1e-3}
    scales = np.array([c['resolution'] * factors[c['unit']] for c in header['channels']])
    x = np.array(raw[np.arange(header['n_channels']), :], dtype=np.float64) * scales[:, None]
    if not np.isfinite(x).all():
        raise ValueError(f'Nonfinite samples in {path}')
    return x, header['fs'], [c['name'] for c in header['channels']]
