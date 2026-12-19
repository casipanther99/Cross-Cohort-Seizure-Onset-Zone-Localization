import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def build_connectome(source_npz, sequence_mat, output):
    """Save the streamline matrix and its atlas labels in an NPZ file."""
    with np.load(source_npz, allow_pickle=False) as source:
        stline = source['stline'].astype(np.float64)
    sequence = loadmat(sequence_mat)['ROI95_in_atlas_sequence']
    labels = np.array([int(np.asarray(row[1]).ravel()[0]) for row in sequence])
    if stline.shape != (len(labels), len(labels)) or np.isinf(stline).any():
        raise ValueError('Streamline table dimensions must match the atlas label sequence')
    if len(np.unique(labels)) != len(labels) or (labels <= 0).any():
        raise ValueError('Atlas label sequence must contain distinct positive integers')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, stline=stline, labels=labels)
    return stline, labels


def structural_connectivity(roi95, connectome):
    table, labels = connectome
    table = table.copy()
    missing = ~np.isfinite(table) & np.isfinite(table.T)
    table[missing] = table.T[missing]
    lookup = {int(value): index for index, value in enumerate(labels)}
    positions = np.array([lookup.get(int(value), -1) for value in roi95])
    observed = np.flatnonzero(positions >= 0)
    result = np.full((len(roi95), len(roi95)), np.nan)
    result[np.ix_(observed, observed)] = table[np.ix_(positions[observed], positions[observed])]
    return result


def main():
    parser = argparse.ArgumentParser(description='Build the structural connectome NPZ')
    parser.add_argument('--source', type=Path, required=True, help='NPZ containing a stline matrix')
    parser.add_argument('--sequence', type=Path, required=True, help='MAT containing ROI95_in_atlas_sequence')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build_connectome(args.source, args.sequence, args.output)


if __name__ == '__main__':
    main()
