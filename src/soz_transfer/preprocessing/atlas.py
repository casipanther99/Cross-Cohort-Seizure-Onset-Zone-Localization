import csv
from pathlib import Path

import nibabel as nib
import numpy as np

ATLAS_DIR = Path(__file__).resolve().parents[3] / 'data' / 'atlas'


def sphere_offsets(radius):
    grid = np.arange(-radius, radius + 1)
    x, y, z = np.meshgrid(grid, grid, grid, indexing='ij')
    keep = x ** 2 + y ** 2 + z ** 2 <= radius ** 2
    return np.stack([x[keep], y[keep], z[keep]], axis=1)


def assign_roi40(xyz, volume, affine, intensity_to_roi):
    voxel = np.rint(nib.affines.apply_affine(np.linalg.inv(affine), xyz)).astype(int)
    shape = np.array(volume.shape)
    inside = ((voxel >= 0) & (voxel < shape)).all(axis=1)
    labels = np.zeros(len(xyz), dtype=int)
    labels[inside] = volume[tuple(voxel[inside].T)].astype(int)
    for i in np.flatnonzero(inside & (labels == 0)):
        for radius in range(1, 7):
            points = sphere_offsets(radius) + voxel[i]
            points = points[((points >= 0) & (points < shape)).all(axis=1)]
            values = volume[tuple(points.T)]
            values = values[values > 0]
            if len(values):
                unique, count = np.unique(values, return_counts=True)
                labels[i] = int(unique[np.argmax(count)])
                break
    return np.array([intensity_to_roi.get(int(label), 0) for label in labels], dtype=int)


def ball_offsets():
    grid = np.arange(-1., 1. + 1e-9, .1)
    offsets = np.stack(np.meshgrid(grid, grid, grid, indexing='ij'), -1).reshape(-1, 3)
    offsets = offsets[np.linalg.norm(offsets, axis=1) <= 1.]
    weights = np.exp(-.5 * (np.linalg.norm(offsets, axis=1) / 3.) ** 2)
    return offsets, weights


def assign_roi95(xyz, volume, affine):
    offsets, weights = ball_offsets()
    inverse, shape = np.linalg.inv(affine), np.array(volume.shape)
    total, labels = weights.sum(), np.zeros(len(xyz), dtype=np.int64)
    for start in range(0, len(xyz), 256):
        points = xyz[start:start + 256, None, :] + offsets[None]
        voxels = np.rint(points @ inverse[:3, :3].T + inverse[:3, 3]).astype(np.int64)
        inside = ((voxels >= 0) & (voxels < shape)).all(axis=-1)
        values = np.zeros(voxels.shape[:2], dtype=np.int64)
        values[inside] = volume[tuple(voxels[inside].T)]
        for row in range(len(values)):
            unique, inverse_index = np.unique(values[row], return_inverse=True)
            score = np.bincount(inverse_index, weights=weights, minlength=len(unique))
            zero = score[0] if unique[0] == 0 else 0.
            if zero >= .90 * total:
                continue
            first = 1 if unique[0] == 0 else 0
            labels[start + row] = unique[first:][np.argmax(score[first:])]
    return labels


class AtlasMapper:
    def __init__(self, aal_volume, roi95_volume, mapping=ATLAS_DIR / 'aal_to_roi40.csv'):
        aal, structural = nib.load(aal_volume), nib.load(roi95_volume)
        if len(aal.shape) != 3 or len(structural.shape) != 3:
            raise ValueError('Atlas volumes must be three-dimensional label images')
        self.aal_volume, self.aal_affine = np.asarray(aal.dataobj), aal.affine
        self.roi95_volume, self.roi95_affine = np.asarray(structural.dataobj).astype(int), structural.affine
        with Path(mapping).open(newline='') as handle:
            self.mapping = {int(r['intensity']): int(r['roi']) for r in csv.DictReader(handle)}

    def assign(self, xyz):
        return (assign_roi40(xyz, self.aal_volume, self.aal_affine, self.mapping),
                assign_roi95(xyz, self.roi95_volume, self.roi95_affine))
