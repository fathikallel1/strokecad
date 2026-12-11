#!/usr/bin/env python
"""Synthetic stroke phantom (DWI b1000, ADC, FLAIR, lesion mask) for tests and demonstrations. Not a real patient."""
import argparse, os
import numpy as np, SimpleITK as sitk
from scipy import ndimage


def make(out, seed=0, side='D', lesion=True, spacing=(1.2, 1.2, 5.0), size=(192, 192, 28)):
    r = np.random.default_rng(seed)
    X, Y, Z = size
    z, y, x = np.mgrid[:Z, :Y, :X].astype(float)
    cz, cy, cx = Z / 2, Y / 2, X / 2
    rz, ry, rx = Z * 0.47, Y * 0.43, X * 0.36
    head = ((x - cx) / (rx + 6)) ** 2 + ((y - cy) / (ry + 6)) ** 2 + ((z - cz) / (rz + 1)) ** 2 < 1
    brain = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 + ((z - cz) / rz) ** 2 < 1
    wm = ((x - cx) / (rx * 0.72)) ** 2 + ((y - cy) / (ry * 0.75)) ** 2 + ((z - cz) / (rz * 0.8)) ** 2 < 1
    vent = (((np.abs(x - cx) - 9) / 6) ** 2 + ((y - cy + 6) / 22) ** 2 + ((z - cz) / 4) ** 2 < 1)
    skull = head & ~brain
    tex = ndimage.gaussian_filter(r.normal(0, 1, (Z, Y, X)), (0.6, 3, 3))
    dwi = np.where(brain, 60 + 8 * tex, 0) + np.where(wm, -8, 0) + np.where(skull, 15, 0)
    adc = np.where(brain, 800 + 40 * tex, 0) + np.where(wm, -80, 0)
    flair = np.where(brain, 110 + 10 * tex, 0) + np.where(wm, -20, 0) + np.where(skull, 30, 0)
    dwi[vent], adc[vent], flair[vent] = 15, 2800, 25
    les = np.zeros((Z, Y, X), bool)
    if lesion:
        sx = 1 if side == 'D' else -1   # direction -x: larger column index = patient's right
        lx, ly, lz = cx + sx * rx * 0.55, cy - ry * 0.15, cz + 2
        les = (((x - lx) / 13) ** 2 + ((y - ly) / 18) ** 2 + ((z - lz) / 3.2) ** 2 + 0.25 * ndimage.gaussian_filter(r.normal(0, 1, (Z, Y, X)), 2) < 1) & brain
        les |= (((x - (lx + sx * 4)) / 4) ** 2 + ((y - (ly + 30)) / 4) ** 2 + ((z - (lz - 3)) / 1.2) ** 2 < 1) & brain  # satellite
        dwi[les] += 70; adc[les] *= 0.55; flair[les] += 18
    # small bright spots present on BOTH sides (physiological/artefactual hyperintensities -> classic false positives)
    for dx in (-1, 1):
        sp = ((x - (cx + dx * rx * 0.85)) / 2.5) ** 2 + ((y - (cy + ry * 0.6)) / 2.5) ** 2 + ((z - 4) / 0.8) ** 2 < 1
        dwi[sp & brain] += 75; adc[sp & brain] *= 0.9
    noise = lambda a, s: np.abs(a + r.normal(0, s, a.shape)) * head
    vols = {'dwi': noise(dwi, 4), 'adc': noise(adc, 30), 'flair': noise(flair, 5)}
    os.makedirs(out, exist_ok=True)
    for k, a in list(vols.items()) + [('mask', les.astype(np.uint8))]:
        im = sitk.GetImageFromArray(a.astype(np.float32 if k != 'mask' else np.uint8))
        im.SetSpacing(spacing); im.SetOrigin((-X * spacing[0] / 2, -Y * spacing[1] / 2, -Z * spacing[2] / 2))
        im.SetDirection((-1, 0, 0, 0, -1, 0, 0, 0, 1))   # LPS->RAS axes like most clinical NIfTI exports
        sitk.WriteImage(im, os.path.join(out, f'{k}.nii.gz'))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--side', default='D', choices=['D', 'G']); a = ap.parse_args()
    make(a.out, a.seed, a.side)
