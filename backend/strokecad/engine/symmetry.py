"""Contralateral (mirror) analysis: registration of the image onto its left-right flipped copy, per-component
features, symmetry-based false-positive filter (configuration "Clf-sym" of the companion paper) and lesion measures.

The features are computed exactly as in scripts/symfp.py of the SymUNet++ repository (notebook 14 v4), on the grid of
the prediction (native DWI grid), after reorientation to RAS.
"""
from __future__ import annotations

import json
import os

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

CONN = np.ones((3, 3, 3), bool)


def ras(img):
    return sitk.DICOMOrient(img, "RAS")


def brain_mask(dwi: np.ndarray, adc: np.ndarray) -> np.ndarray:
    v = dwi.astype(np.float32)
    thr = np.percentile(v[v > 0], 25) if np.any(v > 0) else 0
    m = (v > thr) & (adc > 0)
    m = ndimage.binary_opening(m, iterations=2)
    lab, n = ndimage.label(m)
    if n > 1:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    m = ndimage.binary_closing(m, iterations=3)
    m = ndimage.binary_fill_holes(m)
    return m.astype(np.uint8)


def mirror_transform(dwi, iterations=200):
    """Rigid transform mapping the left-right flipped image onto the original (Mattes MI). The settings (200
    iterations per level) are those of the companion paper, on which the filter features were learned."""
    prev = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)   # deterministic result
    try:
        return _mirror_transform(dwi, iterations)
    finally:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(prev)


def _mirror_transform(dwi, iterations=200):
    f = sitk.Cast(dwi, sitk.sitkFloat32)
    flipped = sitk.Flip(f, [True, False, False])
    flipped.CopyInformation(f)
    init = sitk.CenteredTransformInitializer(f, flipped, sitk.Euler3DTransform(),
                                             sitk.CenteredTransformInitializerFilter.GEOMETRY)
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(32)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.2, seed=1)   # seed 0 would mean "wall clock" in SimpleITK (non-reproducible)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-4, iterations)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2, 1, 0])
    reg.SetInitialTransform(init, inPlace=False)
    reg.SetNumberOfThreads(1)
    tr = reg.Execute(f, flipped)
    return tr, reg.GetMetricValue()


def mirrored(img, tr, nearest=False):
    fl = sitk.Flip(img, [True, False, False])
    fl.CopyInformation(img)
    return sitk.Resample(fl, img, tr, sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear, 0.0, img.GetPixelID())


def on_grid(img, ref, nearest=False):
    return sitk.Resample(img, ref, sitk.Transform(), sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear,
                         0.0, img.GetPixelID())


# ----------------------------------------------------------------------------------------------- classifier
class TreeEnsemble:
    """Evaluates the JSON dump of a binary HistGradientBoostingClassifier (tools/train_symfp.py)."""

    def __init__(self, path):
        d = json.load(open(path))
        self.baseline = d["baseline"]
        self.trees = [{k: np.asarray(v) for k, v in t.items()} for t in d["trees"]]

    def predict_proba(self, X):
        X = np.asarray(X, float)
        raw = np.full(len(X), self.baseline)
        for t in self.trees:
            for i, x in enumerate(X):
                n = 0
                while not t["is_leaf"][n]:
                    v = x[t["feature_idx"][n]]
                    if np.isnan(v):
                        n = t["left"][n] if t["missing_go_to_left"][n] else t["right"][n]
                    else:
                        n = t["left"][n] if v <= t["num_threshold"][n] else t["right"][n]
                raw[i] += t["value"][n]
        return 1 / (1 + np.exp(-raw))


class SymmetryFilter:
    def __init__(self, folder):
        self.cfg = json.load(open(os.path.join(folder, "symfp.json")))
        self.model = TreeEnsemble(os.path.join(folder, "symfp_trees.json"))

    def decide(self, comps: list[dict]):
        """Adds score, eligible, protected and removed_by_filter to each component dict (one prediction)."""
        if not comps:
            return comps
        X = [[np.nan if c.get(f) is None else c[f] for f in self.cfg["features"]] for c in comps]
        s = self.model.predict_proba(X)
        big = int(np.argmax([c["size_ml"] for c in comps]))
        top = s == s.max()
        for i, c in enumerate(comps):
            prot = bool(top[i] or i == big)
            elig = (not prot) and c["size_ml"] <= self.cfg["cap_ml"]
            c.update(score=float(s[i]), protected=prot, eligible=bool(elig),
                     removed_by_filter=bool(elig and s[i] < self.cfg["threshold"]))
        return comps


# ----------------------------------------------------------------------------------------------- features
def _corr(a, b):
    if a.std() == 0 or b.std() == 0:
        return None
    v = float(np.corrcoef(a, b)[0, 1])
    return v if np.isfinite(v) else None


def analyse(pred: sitk.Image, dwi: sitk.Image, adc: sitk.Image, flair: sitk.Image | None = None):
    """pred, dwi, adc (and flair) on the same grid. Returns (components, case_info, arrays for display).

    Component features follow scripts/symfp.py; lesion measures (hemisphere, ratios to the mirror region,
    FLAIR ratio) are added for display and reporting.
    """
    pred_r = ras(sitk.Cast(pred, sitk.sitkUInt8))
    dwi_r = on_grid(ras(sitk.Cast(dwi, sitk.sitkFloat32)), pred_r)
    adc_r = on_grid(ras(sitk.Cast(adc, sitk.sitkFloat32)), pred_r)
    flair_r = on_grid(ras(sitk.Cast(flair, sitk.sitkFloat32)), pred_r) if flair is not None else None
    tr, metric = mirror_transform(dwi_r)
    D, A = sitk.GetArrayFromImage(dwi_r), sitk.GetArrayFromImage(adc_r)
    Dm, Am = sitk.GetArrayFromImage(mirrored(dwi_r, tr)), sitk.GetArrayFromImage(mirrored(adc_r, tr))
    F = sitk.GetArrayFromImage(flair_r) if flair_r is not None else None
    Fm = sitk.GetArrayFromImage(mirrored(flair_r, tr)) if flair_r is not None else None
    P = sitk.GetArrayFromImage(pred_r) > 0
    Pm = sitk.GetArrayFromImage(mirrored(pred_r, tr, nearest=True)) > 0
    B = brain_mask(D, A) > 0
    if B.sum() < 1000:
        B = D > np.percentile(D[D > 0], 5) if (D > 0).any() else np.ones_like(D, bool)
    sp = pred_r.GetSpacing()
    vox_ml = float(np.prod(sp)) / 1000.0
    dmed, dmad = np.median(D[B]), np.median(np.abs(D[B] - np.median(D[B]))) + 1e-6
    amed = np.median(A[B & (A > 0)]) if (B & (A > 0)).any() else 1.0
    dist = ndimage.distance_transform_edt(B, sampling=sp[::-1])
    zz = np.nonzero(B.any((1, 2)))[0]
    lab, n = ndimage.label(P, CONN)
    # mid-sagittal reference: a point and its mirror image are symmetric about the mid-sagittal plane
    comps = []
    objs = ndimage.find_objects(lab)
    for c in range(1, n + 1):
        # work in the bounding box enlarged by one voxel (enough for the one-voxel dilation)
        bb = tuple(slice(max(s.start - 1, 0), min(s.stop + 1, dim)) for s, dim in zip(objs[c - 1], lab.shape))
        off = np.array([s.start for s in bb])
        m = lab[bb] == c
        Db, Dmb, Ab, Amb = D[bb], Dm[bb], A[bb], Am[bb]
        size = m.sum() * vox_ml
        d_l, d_m = (Db[m].mean() - dmed) / dmad, (Dmb[m].mean() - dmed) / dmad
        a_l, a_m = Ab[m].mean() / amed, Amb[m].mean() / amed
        md = ndimage.binary_dilation(m, CONN, iterations=1)
        idx = np.argwhere(m) + off
        cz, cy, cx = idx.mean(0)
        p_world = np.array(pred_r.TransformContinuousIndexToPhysicalPoint((float(cx), float(cy), float(cz))))
        # contralateral point of p, as used by mirrored(): the value at p on the mirrored image is the flipped
        # image at tr(p), i.e. the original image at flip(tr(p)). The mid-sagittal plane passes through the midpoint
        # of p and its contralateral point; RAS: +x points to the patient's left (G), -x to the right (D).
        q = pred_r.TransformPhysicalPointToContinuousIndex(tr.TransformPoint(tuple(float(v) for v in p_world)))
        q = (pred_r.GetSize()[0] - 1 - q[0], q[1], q[2])
        p_mirror = np.array(pred_r.TransformContinuousIndexToPhysicalPoint(q))
        side = "G" if p_world[0] > (p_world[0] + p_mirror[0]) / 2 else "D"
        comp = dict(
            comp=c, size_ml=float(size), n_vox=int(m.sum()),
            z_rel=float((cz - zz.min()) / max(1, np.ptp(zz))) if len(zz) else None,
            dist_edge_mm=float(dist[bb][m].mean()), dwi_z=float(d_l), dwi_z_mirror=float(d_m), dwi_asym=float(d_l - d_m),
            dwi_ratio=float((Db[m].mean() + 1e-6) / (Dmb[m].mean() + 1e-6)), adc_r=float(a_l), adc_r_mirror=float(a_m),
            adc_asym=float(a_l - a_m), mirror_pred_frac=float(Pm[bb][md].mean()),
            corr_mirror=_corr(Db[md], Dmb[md]) if md.sum() > 3 else None,
            hemisphere=side, centroid_lps=[float(v) for v in p_world],
            slice_range=[int(idx[:, 0].min()), int(idx[:, 0].max())],
            adc_mean=float(Ab[m].mean()), adc_ratio_mirror=float(Ab[m].mean() / max(Amb[m].mean(), 1e-6)),
            flair_ratio_mirror=float(F[bb][m].mean() / max(Fm[bb][m].mean(), 1e-6)) if F is not None else None,
        )
        comps.append(comp)
    info = dict(reg_metric=float(metric), vox_ml=vox_ml, n_components=n, brain_ml=float(B.sum() * vox_ml),
                adc_coverage=float((A[B] > 0).mean()))
    info.update(mirror_qc(pred_r, tr, B, D, Dm))
    info.update(mirror_convergence(dwi_r, tr, metric))
    if F is not None:
        info["flair_brain_dice"] = _flair_dice(B, F)
    lab_img = sitk.GetImageFromArray(lab.astype(np.uint16))
    lab_img.CopyInformation(pred_r)
    lab_mirror = sitk.GetArrayFromImage(mirrored(lab_img, tr, nearest=True)).astype(np.uint16)
    arrays = dict(lab=lab.astype(np.uint16), lab_mirror=lab_mirror, dwi=D, adc=A, flair=F, ref=pred_r, transform=tr,
                  brain=B.astype(np.uint8), dwi_mirror=Dm)
    return comps, info, arrays


def mirror_qc(ref, tr, B, D, Dm):
    """Quality indicators of the mirror registration.

    - rotation (degrees) and translation (mm) of the rigid transform: the flipped image is rotated by about twice the
      head's tilt from the mid-sagittal plane, so large angles mean a strongly tilted head or a failed registration;
    - mid-sagittal plane: the plane of the midpoints of brain voxels and of their contralateral points (exactly planar
      for a reflection composed with a rigid transform, so it says nothing about the registration quality by itself:
      it is a visual aid, to be compared with the interhemispheric fissure), given in
      the coordinates of the served display volumes (z, rows, columns; rows anterior to posterior, columns patient
      right to left) as col = a * row + b * z + c, to be drawn by the viewer;
    - correlation of the DWI with its registered mirror image inside the brain mask.
    """
    out = {}
    inner = tr
    try:
        c = sitk.CompositeTransform(tr)
        if c.GetNumberOfTransforms() == 1:
            inner = c.GetNthTransform(0)
    except Exception:  # noqa: BLE001
        pass
    p = list(inner.GetParameters())
    if inner.GetName() == "Euler3DTransform" and len(p) == 6:
        rot = [float(np.degrees(v)) for v in p[:3]]
        out.update(mirror_rotation_deg=rot, mirror_translation_mm=[float(v) for v in p[3:]],
                   mirror_angle_deg=float(np.degrees(np.arccos(np.clip((np.trace(np.array(inner.GetMatrix()).reshape(3, 3)) - 1) / 2, -1, 1)))))
    nz, ny, nx = B.shape
    idx = np.argwhere(B)
    if len(idx) >= 50:
        rng = np.random.default_rng(0)
        idx = idx[rng.choice(len(idx), min(3000, len(idx)), replace=False)]
        mids = []
        for z, y, x in idx:
            w = ref.TransformContinuousIndexToPhysicalPoint((float(x), float(y), float(z)))
            q = ref.TransformPhysicalPointToContinuousIndex(tr.TransformPoint(w))
            q = (nx - 1 - q[0], q[1], q[2])
            mids.append(((x + q[0]) / 2, (y + q[1]) / 2, (z + q[2]) / 2))
        m = np.array(mids)
        X = np.c_[m[:, 1], m[:, 2], np.ones(len(m))]
        (a, b, c), *_ = np.linalg.lstsq(X, m[:, 0], rcond=None)
        # served volumes are flipped on rows and columns: col' = nx-1-col, row' = ny-1-row
        out["midplane"] = {"a": float(a), "b": float(-b), "c": float(nx - 1 - c - a * (ny - 1))}
    if B.sum() > 100:
        v = _corr(D[B > 0].astype(np.float64), Dm[B > 0].astype(np.float64))
        if v is not None:
            out["mirror_corr"] = v
    # brain-mask contact with the first / last slice (relative to the largest slice): partial coverage
    area = B.reshape(nz, -1).sum(1).astype(float)
    if area.max() > 0:
        out["edge_slice_frac"] = [float(area[0] / area.max()), float(area[-1] / area.max())]
    return out


def _rigid(tr):
    try:
        c = sitk.CompositeTransform(tr)
        if c.GetNumberOfTransforms() == 1:
            return c.GetNthTransform(0)
    except Exception:  # noqa: BLE001
        pass
    return tr


def mirror_convergence(dwi_r, tr, metric, iterations=1000):
    """Convergence check of the mirror registration: the same registration with 5 times more iterations per level.
    With the paper's 200 iterations, the coarse levels can stop before convergence when the head is strongly tilted
    (synthetic phantom tilted by 14 degrees: rotation 17.5 instead of 28 degrees). The features keep the paper's
    registration; a large difference only flags the case for visual control."""
    tr2, m2 = mirror_transform(dwi_r, iterations)
    a, b = _rigid(tr), _rigid(tr2)
    try:
        R1, R2 = (np.array(t.GetMatrix()).reshape(3, 3) for t in (a, b))
        dang = float(np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1))))
        c = np.array(dwi_r.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2 for s in dwi_r.GetSize()]))
        dmm = float(np.linalg.norm(np.array(a.TransformPoint(tuple(c))) - np.array(b.TransformPoint(tuple(c)))))
    except Exception:  # noqa: BLE001
        return {}
    return {"mirror_conv_rot_deg": dang, "mirror_conv_shift_mm": dmm, "mirror_conv_metric": float(m2),
            "mirror_conv_gain": float(metric - m2)}


def _flair_dice(B, F):
    """Overlap of the DWI brain mask with a head mask of the registered FLAIR (gross misregistration check)."""
    v = F[F > 0]
    if v.size < 100:
        return None
    m = F > np.percentile(v, 25)
    m = ndimage.binary_opening(m, iterations=2)
    lab, n = ndimage.label(m)
    if n > 1:
        m = lab == (1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1)))))
    m = ndimage.binary_fill_holes(ndimage.binary_closing(m, iterations=3))
    return float(2 * (m & B).sum() / max(m.sum() + B.sum(), 1))


def summarise(comps):
    kept = [c for c in comps if c.get("kept", not c.get("removed_by_filter", False))]
    vol = sum(c["size_ml"] for c in kept)
    sides = sorted({c["hemisphere"] for c in kept})
    return dict(n_lesions=len(kept), total_ml=float(vol), largest_ml=float(max([c["size_ml"] for c in kept], default=0.0)),
                hemispheres=sides, n_removed=len(comps) - len(kept))
