"""SymUNet++ inference with NumPy/SciPy and ONNX Runtime (no PyTorch).

Reproduces the preprocessing and inference of the SymUNet++ code (https://github.com/fathikallel1/symunetpp,
release v1.0, MIT licence), used in: F. Kallel, "Hemispheric-Asymmetry Gating for 3D Stroke Lesion
Segmentation: A Controlled Ablation against nnU-Net with External Validation and an
Open-Source CPU Tool":

LPS orientation -> ADC on the DWI grid, FLAIR registered to the DWI -> 1 mm isotropic (B-spline) -> clip >= 0 ->
brain mask (thresholded DWI + ADC, largest component) -> z-score inside the brain (0.5-99.5th percentiles) ->
left-right axis cropped/padded to 160 voxels centred on the brain -> z and y padded to multiples of 16 ->
sliding window along z and y only (the left-right axis is always whole, so every window keeps the mid-sagittal
plane at its centre), Gaussian weighting, 50 % overlap, test-time flip along the two non-lateral axes ->
average of the folds -> probability x brain mask -> back to the native DWI grid (linear) -> threshold 0.5 ->
removal of components smaller than ``min_voxels`` voxels.

Model folder (written by tools/kaggle/17_strokecad_export_symunetpp.ipynb):
    model.json   {"engine": "symunetpp", "name", "channels", "patch", "lr_width", "spacing", "thr", "min_voxels", ...}
    fold_k.onnx  input (1, 3, pz, py, lr_width) float32 -> output (1, 1, pz, py, lr_width) logits
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

MODALITIES = ("DWI", "ADC", "FLAIR")


@dataclass
class SymBundle:
    """A SymUNet++ model exported to ONNX (one or several folds)."""
    folder: str
    fold_files: list
    meta: dict = field(default_factory=dict)

    @property
    def patch_size(self):
        p = self.meta.get("patch", [96, 128])
        return (p[0], p[1], self.lr_width)

    @property
    def lr_width(self):
        return int(self.meta.get("lr_width", 160))

    @property
    def spacing(self):
        return [float(self.meta.get("spacing", 1.0))] * 3

    @property
    def channels(self):
        return list(self.meta.get("channels", MODALITIES))

    @property
    def orientation(self):
        return "LPS"

    @property
    def mirror_axes(self):
        return (0, 1)   # z and y only: a left-right flip would swap the hemispheres


def is_symunetpp(folder: str) -> bool:
    p = os.path.join(folder, "model.json")
    return os.path.exists(p) and json.load(open(p)).get("engine") == "symunetpp"


def load_bundle(folder: str) -> SymBundle:
    meta = json.load(open(os.path.join(folder, "model.json")))
    if meta.get("engine") != "symunetpp":
        raise ValueError("not a SymUNet++ model folder")
    if [c.upper() for c in meta.get("channels", MODALITIES)] != list(MODALITIES):
        raise NotImplementedError("SymUNet++ models take DWI, ADC and FLAIR, in this order")
    folds = sorted(f for f in os.listdir(folder) if f.startswith("fold_") and f.endswith(".onnx"))
    return SymBundle(folder, [os.path.join(folder, f) for f in folds], meta)


# ----------------------------------------------------------------------------------------------- preprocessing
def resample_iso(img: sitk.Image, spacing=1.0, interp=sitk.sitkBSpline) -> sitk.Image:
    old_sp, old_sz = img.GetSpacing(), img.GetSize()
    new_sz = [int(round(o * s / spacing)) for o, s in zip(old_sz, old_sp)]
    return sitk.Resample(img, new_sz, sitk.Transform(), interp, img.GetOrigin(),
                         (spacing,) * 3, img.GetDirection(), 0.0, img.GetPixelID())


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


def zscore(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    vals = x[m > 0]
    if vals.size == 0:
        return np.zeros_like(x, dtype=np.float32)
    lo, hi = np.percentile(vals, [0.5, 99.5])
    vals = np.clip(vals, lo, hi)
    out = (np.clip(x, lo, hi) - vals.mean()) / (vals.std() + 1e-8)
    out[m == 0] = 0
    return out.astype(np.float32)


def center_lr(arrays: dict, brain: np.ndarray, width: int):
    xs = np.nonzero(brain.any(axis=(0, 1)))[0]
    cx = int(round((xs.min() + xs.max()) / 2)) if xs.size else brain.shape[2] // 2
    start = cx - width // 2
    out = {}
    for k, a in arrays.items():
        pad_lo = max(0, -start)
        pad_hi = max(0, start + width - a.shape[-1])
        a2 = np.pad(a, [(0, 0)] * (a.ndim - 1) + [(pad_lo, pad_hi)])
        s = start + pad_lo
        out[k] = a2[..., s:s + width]
    return out, start


def pad_to_multiple(arrays: dict, multiple: int = 16, min_shape=(96, 128)):
    a0 = next(iter(arrays.values()))
    z, y = a0.shape[-3], a0.shape[-2]
    tz = max(min_shape[0], int(np.ceil(z / multiple) * multiple))
    ty = max(min_shape[1], int(np.ceil(y / multiple) * multiple))
    pads = ((0, tz - z), (0, ty - y))
    return {k: np.pad(a, [(0, 0)] * (a.ndim - 3) + list(pads) + [(0, 0)]) for k, a in arrays.items()}


def register_to(fixed: sitk.Image, moving: sitk.Image) -> sitk.Image:
    """Affine registration (Mattes MI, 3 levels) of moving onto fixed, as in SymUNet++ (and engine/pipeline.py)."""
    fixed_f, moving_f = sitk.Cast(fixed, sitk.sitkFloat32), sitk.Cast(moving, sitk.sitkFloat32)
    init = sitk.CenteredTransformInitializer(fixed_f, moving_f, sitk.AffineTransform(3),
                                             sitk.CenteredTransformInitializerFilter.GEOMETRY)
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(32)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.2, seed=42)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-4, 200)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2, 1, 0])
    reg.SetInitialTransform(init, inPlace=False)
    tr = reg.Execute(fixed_f, moving_f)
    return sitk.Resample(moving, fixed, tr, sitk.sitkBSpline, 0.0, sitk.sitkFloat32)


def preprocess(dwi: sitk.Image, adc: sitk.Image, flair: sitk.Image | None, bundle: SymBundle):
    """Native (not co-registered) DWI, ADC and optional FLAIR, processed exactly as by SymUNet++'s
    data.preprocess_case: everything is oriented to LPS first, then the ADC is resampled onto the DWI and the FLAIR
    registered to it. Returns (image, brain, geom)."""
    lps = {"dwi": sitk.DICOMOrient(sitk.Cast(dwi, sitk.sitkFloat32), "LPS")}
    lps["adc"] = sitk.Resample(sitk.DICOMOrient(sitk.Cast(adc, sitk.sitkFloat32), "LPS"), lps["dwi"], sitk.Transform(),
                               sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    if flair is not None:
        lps["flair"] = register_to(lps["dwi"], sitk.DICOMOrient(sitk.Cast(flair, sitk.sitkFloat32), "LPS"))
    else:
        z = sitk.Image(lps["dwi"].GetSize(), sitk.sitkFloat32)
        z.CopyInformation(lps["dwi"])
        lps["flair"] = z
    iso = {k: resample_iso(v, bundle.spacing[0], sitk.sitkBSpline) for k, v in lps.items()}
    ref = iso["dwi"]
    arr = {k: np.clip(sitk.GetArrayFromImage(v), 0, None) for k, v in iso.items()}
    brain = brain_mask(arr["dwi"], arr["adc"])
    # SymUNet++ stores the preprocessed image in float16 (data.preprocess_case); the models were trained and evaluated
    # on these rounded values, so the same rounding is applied here
    image = np.stack([zscore(arr[m], brain) for m in ("dwi", "adc", "flair")]).astype(np.float16).astype(np.float32)
    stack = {"image": image, "brain": brain}
    stack, x_offset = center_lr(stack, brain, bundle.lr_width)
    cropped_shape = stack["brain"].shape
    stack = pad_to_multiple(stack, 16, (max(96, bundle.patch_size[0]), max(128, bundle.patch_size[1])))  # as in SymUNet++
    geom = {"ref": ref, "x_offset": int(x_offset), "cropped_shape": list(cropped_shape)}
    return stack["image"], stack["brain"], geom


# ----------------------------------------------------------------------------------------------- inference
def gaussian(shape, sigma_scale=0.125):
    grids = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    g = np.ones(shape, dtype=np.float32)
    for ax, s in enumerate(shape):
        c, sig = (s - 1) / 2, s * sigma_scale
        g *= np.exp(-((grids[ax] - c) ** 2) / (2 * sig ** 2)).astype(np.float32)
    g /= g.max()
    return np.maximum(g, 1e-3)


def starts(n, p, step):
    if n <= p:
        return [0]
    s = list(range(0, n - p + 1, step))
    if s[-1] != n - p:
        s.append(n - p)
    return s


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def predict_probability(image: np.ndarray, bundle: SymBundle, folds, mirroring=True, overlap=0.5, progress=None):
    """Probability map of a (C, Z, Y, X) preprocessed volume, averaged over the folds' ONNX sessions."""
    _, Z, Y, X = image.shape
    pz, py = min(bundle.patch_size[0], Z), min(bundle.patch_size[1], Y)
    w = gaussian((pz, py, X))
    flips = [None, (2, 3)] if mirroring else [None]
    windows = [(z0, y0) for z0 in starts(Z, pz, max(1, int(pz * (1 - overlap))))
               for y0 in starts(Y, py, max(1, int(py * (1 - overlap))))]
    total = len(windows) * len(folds.sessions) * len(flips)
    done = 0
    out = np.zeros((Z, Y, X), np.float32)
    for sess in folds.sessions:
        acc = np.zeros((Z, Y, X), np.float32)
        norm = np.zeros((Z, Y, X), np.float32)
        for z0, y0 in windows:
            x = np.ascontiguousarray(image[None, :, z0:z0 + pz, y0:y0 + py, :], dtype=np.float32)
            prob = 0
            for fl in flips:
                xi = np.ascontiguousarray(np.flip(x, axis=fl)) if fl else x
                logit = folds.run(sess, xi).astype(np.float32)
                if fl:
                    logit = np.flip(logit, axis=fl)
                prob = prob + _sigmoid(logit)
                done += 1
                if progress:
                    progress(done / total)
            prob = (prob / len(flips))[0, 0]
            acc[z0:z0 + pz, y0:y0 + py] += prob * w
            norm[z0:z0 + pz, y0:y0 + py] += w
        out += acc / np.maximum(norm, 1e-6)
    return out / len(folds.sessions)


def to_dwi_grid(prob: np.ndarray, geom: dict, dwi: sitk.Image) -> sitk.Image:
    """Places a probability on the preprocessed grid back onto the native DWI grid (linear interpolation)."""
    ref = geom["ref"]
    z, y, _ = geom["cropped_shape"]
    prob = prob[:z, :y, :]
    size = ref.GetSize()
    full = np.zeros((size[2], size[1], size[0]), dtype=np.float32)
    start = geom["x_offset"]
    src_lo, dst_lo = max(0, -start), max(0, start)
    n = min(prob.shape[-1] - src_lo, full.shape[-1] - dst_lo)
    full[..., dst_lo:dst_lo + n] = prob[..., src_lo:src_lo + n]
    img = sitk.GetImageFromArray(full)
    img.CopyInformation(ref)
    dwi_f = sitk.Cast(dwi, sitk.sitkFloat32)
    native_lps = sitk.DICOMOrient(dwi_f, "LPS")
    out = sitk.Resample(img, native_lps, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    return sitk.Resample(out, dwi_f, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)


def postprocess(prob: np.ndarray, thr=0.5, min_voxels=10) -> np.ndarray:
    m = prob >= thr
    lab, n = ndimage.label(m, structure=np.ones((3, 3, 3), bool))
    if n:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = np.isin(lab, 1 + np.nonzero(sizes >= min_voxels)[0])
    return m.astype(np.uint8)


def segment(dwi, adc, flair, bundle: SymBundle, folds, mirroring=True, progress=None):
    """Native DWI, ADC and optional FLAIR (as imported). Returns (mask, probability) as SimpleITK images on the DWI grid."""
    image, brain, geom = preprocess(dwi, adc, flair, bundle)
    prob = predict_probability(image, bundle, folds, mirroring=mirroring, progress=progress)
    prob_img = to_dwi_grid(prob * brain, geom, dwi)
    arr = sitk.GetArrayFromImage(prob_img)
    mask = postprocess(arr, float(bundle.meta.get("thr", 0.5)), int(bundle.meta.get("min_voxels", 10)))
    mask_img = sitk.GetImageFromArray(mask)
    mask_img.CopyInformation(prob_img)
    return mask_img, prob_img
