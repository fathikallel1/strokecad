"""nnU-Net v2 preprocessing, sliding-window inference and export, reimplemented with NumPy/SciPy and ONNX Runtime.

The functions below follow nnU-Net v2 (Isensee et al., Nature Methods 2021; https://github.com/MIC-DKFZ/nnUNet,
Apache License 2.0) step by step, so that StrokeCAD needs neither PyTorch nor nnU-Net at run time:
transpose -> crop to non-zero -> z-score -> resample (order 3, separate z for anisotropic data) -> pad -> sliding
window with Gaussian weighting (step 0.5) and optional mirroring -> fold averaging -> resample logits back
(order 1) -> argmax -> uncrop -> transpose back. Several functions are adapted from nnU-Net v2, acvl_utils and
batchgenerators (all Apache 2.0); the original copyright notices apply to those parts.

Agreement with nnU-Net/PyTorch is checked by tools/validate_against_nnunet.py.
"""
from __future__ import annotations

import itertools
import json
import os
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter, map_coordinates
from skimage.transform import resize

ANISO_THRESHOLD = 3


# ----------------------------------------------------------------------------------------------- plans
@dataclass
class ModelBundle:
    """Everything needed to run one nnU-Net 3d_fullres model (one or several folds)."""
    folder: str
    plans: dict
    dataset: dict
    config: dict
    fold_files: list
    mirror_axes: tuple = (0, 1, 2)
    orientation: str | None = None   # orientation code of the training images (e.g. "LPS"), if known
    meta: dict = field(default_factory=dict)

    @property
    def patch_size(self):
        return tuple(self.config["patch_size"])

    @property
    def spacing(self):
        return list(self.config["spacing"])

    @property
    def channels(self):
        return [self.dataset["channel_names"][k] for k in sorted(self.dataset["channel_names"], key=int)]


def load_bundle(folder: str, configuration: str = "3d_fullres") -> ModelBundle:
    """Folder layout written by tools/export_onnx.py: plans.json, dataset.json, model.json, fold_k.onnx."""
    plans = json.load(open(os.path.join(folder, "plans.json")))
    dataset = json.load(open(os.path.join(folder, "dataset.json")))
    meta = json.load(open(os.path.join(folder, "model.json"))) if os.path.exists(os.path.join(folder, "model.json")) else {}
    if meta.get("nnunet_version") == 1:
        v1 = plans["strokecad_v1"]
        config = {"patch_size": v1["patch_size"], "spacing": v1["spacing"]}
        folds = sorted(f for f in os.listdir(folder) if f.startswith("fold_") and f.endswith(".onnx"))
        return ModelBundle(folder, plans, dataset, config, [os.path.join(folder, f) for f in folds],
                           tuple(meta.get("mirror_axes", (0, 1, 2))), meta.get("orientation"), meta)
    config = plans["configurations"][configuration]
    while "inherits_from" in config:  # nnU-Net configurations may inherit
        parent = deepcopy(plans["configurations"][config["inherits_from"]])
        parent.update({k: v for k, v in config.items() if k != "inherits_from"})
        config = parent
    labels = dataset.get("labels", {})
    if any(isinstance(v, (list, tuple)) for v in labels.values()) or "regions_class_order" in dataset:
        raise NotImplementedError("region-based models are not supported")
    if sorted(int(v) for v in labels.values()) != [0, 1]:
        raise NotImplementedError("only binary models (background + lesion) are supported")
    if plans.get("image_reader_writer", "SimpleITKIO") not in ("SimpleITKIO", None):
        # StrokeCAD reads images with SimpleITK (z, y, x order); other readers order the axes differently
        raise NotImplementedError("unsupported nnU-Net image reader: " + plans["image_reader_writer"])
    for k in ("resampling_fn_data", "resampling_fn_probabilities"):
        if config.get(k, "resample_data_or_seg_to_shape") != "resample_data_or_seg_to_shape":
            raise NotImplementedError(f"{k} = {config[k]} is not supported")
    folds = sorted(f for f in os.listdir(folder) if f.startswith("fold_") and f.endswith(".onnx"))
    return ModelBundle(folder, plans, dataset, config, [os.path.join(folder, f) for f in folds],
                       tuple(meta.get("mirror_axes", (0, 1, 2))), meta.get("orientation"), meta)


# ----------------------------------------------------------------------------------------------- cropping
def create_nonzero_mask(data: np.ndarray) -> np.ndarray:
    mask = data[0] != 0
    for c in range(1, data.shape[0]):
        mask |= data[c] != 0
    return binary_fill_holes(mask)


def get_bbox_from_mask(mask: np.ndarray):
    out = []
    for ax in range(mask.ndim):
        other = tuple(i for i in range(mask.ndim) if i != ax)
        idx = np.where(mask.any(axis=other))[0]
        out.append([int(idx[0]), int(idx[-1]) + 1] if len(idx) else [0, mask.shape[ax]])
    return out


def crop_to_nonzero(data: np.ndarray):
    mask = create_nonzero_mask(data)
    bbox = get_bbox_from_mask(mask)
    sl = tuple(slice(a, b) for a, b in bbox)
    seg = np.where(mask[sl], np.int8(0), np.int8(-1))[None]
    return data[(slice(None),) + sl], seg, bbox


# ----------------------------------------------------------------------------------------------- normalisation
def zscore(image: np.ndarray, seg: np.ndarray | None, use_mask: bool) -> np.ndarray:
    image = image.astype(np.float32, copy=False)
    if use_mask and seg is not None:
        m = seg >= 0
        mean, std = image[m].mean(), image[m].std()
        image[m] = (image[m] - mean) / max(std, 1e-8)
    else:
        mean, std = image.mean(), image.std()
        image -= mean
        image /= max(std, 1e-8)
    return image


def normalize(data, seg, config, plans):
    schemes = config["normalization_schemes"]
    use_mask = config["use_mask_for_norm"]
    for c in range(data.shape[0]):
        if schemes[c] == "ZScoreNormalization":
            data[c] = zscore(data[c], seg[0], use_mask[c])
        elif schemes[c] == "CTNormalization":
            p = plans["foreground_intensity_properties_per_channel"][str(c)]
            d = np.clip(data[c].astype(np.float32), p["percentile_00_5"], p["percentile_99_5"])
            data[c] = (d - p["mean"]) / max(p["std"], 1e-8)
        elif schemes[c] in ("NoNormalization",):
            data[c] = data[c].astype(np.float32)
        else:
            raise NotImplementedError(f"normalisation {schemes[c]} is not supported")
    return data


# ----------------------------------------------------------------------------------------------- resampling
def compute_new_shape(old_shape, old_spacing, new_spacing):
    return np.array([int(round(i / j * k)) for i, j, k in zip(old_spacing, new_spacing, old_shape)])


def _lowres_axis(spacing):
    return np.where(max(spacing) / np.array(spacing) == 1)[0]


def _sep_z(force_separate_z, current_spacing, new_spacing):
    if force_separate_z is not None:
        axis = _lowres_axis(current_spacing) if force_separate_z else None
        do = bool(force_separate_z)
    elif max(current_spacing) / min(current_spacing) > ANISO_THRESHOLD:
        do, axis = True, _lowres_axis(current_spacing)
    elif max(new_spacing) / min(new_spacing) > ANISO_THRESHOLD:
        do, axis = True, _lowres_axis(new_spacing)
    else:
        do, axis = False, None
    if axis is not None:
        if len(axis) in (2, 3):
            do, axis = False, None
        else:
            axis = int(axis[0])
    return do, axis


def resample(data, new_shape, current_spacing, new_spacing, is_seg=False, order=3, order_z=0,
             force_separate_z=False):
    assert not is_seg, "seule l'interpolation des images et des logits est utilisée"
    do_separate_z, axis = _sep_z(force_separate_z, current_spacing, new_spacing)
    shape = np.array(data[0].shape)
    new_shape = np.array(new_shape)
    if np.all(shape == new_shape):
        return data
    kwargs = {"mode": "edge", "anti_aliasing": False}
    out = np.zeros((data.shape[0], *new_shape), dtype=data.dtype)
    data = data.astype(float, copy=False)
    if do_separate_z:
        new_2d = np.delete(new_shape, axis)
        for c in range(data.shape[0]):
            tmp = new_shape.copy()
            tmp[axis] = shape[axis]
            here = np.zeros(tmp)
            for s in range(shape[axis]):
                idx = [slice(None)] * 3
                idx[axis] = s
                here[tuple(idx)] = resize(data[c][tuple(idx)], new_2d, order, **kwargs)
            if shape[axis] != new_shape[axis]:
                rows, cols, dim = new_shape
                orows, ocols, odim = here.shape
                mr, mc, md = np.mgrid[:rows, :cols, :dim]
                coord = np.array([orows / rows * (mr + 0.5) - 0.5, ocols / cols * (mc + 0.5) - 0.5,
                                  odim / dim * (md + 0.5) - 0.5])
                out[c] = map_coordinates(here, coord, order=order_z, mode="nearest")
            else:
                out[c] = here
    else:
        for c in range(data.shape[0]):
            out[c] = resize(data[c], new_shape, order, **kwargs)
    return out


def _resample_from_plans(data, new_shape, cur, new, kwargs):
    kw = {k: v for k, v in kwargs.items() if k in ("is_seg", "order", "order_z", "force_separate_z")}
    return resample(data, new_shape, cur, new, **kw)


# ----------------------------------------------------------------------------------------------- sliding window
def compute_gaussian(tile, sigma_scale=1. / 8, value_scaling_factor=10):
    tmp = np.zeros(tile)
    tmp[tuple(i // 2 for i in tile)] = 1
    g = gaussian_filter(tmp, [i * sigma_scale for i in tile], 0, mode="constant", cval=0)
    g /= np.max(g) / value_scaling_factor
    # nnU-Net casts the map to float16 *before* replacing zeros by the smallest non-zero value; doing the same keeps
    # the weights of the patch corners identical to nnU-Net's (accumulation itself stays in float32 here).
    g = g.astype(np.float16)
    g[g == 0] = g[g != 0].min()
    return g.astype(np.float32)


def compute_steps(image_size, tile, step=0.5):
    num = [int(np.ceil((i - k) / (k * step))) + 1 for i, k in zip(image_size, tile)]
    steps = []
    for d in range(len(tile)):
        mx = image_size[d] - tile[d]
        act = mx / (num[d] - 1) if num[d] > 1 else 99999999999
        steps.append([int(np.round(act * i)) for i in range(num[d])])
    return steps


def pad_to(image, min_shape):
    old = np.array(image.shape[1:])
    new = np.maximum(old, np.array(min_shape))
    diff = new - old
    lo = diff // 2
    hi = diff - lo
    pad = [(0, 0)] + [(int(a), int(b)) for a, b in zip(lo, hi)]
    out = np.pad(image, pad, mode="constant", constant_values=0)
    slicer = tuple([slice(None)] + [slice(int(a), int(a + o)) for a, o in zip(lo, old)])
    return out, slicer


class OnnxFolds:
    """One ONNX Runtime session per fold, created lazily."""

    def __init__(self, bundle: ModelBundle, threads: int | None = None, folds: list | None = None):
        import onnxruntime as ort
        so = ort.SessionOptions()
        # Without the arena, each session releases its activation buffers after every run: with 5 folds the arena
        # otherwise keeps 5 sets of buffers and an analysis can exceed 8 GB of memory.
        so.enable_cpu_mem_arena = False
        if threads:
            so.intra_op_num_threads = threads
        files = bundle.fold_files if folds is None else [f for f in bundle.fold_files
                                                          if int(os.path.basename(f)[5:-5]) in folds]
        if not files:
            raise FileNotFoundError("no fold_k.onnx file in " + bundle.folder)
        self.sessions = [ort.InferenceSession(f, so, providers=["CPUExecutionProvider"]) for f in files]
        self.names = [os.path.basename(f) for f in files]

    def run(self, session, x):
        return session.run(None, {session.get_inputs()[0].name: x})[0]


def predict_logits(data, bundle, folds: OnnxFolds, mirroring=True, step=0.5, progress=None, exact=True):
    """data: preprocessed (c, x, y, z) float32. Returns logits averaged over folds (classes, x, y, z).

    exact=True reproduces nnU-Net's float16 accumulation of the weighted patches and of the fold average (as nnU-Net
    does on CPU and GPU), so that the segmentation matches nnU-Net voxel for voxel; exact=False accumulates in
    float32, which is slightly more precise at the image corners.
    """
    acc = np.float16 if exact else np.float32
    tile = bundle.patch_size
    padded, revert = pad_to(data, tile)
    steps = compute_steps(padded.shape[1:], tile, step)
    slicers = [tuple([slice(None)] + [slice(s, s + t) for s, t in zip(p, tile)])
               for p in itertools.product(*steps)]
    g = compute_gaussian(tile)
    g_acc = g.astype(acc)
    axes = [a + 2 for a in bundle.mirror_axes] if mirroring else []
    combos = [c for i in range(len(axes)) for c in itertools.combinations(axes, i + 1)]
    total = len(folds.sessions) * len(slicers)
    done = 0
    result = None
    for sess in folds.sessions:
        logits = None
        weight = np.zeros(padded.shape[1:], acc)
        for sl in slicers:
            x = np.ascontiguousarray(padded[sl][None], dtype=np.float32)
            p = folds.run(sess, x)
            for ax in combos:
                p = p + np.flip(folds.run(sess, np.ascontiguousarray(np.flip(x, ax))), ax)
            p = p[0] / (len(combos) + 1)
            if logits is None:
                logits = np.zeros((p.shape[0], *padded.shape[1:]), acc)
            # float32 product, added to the accumulator and rounded to its precision (torch in-place semantics)
            logits[sl] = (logits[sl].astype(np.float32) + p * g).astype(acc)
            weight[sl[1:]] = (weight[sl[1:]].astype(np.float32) + g_acc.astype(np.float32)).astype(acc)
            done += 1
            if progress:
                progress(done / total)
        logits = (logits.astype(np.float32) / weight.astype(np.float32)).astype(acc)
        result = logits if result is None else (result.astype(np.float32) + logits.astype(np.float32)).astype(acc)
    if len(folds.sessions) > 1:
        result = (result.astype(np.float32) / len(folds.sessions)).astype(acc)
    return result[revert].astype(np.float32)


# ----------------------------------------------------------------------------------------------- full case
def preprocess(images_zyx: list[np.ndarray], spacing_zyx, bundle: ModelBundle):
    """images_zyx: list of channels as SimpleITK arrays (z, y, x); spacing_zyx = reversed SimpleITK spacing."""
    plans, config = bundle.plans, bundle.config
    tf = plans["transpose_forward"]
    data = np.stack(images_zyx).astype(np.float32)
    data = data.transpose([0, *[i + 1 for i in tf]])
    spacing = [spacing_zyx[i] for i in tf]
    props = {"spacing_t": spacing, "shape_before_cropping": data.shape[1:]}
    data, seg, bbox = crop_to_nonzero(data)
    props["bbox"] = bbox
    props["shape_after_cropping"] = data.shape[1:]
    new_shape = compute_new_shape(data.shape[1:], spacing, config["spacing"])
    data = normalize(data, seg, config, plans)
    data = _resample_from_plans(data, new_shape, spacing, config["spacing"], config["resampling_fn_data_kwargs"])
    return data.astype(np.float32), props


def postprocess(logits, props, bundle: ModelBundle, return_probabilities=False):
    plans, config = bundle.plans, bundle.config
    logits = _resample_from_plans(logits.astype(np.float32), props["shape_after_cropping"], config["spacing"],
                                  props["spacing_t"], config["resampling_fn_probabilities_kwargs"])
    seg = np.argmax(logits, 0).astype(np.uint8)
    full = np.zeros(props["shape_before_cropping"], np.uint8)
    sl = tuple(slice(a, b) for a, b in props["bbox"])
    full[sl] = seg
    full = full.transpose(plans["transpose_backward"])
    if not return_probabilities:
        return full
    e = np.exp(logits - logits.max(0, keepdims=True))
    prob = (e / e.sum(0, keepdims=True))[1]
    pfull = np.zeros(props["shape_before_cropping"], np.float32)
    pfull[sl] = prob
    return full, pfull.transpose(plans["transpose_backward"])


def predict_case(images_zyx, spacing_zyx, bundle, folds, mirroring=True, progress=None, return_probabilities=False):
    if bundle.meta.get("nnunet_version") == 1:
        data, props = preprocess_v1(images_zyx, spacing_zyx, bundle)
        seg, prob = postprocess_v1(predict_probs_v1(data, bundle, folds, mirroring=mirroring, progress=progress), props, bundle)
        return (seg, prob) if return_probabilities else seg
    data, props = preprocess(images_zyx, spacing_zyx, bundle)
    logits = predict_logits(data, bundle, folds, mirroring=mirroring, progress=progress)
    return postprocess(logits, props, bundle, return_probabilities)


# =============================================================================================== nnU-Net v1
# Models trained with nnU-Net v1 (e.g. the ISLES'22 winner SEALS, part of DeepISLES). Differences with v2, reproduced
# from nnunet 1.7 (Apache 2.0): resampling *before* normalisation, with the non-zero mask resampled as a label map
# (order 1); softmax applied to each patch before mirroring and aggregation, in float32, with a float32 Gaussian map
# scaled to 1; probabilities (not logits) averaged over folds and resampled back (order 1).
def _resize_label_map_v1(seg, new_shape, order=1):
    """batchgenerators.resize_segmentation as used by nnU-Net v1 (per-label indicator, threshold 0.5)."""
    out = np.zeros(new_shape, dtype=seg.dtype)
    for c in np.unique(seg):
        m = resize((seg == c).astype(float), new_shape, order, mode="edge", clip=True, anti_aliasing=False)
        out[m >= 0.5] = c
    return out


def _resample_v1(data, new_shape, cur, new, is_seg, order, order_z, force_separate_z=None, threshold=ANISO_THRESHOLD):
    do_sep, axis = _sep_z(force_separate_z, cur, new)
    shape = np.array(data[0].shape)
    new_shape = np.array(new_shape)
    if np.all(shape == new_shape):
        return data
    if not is_seg:
        return resample(data, new_shape, cur, new, order=order, order_z=order_z, force_separate_z=force_separate_z)
    out = np.zeros((data.shape[0], *new_shape), dtype=data.dtype)
    for c in range(data.shape[0]):
        if do_sep:
            tmp = new_shape.copy()
            tmp[axis] = shape[axis]
            here = np.zeros(tmp, dtype=data.dtype)
            new_2d = np.delete(new_shape, axis)
            for s in range(shape[axis]):
                idx = [slice(None)] * 3
                idx[axis] = s
                here[tuple(idx)] = _resize_label_map_v1(data[c][tuple(idx)], new_2d, order)
            if shape[axis] != new_shape[axis]:
                rows, cols, dim = new_shape
                orows, ocols, odim = here.shape
                mr, mc, md = np.mgrid[:rows, :cols, :dim]
                coord = np.array([orows / rows * (mr + 0.5) - 0.5, ocols / cols * (mc + 0.5) - 0.5,
                                  odim / dim * (md + 0.5) - 0.5])
                if order_z == 0:
                    out[c] = map_coordinates(here, coord, order=0, mode="nearest")
                else:
                    for lab in np.unique(here):
                        out[c][np.round(map_coordinates((here == lab).astype(float), coord, order=order_z,
                                                        mode="nearest")) > 0.5] = lab
            else:
                out[c] = here
        else:
            out[c] = _resize_label_map_v1(data[c], new_shape, order)
    return out


def preprocess_v1(images_zyx, spacing_zyx, bundle):
    v1 = bundle.plans["strokecad_v1"]
    tf = v1["transpose_forward"]
    data = np.stack(images_zyx).astype(np.float32)
    data[np.isnan(data)] = 0
    data, seg, bbox = crop_to_nonzero(data)            # seg: 0 inside the non-zero region, -1 outside
    props = {"shape_before_cropping": tuple(np.array(images_zyx[0].shape)), "bbox": bbox,
             "shape_after_cropping": data.shape[1:]}
    data = data.transpose([0, *[i + 1 for i in tf]])
    seg = seg.transpose([0, *[i + 1 for i in tf]])
    spacing = np.array(spacing_zyx)[tf]
    target = np.array(v1["spacing"])
    new_shape = np.round(spacing / target * np.array(data[0].shape)).astype(int)
    data = _resample_v1(data, new_shape, spacing, target, False, 3, 0)
    seg = _resample_v1(seg, new_shape, spacing, target, True, 1, 0)
    for c in range(data.shape[0]):
        scheme, use_mask = v1["normalization_schemes"][c], v1["use_mask_for_norm"][c]
        if scheme in ("CT", "CT2"):
            raise NotImplementedError("CT normalisation (v1) is not supported")
        if scheme == "noNorm":
            continue
        if use_mask:
            m = seg[-1] >= 0
            data[c][m] = (data[c][m] - data[c][m].mean()) / (data[c][m].std() + 1e-8)
            data[c][~m] = 0
        else:
            data[c] = (data[c] - data[c].mean()) / (data[c].std() + 1e-8)
    props["spacing_zyx"] = list(spacing_zyx)
    return data.astype(np.float32), props


def _gaussian_v1(tile):
    tmp = np.zeros(tile)
    tmp[tuple(i // 2 for i in tile)] = 1
    g = gaussian_filter(tmp, [i / 8 for i in tile], 0, mode="constant", cval=0)
    g = (g / np.max(g)).astype(np.float32)
    g[g == 0] = g[g != 0].min()
    return g


def _softmax(x, axis=0):
    e = np.exp(x - x.max(axis, keepdims=True))
    return e / e.sum(axis, keepdims=True)


def predict_probs_v1(data, bundle, folds, mirroring=True, step=0.5, progress=None):
    tile = bundle.patch_size
    padded, revert = pad_to(data, tile)
    steps = compute_steps(padded.shape[1:], tile, step)
    slicers = [tuple([slice(None)] + [slice(s, s + t) for s, t in zip(p, tile)]) for p in itertools.product(*steps)]
    use_g = len(slicers) > 1
    g = _gaussian_v1(tile) if use_g else np.ones(tile, np.float32)
    axes = [a + 2 for a in bundle.mirror_axes] if mirroring else []
    combos = [()] + [c for i in range(len(axes)) for c in itertools.combinations(axes, i + 1)]
    total, done, result = len(folds.sessions) * len(slicers), 0, None
    for sess in folds.sessions:
        agg = nb = None
        for sl in slicers:
            x = np.ascontiguousarray(padded[sl][None], dtype=np.float32)
            p = None
            for ax in combos:
                xi = np.ascontiguousarray(np.flip(x, ax)) if ax else x
                pr = _softmax(folds.run(sess, xi)[0])
                pr = np.flip(pr, tuple(a - 1 for a in ax)) if ax else pr
                p = pr / len(combos) if p is None else p + pr / len(combos)
            if use_g:
                p = p * g
            if agg is None:
                agg = np.zeros((p.shape[0], *padded.shape[1:]), np.float32)
                nb = np.zeros_like(agg)
            agg[sl] += p
            nb[sl] += g
            done += 1
            if progress:
                progress(done / total)
        probs = (agg / nb)[(slice(None),) + revert[1:]]
        result = probs if result is None else result + probs
    return result / len(folds.sessions)


def postprocess_v1(probs, props, bundle):
    """As nnunet.inference.segmentation_export.save_segmentation_nifti_from_softmax (v1): transpose back, resample
    the probabilities to the cropped shape (order 1, separate z decided from the original spacing first), argmax,
    uncrop."""
    v1 = bundle.plans["strokecad_v1"]
    ex = v1.get("segmentation_export_params", {})
    tb = v1["transpose_backward"]
    probs = probs.transpose([0] + [i + 1 for i in tb])
    target = tuple(props["shape_after_cropping"])
    if np.any(np.array(probs.shape[1:]) != np.array(target)):
        orig = list(props["spacing_zyx"])                  # untransposed original spacing
        after = list(v1["spacing"])                        # as stored by nnU-Net v1 (transposed order)
        force = ex.get("force_separate_z")
        if force is None:
            if max(orig) / min(orig) > ANISO_THRESHOLD:
                ref = orig
            elif max(after) / min(after) > ANISO_THRESHOLD:
                ref = after
            else:
                ref = None
        else:
            ref = orig if force else None
        if ref is not None and len(_lowres_axis(ref)) != 1:
            ref = None
        probs = resample(probs, target, ref if ref is not None else orig, after,
                         order=ex.get("interpolation_order", 1), order_z=ex.get("interpolation_order_z", 0),
                         force_separate_z=ref is not None)
    seg = np.argmax(probs, 0).astype(np.uint8)
    full = np.zeros(props["shape_before_cropping"], np.uint8)
    pfull = np.zeros(props["shape_before_cropping"], np.float32)
    sl = tuple(slice(a, b) for a, b in props["bbox"])
    full[sl], pfull[sl] = seg, probs[1]
    return full, pfull
