"""Full analysis of one examination: co-registration, nnU-Net segmentation (ONNX), contralateral analysis,
symmetry-based false-positive filter, measures. Writes everything needed by the viewer and the report."""
from __future__ import annotations

import json
import os
import time

import numpy as np
import SimpleITK as sitk

from . import nnunet_np as nn
from . import symunetpp_np as sym
from .models import engine_label, load_any_bundle
from ..i18n import M
from . import qc as qcm
from .symmetry import SymmetryFilter, analyse, summarise


def register_affine(fixed: sitk.Image, moving: sitk.Image):
    """Affine registration (Mattes MI, 3 levels) of moving onto fixed, as used to build the nnU-Net training data.
    Returns (resampled image, final metric value)."""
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
    return sitk.Resample(moving, fixed, tr, sitk.sitkBSpline, 0.0, sitk.sitkFloat32), float(reg.GetMetricValue())


def _coverage(ref, img):
    """Fraction of the DWI signal region where the other image has signal after resampling."""
    r, m = sitk.GetArrayFromImage(ref), sitk.GetArrayFromImage(img)
    sig = r > np.percentile(r[r > 0], 20) if (r > 0).any() else r != 0
    return float((m[sig] != 0).mean()) if sig.any() else 0.0


def coregister(dwi, adc, flair, log):
    adc_d = sitk.Resample(sitk.Cast(adc, sitk.sitkFloat32), dwi, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    cov = _coverage(dwi, adc_d)
    if cov < 0.8:
        raise ValueError(M(f"l'ADC ne recouvre que {cov:.0%} de la DWI : vérifier que les deux séries viennent du même "
                           "examen et que leurs en-têtes (origine, orientation) sont corrects",
                           f"the ADC covers only {cov:.0%} of the DWI: check that both series come from the same "
                           "examination and that their headers (origin, orientation) are correct"))
    log(M(f"ADC rééchantillonné sur la grille DWI (recouvrement {cov:.0%})", f"ADC resampled onto the DWI grid (coverage {cov:.0%})"))
    flair_d = None
    meas = {"adc": cov, "flair": None}
    if flair is not None:
        flair_d, metric = register_affine(dwi, flair)
        meas.update(flair=_coverage(dwi, flair_d), flair_metric=metric)
        log(M(f"FLAIR recalé sur la DWI (affine, information mutuelle {metric:.3f} ; recouvrement {meas['flair']:.0%})",
              f"FLAIR registered to the DWI (affine, mutual information {metric:.3f}; coverage {meas['flair']:.0%})"))
    return adc_d, flair_d, meas


def segment(dwi, adc_d, flair_d, bundle, folds, mirroring, progress, log):  # noqa: C901
    """Runs the model on its input channels (DWI, ADC, FLAIR in the order of the model) in the training orientation;
    returns (mask, probability) on the DWI grid."""
    by_role = {"DWI": dwi, "ADC": adc_d, "FLAIR": flair_d}
    roles = [r.upper() for r in bundle.channels]
    unknown = [r for r in roles if r not in by_role]
    if unknown:
        raise ValueError(M(f"canaux du modèle non reconnus : {unknown} (attendus : DWI, ADC, FLAIR)",
                           f"unrecognised model channels: {unknown} (expected: DWI, ADC, FLAIR)"))
    chans = [by_role[r] if by_role[r] is not None else adc_d * 0 for r in roles]
    log(M("canaux du modèle : " + ", ".join(roles), "model channels: " + ", ".join(roles)))
    orient = bundle.orientation
    if not orient:
        log(M("attention : orientation d'entraînement du modèle inconnue (model.json) ; images non réorientées",
              "warning: training orientation of the model unknown (model.json); images not reoriented"))
    work = [sitk.DICOMOrient(c, orient) for c in chans] if orient else chans
    arrs = [sitk.GetArrayFromImage(sitk.Cast(c, sitk.sitkFloat32)) for c in work]
    spacing = list(work[0].GetSpacing())[::-1]
    seg, prob = nn.predict_case(arrs, spacing, bundle, folds, mirroring=mirroring, progress=progress,
                                return_probabilities=True)
    out = []
    for a, pix in ((seg, sitk.sitkUInt8), (prob, sitk.sitkFloat32)):
        im = sitk.GetImageFromArray(a.astype(np.uint8 if pix == sitk.sitkUInt8 else np.float32))
        im.CopyInformation(work[0])
        out.append(sitk.Resample(im, dwi, sitk.Transform(), sitk.sitkNearestNeighbor if pix == sitk.sitkUInt8 else sitk.sitkLinear, 0.0, pix))
    log(M(f"segmentation nnU-Net : {int(seg.sum())} voxels" + ("" if flair_d is not None else " (sans FLAIR : canal FLAIR mis à zéro)"),
          f"nnU-Net segmentation: {int(seg.sum())} voxels" + ("" if flair_d is not None else " (no FLAIR: FLAIR channel set to zero)")))
    return out[0], out[1]


def run_analysis(out_dir, dwi_path, adc_path, flair_path=None, mask_path=None, model_dir=None, symfp_dir=None,
                 folds=None, mirroring=True, threads=None, progress=None):
    """Runs the whole analysis and writes out_dir/{result.json, display.npz, lesion_raw.nii.gz, probability.nii.gz}.

    mask_path: imported lesion mask (no inference). progress(fraction, message) is called along the way.
    """
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    steps = []

    def log(msg):
        """msg: bilingual message M(fr, en)."""
        steps.append({"t": round(time.time() - t0, 1), "msg": msg})
        if progress:
            progress(None, msg)

    def prog(f, msg=None):
        if progress:
            progress(f, msg)

    dwi = sitk.ReadImage(dwi_path, sitk.sitkFloat32)
    adc = sitk.ReadImage(adc_path, sitk.sitkFloat32)
    flair = sitk.ReadImage(flair_path, sitk.sitkFloat32) if flair_path else None
    prog(0.02, M("co-recalage", "co-registration"))
    adc_d, flair_d, cov = coregister(dwi, adc, flair, log)
    mask_import = None
    model_info = None
    bundle = None
    if mask_path:
        raw = sitk.ReadImage(mask_path, sitk.sitkUInt8)
        pred = sitk.Resample(raw, dwi, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        pred = sitk.Cast(pred > 0, sitk.sitkUInt8)
        n_raw = int((sitk.GetArrayFromImage(raw) > 0).sum())
        n_new = int(sitk.GetArrayFromImage(pred).sum())
        vol_raw = n_raw * float(np.prod(raw.GetSpacing())) / 1000
        vol_new = n_new * float(np.prod(dwi.GetSpacing())) / 1000
        if n_raw and (n_new == 0 or abs(vol_new - vol_raw) > 0.25 * vol_raw + 0.05):
            raise ValueError(M(f"le masque importé ({vol_raw:.2f} mL) ne se superpose pas à la DWI ({vol_new:.2f} mL après "
                               "rééchantillonnage) : vérifier son en-tête",
                               f"the imported mask ({vol_raw:.2f} mL) does not overlap the DWI ({vol_new:.2f} mL after "
                               "resampling): check its header"))
        mask_import = {"vol_raw": vol_raw, "vol_new": vol_new}
        prob = None
        source = "masque importé"
        log(M("masque de lésion importé (pas de segmentation automatique)", "imported lesion mask (no automatic segmentation)"))
    else:
        bundle = load_any_bundle(model_dir)
        sessions = nn.OnnxFolds(bundle, threads=threads, folds=folds)
        model_info = {"id": os.path.basename(os.path.normpath(model_dir)), "name": bundle.meta.get("name"),
                      "folds": sessions.names, "mirroring": mirroring, "orientation": bundle.orientation,
                      "nnunet_version": bundle.meta.get("nnunet_version", 2), "engine": engine_label(bundle), "channels": bundle.channels,
                      "source": bundle.meta.get("source", ""), "license": bundle.meta.get("license", "")}
        log(M(f"modèle {bundle.meta.get('name', '')} : {len(sessions.sessions)} fold(s), miroir TTA {'oui' if mirroring else 'non'}",
              f"model {bundle.meta.get('name', '')}: {len(sessions.sessions)} fold(s), mirroring TTA {'yes' if mirroring else 'no'}"))
        seg_prog = lambda f: prog(0.05 + 0.8 * f, M("segmentation", "segmentation"))  # noqa: E731
        if isinstance(bundle, sym.SymBundle):
            log(M("canaux du modèle : DWI, ADC, FLAIR" + ("" if flair_d is not None else " (sans FLAIR : canal FLAIR mis à zéro)"),
                  "model channels: DWI, ADC, FLAIR" + ("" if flair_d is not None else " (no FLAIR: FLAIR channel set to zero)")))
            pred, prob = sym.segment(dwi, adc, flair, bundle, sessions, mirroring=mirroring, progress=seg_prog)
            n_vox = int(sitk.GetArrayFromImage(pred).sum())
            log(M(f"segmentation SymUNet++ : {n_vox} voxels", f"SymUNet++ segmentation: {n_vox} voxels"))
        else:
            pred, prob = segment(dwi, adc_d, flair_d, bundle, sessions, mirroring, seg_prog, log)
        source = engine_label(bundle) + " (ONNX)"
        sitk.WriteImage(prob, os.path.join(out_dir, "probability.nii.gz"))
    sitk.WriteImage(pred, os.path.join(out_dir, "lesion_raw.nii.gz"))
    prog(0.87, M("analyse controlatérale et contrôle du recalage miroir", "contralateral analysis and mirror registration check"))
    comps, info, arr = analyse(pred, dwi, adc_d, flair_d)
    log(M(f"recalage miroir : métrique {info['reg_metric']:.3f} ; {len(comps)} composante(s)",
          f"mirror registration: metric {info['reg_metric']:.3f}; {len(comps)} component(s)"))
    filt = None
    if symfp_dir and comps:
        f = SymmetryFilter(symfp_dir)
        f.decide(comps)
        mid = model_info["id"] if model_info else None
        validated = mid in f.cfg.get("validated_for", ["isles22_nnunet"])
        filt = {"threshold": f.cfg["threshold"], "cap_ml": f.cfg["cap_ml"], "features": f.cfg["features"],
                "validated_for_model": validated}
        if not validated:
            log(M("attention : filtre de symétrie appris sur les prédictions du nnU-Net ISLES-2022, non validé pour ce modèle",
                  "warning: symmetry filter trained on the predictions of the ISLES-2022 nnU-Net, not validated for this model"))
        n_rem = sum(c['removed_by_filter'] for c in comps)
        log(M(f"filtre de symétrie : {n_rem} composante(s) proposée(s) au rejet", f"symmetry filter: {n_rem} component(s) proposed for rejection"))
    for c in comps:
        c["kept"] = not c.get("removed_by_filter", False)
        c["decision"] = "filtre" if not c["kept"] else "auto"
    # display volumes (RAS grid): 8-bit windows to keep the payload small
    disp = {}
    win = {}
    for k in ("dwi", "adc", "flair"):
        a = arr[k]
        if a is None:
            continue
        lo, hi = np.percentile(a[a != 0], [0.5, 99.5]) if (a != 0).any() else (0, 1)
        win[k] = (lo, hi)
        disp[k] = np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    lo, hi = win["dwi"]   # registered mirror image of the DWI, same window as the DWI (preprocessing control)
    disp["dwi_mirror"] = np.clip((arr["dwi_mirror"] - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    disp["brain"] = arr["brain"]
    ref = arr["ref"]
    np.savez_compressed(os.path.join(out_dir, "display.npz"), lab=arr["lab"], lab_mirror=arr["lab_mirror"], spacing=np.array(ref.GetSpacing()),
                        **disp)
    lab_img = sitk.GetImageFromArray(arr["lab"].astype(np.uint16))
    lab_img.CopyInformation(ref)
    sitk.WriteImage(lab_img, os.path.join(out_dir, "components_ras.nii.gz"))
    inputs = ["DWI", "ADC"] + (["FLAIR"] if flair_d is not None else [])
    if mask_path is None and "FLAIR" not in [r.upper() for r in bundle.channels]:
        inputs = [r.upper() for r in bundle.channels]
    geo = {"size": list(dwi.GetSize()), "spacing": list(dwi.GetSpacing()),
           "orientation": sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(dwi.GetDirection())}
    qc = qcm.build(geo, cov, info, model_info, inputs, filt, mask_import)
    n_att = len(qcm.warnings(qc))
    log(M("contrôle du prétraitement : " + (f"{n_att} point(s) à vérifier" if n_att else "aucun point à vérifier"),
          "preprocessing control: " + (f"{n_att} point(s) to check" if n_att else "no point to check")))
    result = {"source": source, "model": model_info, "inputs": inputs, "filter": filt, "case": info, "qc": qc,
              "coregistration": cov, "dwi_geometry": geo, "components": comps,
              "summary": summarise(comps), "steps": steps, "duration_s": round(time.time() - t0, 1),
              "shape_zyx": list(arr["lab"].shape), "spacing_xyz": list(ref.GetSpacing())}
    json.dump(result, open(os.path.join(out_dir, "result.json"), "w"), indent=1)
    prog(1.0, M("terminé", "finished"))
    return result
