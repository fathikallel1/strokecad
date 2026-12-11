#!/usr/bin/env python
"""Compare StrokeCAD's NumPy/ONNX inference of an nnU-Net v1 model with nnU-Net v1 (PyTorch) on the same cases.

  python tools/validate_against_nnunet_v1.py --model <v1 model folder> --bundle models/seals \
      --cases dwi.nii.gz,adc.nii.gz [--cases ...] [--folds 0] [--no-mirroring] [--out report.json]
"""
import argparse, json, os, sys, tempfile, time
import numpy as np, SimpleITK as sitk, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend"))
from strokecad.engine import nnunet_np as nn  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--bundle", required=True)
    ap.add_argument("--cases", action="append", required=True); ap.add_argument("--folds", default=None)
    ap.add_argument("--no-mirroring", action="store_true"); ap.add_argument("--out", default=None)
    ap.add_argument("--checkpoint", default="model_final_checkpoint")
    a = ap.parse_args()
    from nnunet.training.model_restore import load_model_and_checkpoint_files
    from nnunet.inference.segmentation_export import save_segmentation_nifti_from_softmax
    folds = None if a.folds is None else [int(f) for f in a.folds.split(",")]
    trainer, params = load_model_and_checkpoint_files(a.model, folds, mixed_precision=False, checkpoint_name=a.checkpoint)
    bundle = nn.load_bundle(a.bundle)
    sess = nn.OnnxFolds(bundle, folds=folds)
    mirror = not a.no_mirroring
    rep = []
    for case in a.cases:
        files = case.split(",")
        t = time.time()
        d, _, props = trainer.preprocess_patient(files)
        sm = None
        for p in params:
            trainer.load_checkpoint_ram(p, False)
            out = trainer.predict_preprocessed_data_return_seg_and_softmax(
                d, do_mirroring=mirror, mirror_axes=trainer.data_aug_params["mirror_axes"], use_sliding_window=True,
                step_size=0.5, use_gaussian=True, all_in_gpu=False, mixed_precision=False)[1]
            sm = out if sm is None else sm + out
        sm /= len(params)
        tb = trainer.plans.get("transpose_backward")
        sm = sm.transpose([0] + [i + 1 for i in tb])
        tmp = os.path.join(tempfile.mkdtemp(), "ref.nii.gz")
        npz = tmp[:-7] + "_sm.npz"
        save_segmentation_nifti_from_softmax(sm, tmp, props, 1, None, None, None, npz, None, None, 0)
        ref_prob = np.load(npz)["softmax"].astype(np.float32)[1]          # resampled, inside the crop bbox (float16)
        ref = sitk.GetArrayFromImage(sitk.ReadImage(tmp))
        t_ref = time.time() - t
        arrs = [sitk.GetArrayFromImage(sitk.ReadImage(f, sitk.sitkFloat32)) for f in files]
        sp = list(sitk.ReadImage(files[0]).GetSpacing())[::-1]
        ours_d, _ = nn.preprocess_v1(arrs, sp, bundle)
        t = time.time()
        seg, prob = nn.predict_case(arrs, sp, bundle, sess, mirroring=mirror, return_probabilities=True)
        t_ours = time.time() - t
        bb = tuple(slice(a, b) for a, b in props["crop_bbox"])
        dprob = float(np.abs(prob[bb] - ref_prob).max())
        diff = seg != ref
        margin = float(np.abs(prob[diff] - 0.5).max()) if diff.any() else 0.0
        s = (seg > 0).sum() + (ref > 0).sum()
        r = {"case": os.path.basename(files[0]), "shape": list(seg.shape),
             "preprocessing_max_abs_diff": float(np.abs(ours_d - d).max()) if ours_d.shape == d.shape else f"shapes {ours_d.shape} vs {d.shape}",
             "differing_voxels": int(diff.sum()), "max_prob_diff_vs_ref_float16": dprob, "max_margin_at_differing_voxels": margin, "voxels": int(seg.size), "lesion_voxels_ref": int((ref > 0).sum()),
             "dice_vs_nnunet_v1": float(1.0 if s == 0 else 2 * ((seg > 0) & (ref > 0)).sum() / s),
             "time_nnunet_s": round(t_ref, 1), "time_strokecad_s": round(t_ours, 1)}
        rep.append(r); print(json.dumps(r))
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
