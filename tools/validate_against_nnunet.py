#!/usr/bin/env python
"""Compare StrokeCAD's NumPy/ONNX inference with nnU-Net v2 (PyTorch) on the same cases.

  python tools/validate_against_nnunet.py --model <nnU-Net model folder> --bundle models/isles22_nnunet \
      --cases case1_0000.nii.gz,case1_0001.nii.gz,case1_0002.nii.gz [--cases ...] [--folds 0] [--no-mirroring]

Reports, per case, voxel agreement, Dice between the two segmentations and the maximum probability difference.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import SimpleITK as sitk
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend"))
from strokecad.engine import nnunet_np as nn  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--cases", action="append", required=True, help="comma-separated channel files of one case")
    ap.add_argument("--folds", default=None)
    ap.add_argument("--no-mirroring", action="store_true")
    ap.add_argument("--out", default=None, help="JSON report")
    a = ap.parse_args()
    folds = None if a.folds is None else [int(f) for f in a.folds.split(",")]
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
    pred = nnUNetPredictor(device=torch.device("cpu"), use_mirroring=not a.no_mirroring, perform_everything_on_device=False)
    pred.initialize_from_trained_model_folder(a.model, folds)
    bundle = nn.load_bundle(a.bundle)
    sessions = nn.OnnxFolds(bundle, folds=folds)
    rep = []
    for case in a.cases:
        files = case.split(",")
        img, props = SimpleITKIO().read_images(files)
        t = time.time()
        ref_seg, ref_prob = pred.predict_single_npy_array(img, props, None, None, True)
        t_ref = time.time() - t
        arrs = [sitk.GetArrayFromImage(sitk.ReadImage(f, sitk.sitkFloat32)) for f in files]
        spacing = list(sitk.ReadImage(files[0]).GetSpacing())[::-1]
        t = time.time()
        seg, prob = nn.predict_case(arrs, spacing, bundle, sessions, mirroring=not a.no_mirroring,
                                    return_probabilities=True)
        t_ours = time.time() - t
        ref_seg = np.asarray(ref_seg)
        agree = float((seg == ref_seg).mean())
        inter = float(((seg > 0) & (ref_seg > 0)).sum())
        s = float((seg > 0).sum() + (ref_seg > 0).sum())
        dice = 1.0 if s == 0 else 2 * inter / s
        dprob = float(np.abs(prob - ref_prob[1]).max())
        diff = seg != ref_seg
        margin = float(np.abs(ref_prob[1][diff] - 0.5).max()) if diff.any() else 0.0
        r = {"case": os.path.basename(files[0]), "shape": list(seg.shape), "voxel_agreement": agree,
             "dice_vs_nnunet": dice, "lesion_voxels_nnunet": int((ref_seg > 0).sum()), "lesion_voxels_ours": int((seg > 0).sum()),
             "differing_voxels": int((seg != ref_seg).sum()), "max_prob_diff": dprob, "max_margin_at_differing_voxels": margin, "time_nnunet_s": t_ref, "time_ours_s": t_ours}
        rep.append(r)
        print(json.dumps(r))
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
