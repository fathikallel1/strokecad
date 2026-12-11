#!/usr/bin/env python
"""Export a trained nnU-Net v2 model (all available folds) to the StrokeCAD model bundle.

Needs PyTorch + nnunetv2 (run it once, e.g. on Kaggle); StrokeCAD itself only needs ONNX Runtime.

  python tools/export_onnx.py --model <nnUNet_results>/Dataset822_ISLES22/nnUNetTrainer_50epochs__nnUNetPlans__3d_fullres \
      --out models/isles22_nnunet --orientation LPS [--fp16]

Writes plans.json, dataset.json, model.json and fold_k.onnx (input: 1 x C x patch, output: logits 1 x K x patch).
"""
import argparse
import hashlib
import json
import os
import shutil

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="nnU-Net trained model folder (contains plans.json and fold_k/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", default=None, help="comma-separated, default: all folds with the checkpoint")
    ap.add_argument("--checkpoint", default="checkpoint_final.pth")
    ap.add_argument("--orientation", default=None, help="orientation code of the training images, e.g. LPS")
    ap.add_argument("--fp16", action="store_true", help="store weights in float16 (half the size)")
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()

    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    folds = None if a.folds is None else [int(f) for f in a.folds.split(",")]
    pred = nnUNetPredictor(device=torch.device("cpu"), use_mirroring=True)
    pred.initialize_from_trained_model_folder(a.model, folds, a.checkpoint)
    folds = folds if folds is not None else nnUNetPredictor.auto_detect_available_folds(a.model, a.checkpoint)
    os.makedirs(a.out, exist_ok=True)
    for f in ("plans.json", "dataset.json"):
        shutil.copy(os.path.join(a.model, f), os.path.join(a.out, f))
    patch = tuple(pred.configuration_manager.patch_size)
    nch = len(pred.dataset_json["channel_names"])
    net = pred.network.eval()
    x = torch.randn(1, nch, *patch)
    info = []
    for f, params in zip(folds, pred.list_of_parameters):
        net.load_state_dict(params)
        path = os.path.join(a.out, f"fold_{f}.onnx")
        torch.onnx.export(net, x, path, input_names=["image"], output_names=["logits"], opset_version=a.opset,
                          dynamo=False)
        if a.fp16:
            import onnx
            from onnxconverter_common import float16
            m = float16.convert_float_to_float16(onnx.load(path), keep_io_types=True)
            onnx.save(m, path)
        with torch.no_grad():
            ref = net(x).numpy()
        import onnxruntime as ort
        out = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"image": x.numpy()})[0]
        err = float(np.abs(out - ref).max())
        info.append({"fold": f, "file": os.path.basename(path), "max_abs_diff_vs_torch": err,
                     "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest()})
        print(f"fold {f}: {path} ({os.path.getsize(path) / 1e6:.1f} Mo), écart max ONNX/PyTorch {err:.2e}")
    meta = {"name": os.path.basename(os.path.normpath(a.model)), "trainer": pred.trainer_name,
            "configuration": "3d_fullres", "patch_size": list(patch), "channels": pred.dataset_json["channel_names"],
            "mirror_axes": list(pred.allowed_mirroring_axes or ()), "orientation": a.orientation,
            "folds": info, "fp16": a.fp16}
    json.dump(meta, open(os.path.join(a.out, "model.json"), "w"), indent=1)
    print("modèle écrit dans", a.out)


if __name__ == "__main__":
    main()
