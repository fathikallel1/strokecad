#!/usr/bin/env python
"""Convert a trained nnU-Net v1 model (e.g. SEALS from DeepISLES) to a StrokeCAD model bundle (ONNX, no PyTorch at
run time). Needs PyTorch + the `nnunet` (v1) package; run it once, e.g. on Kaggle.

  python tools/convert_nnunet_v1.py --model <.../3d_fullres/TaskXXX/nnUNetTrainerV2__nnUNetPlansv2.1> \
      --out models/seals --name "SEALS (DeepISLES, ISLES'22)" --orientation LPS \
      --channels DWI,ADC [--folds 0,1,2,3,4] [--checkpoint model_final_checkpoint]

--channels gives the StrokeCAD role of each input channel, in the model's order (DWI, ADC or FLAIR).
"""
import argparse
import hashlib
import json
import os

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--orientation", default=None)
    ap.add_argument("--channels", required=True, help="roles of the input channels in order, e.g. DWI,ADC")
    ap.add_argument("--folds", default=None)
    ap.add_argument("--checkpoint", default="model_final_checkpoint")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--source", default="", help="provenance (URL, DOI) written to model.json")
    ap.add_argument("--license", default="", help="licence of the weights, written to model.json")
    a = ap.parse_args()

    from nnunet.training.model_restore import load_model_and_checkpoint_files
    folds = None if a.folds is None else [int(f) for f in a.folds.split(",")]
    if folds is None:
        folds = sorted(int(d.split("_")[1]) for d in os.listdir(a.model) if d.startswith("fold_")
                       and os.path.exists(os.path.join(a.model, d, a.checkpoint + ".model")))
    trainer, params = load_model_and_checkpoint_files(a.model, folds, mixed_precision=False, checkpoint_name=a.checkpoint)
    plans = trainer.plans
    stage = trainer.stage
    ps = plans["plans_per_stage"][stage]
    roles = [c.strip().upper() for c in a.channels.split(",")]
    n_in = plans["num_modalities"]
    assert len(roles) == n_in, f"--channels donne {len(roles)} rôles pour {n_in} canaux ({plans.get('modalities')})"
    assert set(roles) <= {"DWI", "ADC", "FLAIR"}, "rôles possibles : DWI, ADC, FLAIR"
    classes = list(plans.get("all_classes", [1]))
    assert classes == [1], f"seuls les modèles binaires sont pris en charge (classes {classes})"
    assert not getattr(trainer, "regions", None), "modèles à régions non pris en charge"
    schemes = [plans["normalization_schemes"][c] for c in range(n_in)]
    use_mask = [bool(plans["use_mask_for_norm"][c]) for c in range(n_in)]
    v1 = {"transpose_forward": list(map(int, plans["transpose_forward"])),
          "transpose_backward": list(map(int, plans["transpose_backward"])),
          "spacing": [float(x) for x in ps["current_spacing"]], "patch_size": [int(x) for x in ps["patch_size"]],
          "normalization_schemes": schemes, "use_mask_for_norm": use_mask,
          "segmentation_export_params": plans.get("segmentation_export_params",
                                                  {"force_separate_z": None, "interpolation_order": 1, "interpolation_order_z": 0}),
          "stage": int(stage), "modalities": {str(k): v for k, v in plans.get("modalities", {}).items()}}
    os.makedirs(a.out, exist_ok=True)
    json.dump({"strokecad_v1": v1}, open(os.path.join(a.out, "plans.json"), "w"), indent=1)
    json.dump({"channel_names": {str(i): r for i, r in enumerate(roles)}, "labels": {"background": 0, "lesion": 1}},
              open(os.path.join(a.out, "dataset.json"), "w"), indent=1)
    net = trainer.network.eval()
    net.do_ds = False
    x = torch.randn(1, n_in, *v1["patch_size"])
    info = []
    for f, p in zip(folds, params):
        trainer.load_checkpoint_ram(p, False)
        net = trainer.network.eval()
        net.do_ds = False
        path = os.path.join(a.out, f"fold_{f}.onnx")
        torch.onnx.export(net, x, path, input_names=["image"], output_names=["logits"], opset_version=a.opset, dynamo=False)
        with torch.no_grad():
            ref = net(x).numpy()
        import onnxruntime as ort
        out = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"image": x.numpy()})[0]
        err = float(np.abs(out - ref).max())
        info.append({"fold": f, "file": os.path.basename(path), "max_abs_diff_vs_torch": err,
                     "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest()})
        print(f"fold {f}: {path} ({os.path.getsize(path) / 1e6:.1f} Mo), écart max ONNX/PyTorch {err:.2e}")
    mirror = list(trainer.data_aug_params.get("mirror_axes", (0, 1, 2)))
    meta = {"name": a.name or os.path.basename(os.path.normpath(a.model)), "nnunet_version": 1,
            "trainer": type(trainer).__name__, "configuration": "3d_fullres", "patch_size": v1["patch_size"],
            "channels": {str(i): r for i, r in enumerate(roles)}, "mirror_axes": mirror, "orientation": a.orientation,
            "folds": info, "source": a.source, "license": a.license}
    json.dump(meta, open(os.path.join(a.out, "model.json"), "w"), indent=1)
    print("modèle écrit dans", a.out, "| plans :", json.dumps(v1)[:400])


if __name__ == "__main__":
    main()
