# Installing the segmentation models

StrokeCAD runs every model without PyTorch: each fold is exported once to ONNX, and the preprocessing, sliding
window and reconstruction of the original method are reimplemented identically with NumPy/SciPy
(`backend/strokecad/engine/nnunet_np.py` for nnU-Net, `backend/strokecad/engine/symunetpp_np.py` for SymUNet++).

Ready-made archives are attached to the [Releases](https://github.com/fathikallel1/strokecad/releases) of this
repository. Unzip them into `models/` and restart StrokeCAD: *Administration › System* lists each model with its
engine, folds, patch size, spacing and orientation.

```
models/
  isles22_nnunet/     plans.json  dataset.json  model.json  fold_0.onnx … fold_4.onnx  validation_report.json
  isles22_symunetpp/  model.json  fold_0.onnx … fold_4.onnx  validation_report.json
  symfp/              symfp.json  symfp_trees.json  isles22_components_v4.csv
```

Every sub-folder of `models/` that holds `fold_k.onnx` files is a model offered when an analysis is started. The
default model is `isles22_nnunet` (variable `STROKECAD_DEFAULT_MODEL`). The sequences used depend on the model.

## nnU-Net v2 (ISLES-2022), default

Export on Kaggle (once):

1. Import `tools/kaggle/15_strokecad_export_onnx.ipynb` into Kaggle; Settings: Accelerator **GPU T4**, Internet **on**.
2. Add as inputs: the outputs of the nnU-Net training notebooks (`checkpoint_final.pth` and `validation/` of the 5
   folds) and the output of the symmetry-filter notebook (`symfp/components.csv`, `symfp/dec_clf_all.csv`; when
   several versions are given, the one identical to `models/symfp/isles22_components_v4.csv` is used). Images in
   nnU-Net format (`nnUNet_raw/Dataset822_ISLES22/imagesTr`) are optional: without them, the notebook downloads
   ISLES-2022 and rebuilds the 6 validation subjects as the nnU-Net export did (native DWI, ADC resampled onto it,
   FLAIR registered to it). The StrokeCAD code is taken from this repository at tag `v0.4.0`.
3. Run all (about 40 to 60 min). Download `strokecad_models.zip` and `validation_report.json`.

`model.json` holds:

- `orientation`: orientation of the ISLES training images (DICOM code, e.g. `LPS`); examinations are reoriented to it
  before inference, as for the external SOOP test, and the segmentation is put back into the original geometry;
- `mirror_axes`: axes of the test-time mirroring (as in nnU-Net);
- `folds`: for each fold, the largest ONNX/PyTorch difference measured at export and the SHA-256 of the file.

Options: **ensemble of the 5 folds with mirroring** (default, the standard nnU-Net configuration; several minutes per
examination on a CPU), or **mirroring off** (about 8 times faster, slightly different from the validated
configuration). The cross-validation predictions of the paper were made fold by fold; the 5-fold ensemble is the
recommended nnU-Net practice but was not evaluated separately on SOOP.

## SymUNet++ (ISLES-2022)

SymUNet++ (configuration A6 of the paper) is a 3D UNet++ whose encoder features are gated by their hemispheric
asymmetry, with a learned mid-sagittal alignment. Code, training notebooks and configurations:
https://github.com/fathikallel1/symunetpp (release v1.0, doi:10.5281/zenodo.25071104).

Export on Kaggle (once):

1. Import `tools/kaggle/17_strokecad_export_symunetpp.ipynb` into Kaggle; Settings: Accelerator **GPU T4**, Internet **on**.
2. Add as inputs: the code dataset `symunetpp-v0-2-1`, the output of the SymUNet++ preprocessing notebook (`pp/` and
   `isles22/`) and the outputs of the training notebooks that hold `runs/A6_symunetpp/fold<k>/best.pt`.
3. Run all. The notebook exports each fold (ONNX opset 20, input 1 × 3 × 96 × 128 × 160), checks ONNX against PyTorch,
   then compares, on test subjects of each fold, the SymUNet++ code (PyTorch) with StrokeCAD's engine run from the
   native files. Download `strokecad_symunetpp.zip`.

What the engine reproduces (`symunetpp_np.py`): LPS orientation; 1 mm isotropic resampling (B-spline); brain mask
(thresholded DWI and ADC, largest component); z-score inside the brain; left–right axis cropped or padded to 160
voxels centred on the brain, so that a flip is a hemispheric mirror; sliding window along z and y only, Gaussian
weighting, 50 % overlap; test-time flip along the two non-lateral axes (never left–right); average of the folds;
probability × brain mask, resampled to the native DWI grid; threshold 0.5; components smaller than 10 voxels removed.
`model.json` (`"engine": "symunetpp"`) holds the patch size, the left–right width, the threshold and, for each fold,
the ONNX/PyTorch difference and the SHA-256.

In the paper, SymUNet++ was less accurate than nnU-Net in-domain and much less robust on the external SOOP cohort;
use it for research and comparison. The symmetry filter was trained on the nnU-Net predictions: it is off by
default for SymUNet++, and if it is turned on, the interface and the report state that its proposals are not
validated for this model.

## SEALS (DeepISLES), without GPU

SEALS, the ISLES'22 winner and one of the three DeepISLES models (de la Rosa et al., *Nature Communications* 2025), is
an nnU-Net v1 (DWI + ADC, 1 mm isotropic, 5 folds) whose weights are public under the Apache 2.0 licence
(Zenodo, doi:10.5281/zenodo.14026715).

1. Import `tools/kaggle/16_strokecad_seals_deepisles.ipynb` into Kaggle (GPU T4 for the reference, Internet on), add
   the output of the nnU-Net export notebook as input and run all. The notebook downloads the weights (9.1 GB, MD5
   check), extracts SEALS, converts it to ONNX, compares it with nnU-Net on 2 subjects and measures the CPU time.
2. Unzip `strokecad_seals.zip` into `models/`: the folder `models/seals_deepisles/` appears as a model.

Only SEALS is included: the full DeepISLES ensemble (with NVAUTO and SWAN, majority vote) is not reproduced; according
to the DeepISLES paper, the ensemble outperforms each of its three models on the external cohort, so SEALS alone is
somewhat less accurate than DeepISLES.

## nnU-Net v1 models

`tools/convert_nnunet_v1.py` converts any binary nnU-Net v1 model (`plans.pkl`, `fold_k/*.model`). The v1 path of the
engine reproduces nnU-Net 1.7: resampling before normalisation, softmax of each patch before aggregation in float32,
probabilities averaged over the folds and resampled at order 1 (see docs/VALIDATION.md).
