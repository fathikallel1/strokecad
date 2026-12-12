# Changelog

## 0.4.1 (2026-12-12)

- Fix: ONNX Runtime sessions no longer keep a memory arena. With the 5 folds loaded together, the arenas could hold
  more than 8 GB and stop the server; the peak is now about 1.3 GB for an nnU-Net analysis, with identical masks and
  the same computing time.
- `docs/VALIDATION.md`: results of the real nnU-Net models (Kaggle notebook 15): 1 differing voxel out of 3.6 million
  for one fold, identical 5-fold ensemble, symmetry filter in 100 % agreement with the paper.
- Kaggle notebook 15 takes the StrokeCAD code from this repository (tag v0.4.0) and rebuilds the nnU-Net images from
  ISLES-2022 when they are not given as input.
- `CITATION.cff`, DOI badge and demonstration video on a real SOOP patient.
- The model archives are unchanged: use `strokecad_models.zip` and `strokecad_symunetpp.zip` from release v0.4.0.

## 0.4.0 (2026-12-11)

First public release: nnU-Net v2 and SymUNet++ engines (ONNX Runtime, CPU), choice of the number of folds, English
interface (French available), English/French PDF reports, start script and Docker.
