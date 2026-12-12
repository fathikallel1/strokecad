# StrokeCAD

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25104899.svg)](https://doi.org/10.5281/zenodo.25104899)

Local web application to help analyse MRI of acute ischaemic stroke (DWI b1000, ADC, FLAIR), from patient
registration to the physician's signed validation. It brings together the work of the group (ATISP Laboratory,
ENET'Com, University of Sfax, Tunisia):

- **3D segmentation of the infarct**, run on the CPU with ONNX Runtime (no GPU, no PyTorch, no Internet):
  - **nnU-Net v2** trained on ISLES-2022 (5 folds, DWI + ADC + FLAIR), the default model;
  - **SymUNet++**, a 3D UNet++ with hemispheric-asymmetry gates and a learned mid-sagittal alignment, from the
    paper *Hemispheric-Asymmetry Gating for 3D Stroke Lesion Segmentation: A Controlled Ablation against
    nnU-Net with External Validation and an Open-Source CPU Tool* (code: [fathikallel1/symunetpp](https://github.com/fathikallel1/symunetpp));
  - optionally **SEALS**, the ISLES'22 winner and one of the three DeepISLES models (public weights, Apache 2.0).
- **Contralateral false-positive filter** ("Clf-sym"): each predicted component is compared with its mirror region
  after registering the image onto its flipped copy; components judged false are **proposed** for rejection, never
  removed without the physician seeing them.

> **Research software. Not CE-marked, not FDA-cleared, not a medical device.** Results must be checked by a
> physician and do not replace radiological interpretation. Do not use it for clinical decisions.

![workflow](docs/workflow.svg)

## What the application does

1. **Patients**: registration with a unique national ID (8 digits) and hospital ID, identity, notes.
2. **Examinations**: import as **NIfTI** or as a **DICOM archive (ZIP)**. Series are detected, diffusion volumes are
   split by b-value, and the role of each series (DWI b1000, ADC, FLAIR) is proposed and then confirmed by the user.
   If the DICOM identity differs from the patient, the import requires an explicit confirmation, recorded in the
   audit log.
3. **Analysis**: ADC and FLAIR co-registered to the DWI, segmentation with the chosen model and number of folds
   (all folds by default; fewer folds for a faster analysis, stated in the report), mirror registration,
   measurements per lesion (volume, side, slices, ADC and FLAIR relative to the mirror region), symmetry filter.
   An imported lesion mask can replace the automatic segmentation.
4. **Reading station**: DWI / ADC / FLAIR in radiological (or neurological) convention, overlay of the retained
   lesions, dashed blue contours for rejected components, **mirror region** of the selected lesion in dashed yellow,
   and the physician's decision lesion by lesion.
5. **Preprocessing control** (tab of the reading station): each step (ADC resampling, FLAIR registration, brain
   mask, mirror registration, validity of the filter) is measured and marked *compliant*, *to check* or
   *information*, with checkerboard, fade or colour-fusion images and the estimated mid-sagittal plane. Points
   *to check* must be confirmed by the physician before signing; the confirmation is recorded in the log and the report.
6. **Validation**: an analysis is a **draft** until the physician saves it; the **signed validation** (password,
   physician role) locks it. PDF report in English or French (DRAFT watermark until validated), export of the
   retained lesion mask (NIfTI, original DWI grid).
7. **Administration**: administrator / physician / technician roles, initial password to be changed, audit log,
   list of installed models.

The interface, server messages and reports are in **English (default) or French**.

## Demo

[Video, 2 min](https://github.com/fathikallel1/strokecad/releases/download/v0.4.1/StrokeCAD_demo_SOOP_sub-1672.mp4): a complete session on a real external patient (SOOP cohort, OpenNeuro ds004889, CC0, subject sub-1672, never seen by the models), from patient registration and MRI import to segmentation with nnU-Net (5 folds, 2-core CPU), the reading station, the preprocessing control, the signed validation and the PDF report. Against the expert mask: Dice 0.94 (34.7 vs 31.0 mL). This case was chosen because it is well segmented; the mean Dice of nnU-Net on the 200 SOOP subjects of the paper is 0.65–0.67.

## Install and run

Requirement: Python 3.10 or later. The web interface is already built (`frontend/dist`); Node.js is not needed.

```bash
git clone https://github.com/fathikallel1/strokecad.git
cd strokecad
./start.sh            # macOS / Linux
start.bat             # Windows (double-click)
```

The first run installs the dependencies in `.venv`, then opens http://127.0.0.1:8770.
Initial login: `admin` / `admin` (change required at first login). Create physician and technician accounts in
*Administration*.

### Docker

```bash
docker compose up --build
```

### Segmentation models

The model weights are not in the Git repository (GitHub limits files to 100 MB). Download them from the
[Releases](https://github.com/fathikallel1/strokecad/releases) page and unzip them into `models/`:

| Archive | Folder | Model |
|---|---|---|
| `strokecad_models.zip` | `models/isles22_nnunet/`, `models/symfp/` | nnU-Net v2, 5 folds (default) and symmetry filter |
| `strokecad_symunetpp.zip` | `models/isles22_symunetpp/` | SymUNet++ (A6), 5 folds |

Several models can be installed side by side and chosen for each analysis. Without any model, only an imported
mask can be analysed. If an archive is not yet attached to a release, or to rebuild it from the trained weights, use
the Kaggle notebooks described in [docs/MODELS.md](docs/MODELS.md).

In the paper, nnU-Net was more accurate than SymUNet++ on ISLES-2022 (Dice 0.768 vs 0.749) and much more robust on
the external SOOP cohort (0.65–0.67 vs 0.50–0.55). nnU-Net is therefore the default; SymUNet++ is provided for
research and comparison.

### Data and settings

Data (SQLite database, images, analyses, reports) are stored in `~/StrokeCAD`; change with `STROKECAD_DATA`.
Everything stays on the computer: nothing is sent over the network.

| Variable | Default | Meaning |
|---|---|---|
| `STROKECAD_DATA` | `~/StrokeCAD` | data folder |
| `STROKECAD_MODELS` | `models/` | folder holding the model sub-folders |
| `STROKECAD_DEFAULT_MODEL` | `isles22_nnunet` | model proposed by default |
| `STROKECAD_SYMFP` | `models/symfp` | symmetry filter |
| `STROKECAD_INSTITUTION` | — | header of the reports |
| `STROKECAD_THREADS` | all cores | CPU threads for inference |
| `STROKECAD_DB` | SQLite | SQLAlchemy URL (e.g. PostgreSQL) |
| `STROKECAD_ADMIN_PASSWORD` | `admin` | initial password of `admin` |

### Demonstration without patient data

```bash
python tools/make_phantom.py --out /tmp/phantom      # synthetic DWI / ADC / FLAIR / mask (not a real patient)
python tools/demo_seed.py                            # fictitious demonstration patient (server running)
```

## Development

```bash
pip install -r requirements-dev.txt
cd backend && PYTHONPATH=. pytest -q      # end-to-end tests on a synthetic phantom
cd frontend && npm install && npm run dev # interface in development mode (proxy to :8770)
cd frontend && npm run build              # rebuild frontend/dist
```

Structure: `backend/strokecad/engine` (nnU-Net and SymUNet++ inference with NumPy/ONNX, contralateral analysis,
preprocessing control, pipeline), `backend/strokecad/app.py` (API), `backend/strokecad/report.py` (PDF),
`frontend/` (React), `tools/` (ONNX export, validation, filter training, phantom, Kaggle notebooks), `docs/`.

Technical validation: [docs/VALIDATION.md](docs/VALIDATION.md).

## Citation

If you use StrokeCAD, please cite the software (see also `CITATION.cff`):

> F. Kallel. *StrokeCAD: local web application for acute ischaemic stroke MRI segmentation and validation*, v0.4.0,
> 2026. doi:10.5281/zenodo.25104899.

If you use SymUNet++, please cite:

> F. Kallel. *Hemispheric-Asymmetry Gating for 3D Stroke Lesion Segmentation: A Controlled Ablation against
> nnU-Net with External Validation and an Open-Source CPU Tool.* Submitted, 2026. Code: doi:10.5281/zenodo.25126222.

nnU-Net: Isensee et al., *Nature Methods* 18, 203–211 (2021). ISLES-2022: Hernandez Petzsche et al., *Scientific
Data* 9, 762 (2022). DeepISLES/SEALS: de la Rosa et al., *Nature Communications* 16, 7357 (2025).

## Licence

MIT (see `LICENSE`). Parts of `backend/strokecad/engine/nnunet_np.py` are adapted from nnU-Net, acvl_utils and
batchgenerators (Apache 2.0); their copyright notices apply to those parts. Model weights keep the licence of their
source (SEALS: Apache 2.0).
