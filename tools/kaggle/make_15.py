"""Builds 15_strokecad_export_onnx.ipynb (Kaggle): export of the 5 nnU-Net folds to ONNX for StrokeCAD,
validation of StrokeCAD's inference against nnU-Net and against the saved cross-validation predictions, and
retraining of the symmetry filter with Kaggle's scikit-learn (the version used for the paper)."""
import json, os, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
EMBED = {p: open(os.path.join(ROOT, p)).read() for p in
         ['backend/strokecad/engine/nnunet_np.py', 'tools/export_onnx.py', 'tools/validate_against_nnunet.py', 'tools/train_symfp.py']}
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})

md("""# StrokeCAD — 15 Export ONNX des modèles nnU-Net et validation

**Settings** : Accelerator **GPU T4** (pour nnU-Net de référence), Internet **on**.
**Inputs** :
1. les sorties du notebook **10** qui contiennent les poids des 5 plis (`nnUNet_results/Dataset822_ISLES22/.../fold_k/checkpoint_final.pth`) et leurs prédictions `validation/` ;
2. la sortie du notebook **09** (images nnU-Net : `nnUNet_raw/Dataset822_ISLES22/imagesTr`) ;
3. la sortie du notebook **14** v4 (`symfp/components.csv` et `symfp/dec_clf_all.csv`).

Le notebook :
- exporte chaque pli en ONNX (vérification ONNX/PyTorch sur une entrée aléatoire) ;
- compare l'inférence StrokeCAD (NumPy + ONNX Runtime, sans PyTorch) à nnU-Net : (A) un pli, avec miroirs, sur 4 sujets de ses données de validation, contre nnU-Net **et** contre les prédictions de validation croisée enregistrées par le notebook 10 ; (B) l'ensemble des 5 plis sur 2 sujets ;
- réentraîne le filtre de faux positifs par symétrie (Clf-sym) avec le scikit-learn de Kaggle et vérifie qu'il reproduit les décisions SOOP de l'article.

**À télécharger** : `strokecad_models.zip` (≈ 330 Mo : `isles22_nnunet/` + `symfp/`) et `validation_report.json`. Dans StrokeCAD, décompresser dans le dossier `models/`.""")

code("""# 1. Dépendances et code StrokeCAD embarqué
import os, glob, json, shutil, subprocess, sys
subprocess.run('pip install -q onnx onnxruntime nnunetv2 SimpleITK', shell=True)
W = '/kaggle/working/strokecad'
FILES = """ + repr(EMBED) + """
for p, s in FILES.items():
    os.makedirs(os.path.join(W, os.path.dirname(p)), exist_ok=True)
    open(os.path.join(W, p), 'w').write(s)
open(os.path.join(W, 'backend/strokecad/__init__.py'), 'w').close()
open(os.path.join(W, 'backend/strokecad/engine/__init__.py'), 'w').close()
sys.path.insert(0, W + '/backend'); sys.path.insert(0, W + '/tools')
print('ok')""")

code("""# 2. Modèle nnU-Net (5 plis), orientation des images d'entraînement, données
import SimpleITK as sitk
from collections import Counter
TR = 'nnUNetTrainer_50epochs__nnUNetPlans__3d_fullres'
MODEL = '/tmp/nnunet_model/' + TR
os.makedirs(MODEL, exist_ok=True)
VAL = {}
for k in range(5):
    ck = [c for c in glob.glob(f'/kaggle/input/**/nnUNet_results/Dataset822_ISLES22/{TR}/fold_{k}/checkpoint_final.pth', recursive=True)]
    assert ck, f'poids du pli {k} introuvables : ajouter la sortie du notebook 10 qui contient ce pli'
    parent = os.path.dirname(os.path.dirname(ck[0]))
    for f in ('plans.json', 'dataset.json'):
        shutil.copy(f'{parent}/{f}', f'{MODEL}/{f}')
    os.makedirs(f'{MODEL}/fold_{k}', exist_ok=True)
    if not os.path.exists(f'{MODEL}/fold_{k}/checkpoint_final.pth'):
        os.symlink(ck[0], f'{MODEL}/fold_{k}/checkpoint_final.pth')
    VAL[k] = os.path.join(os.path.dirname(ck[0]), 'validation')
    print('pli', k, ck[0], '|', len(glob.glob(VAL[k] + '/sub-*.nii.gz')), 'prédictions de validation')
def code_of(path):
    r = sitk.ImageFileReader(); r.SetFileName(path); r.ReadImageInformation()
    return sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(r.GetDirection())
orient = Counter(code_of(p) for k in VAL for p in glob.glob(VAL[k] + '/sub-*.nii.gz'))
ORIENT = orient.most_common(1)[0][0]
print('orientations ISLES :', dict(orient), '-> modèle exporté avec orientation', ORIENT)
IMGS = os.path.dirname(glob.glob('/kaggle/input/**/nnUNet_raw/Dataset822_ISLES22/imagesTr/*_0000.nii.gz', recursive=True)[0])
print('images nnU-Net :', IMGS, len(glob.glob(IMGS + '/*_0000.nii.gz')))""")

code("""# 3. Export ONNX des 5 plis
OUT = '/kaggle/working/models/isles22_nnunet'
!python {W}/tools/export_onnx.py --model {MODEL} --out {OUT} --orientation {ORIENT}
print(json.dumps(json.load(open(OUT + '/model.json')), indent=1)[:1500])""")

code("""# 4. Validation A : un pli, miroirs activés, 4 sujets de sa validation ; référence = nnU-Net (GPU) et prédictions enregistrées
import numpy as np, time, torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
from strokecad.engine import nnunet_np as nn
bundle = nn.load_bundle(OUT)
report = {'orientation': ORIENT, 'A_single_fold': [], 'B_ensemble': []}
def dice(a, b):
    s = (a > 0).sum() + (b > 0).sum(); return 1.0 if s == 0 else 2 * ((a > 0) & (b > 0)).sum() / s
def run(case, folds):
    files = [f'{IMGS}/{case}_{c:04d}.nii.gz' for c in range(3)]
    arrs = [sitk.GetArrayFromImage(sitk.ReadImage(f, sitk.sitkFloat32)) for f in files]
    t = time.time()
    seg, prob = nn.predict_case(arrs, list(sitk.ReadImage(files[0]).GetSpacing())[::-1], bundle,
                                nn.OnnxFolds(bundle, folds=folds), mirroring=True, return_probabilities=True)
    t_ours = time.time() - t
    pred = nnUNetPredictor(device=torch.device('cuda'), use_mirroring=True)
    pred.initialize_from_trained_model_folder(MODEL, folds)
    img, props = SimpleITKIO().read_images(files)
    t = time.time(); ref, rprob = pred.predict_single_npy_array(img, props, None, None, True); t_ref = time.time() - t
    diff = seg != ref
    return seg, ref, {'case': case, 'folds': folds, 'voxels': int(seg.size), 'differing_voxels': int(diff.sum()),
            'dice_vs_nnunet': float(dice(seg, ref)), 'lesion_voxels': int((ref > 0).sum()),
            'max_margin_at_differing_voxels': float(np.abs(rprob[1][diff] - 0.5).max()) if diff.any() else 0.0,
            'time_strokecad_cpu_s': round(t_ours, 1), 'time_nnunet_gpu_s': round(t_ref, 1)}
k = 0
for case in sorted(os.path.basename(p)[:-7] for p in glob.glob(VAL[k] + '/sub-*.nii.gz'))[:4]:
    seg, ref, r = run(case, [k])
    saved = sitk.GetArrayFromImage(sitk.ReadImage(f'{VAL[k]}/{case}.nii.gz'))
    r['dice_vs_saved_cv_prediction'] = float(dice(seg, saved)); r['differing_vs_saved'] = int((seg != saved).sum())
    report['A_single_fold'].append(r); print(r)""")

code("""# 5. Validation B : ensemble des 5 plis (configuration par défaut de StrokeCAD) sur 2 sujets
for case in sorted(os.path.basename(p)[:-7] for p in glob.glob(VAL[1] + '/sub-*.nii.gz'))[:2]:
    _, _, r = run(case, [0, 1, 2, 3, 4]); report['B_ensemble'].append(r); print(r)""")

code("""# 6. Filtre de symétrie : réentraînement avec le scikit-learn de Kaggle et contrôle de reproduction de l'article
import sklearn, pandas as pd
comp = glob.glob('/kaggle/input/**/symfp/components.csv', recursive=True)[0]
dec = glob.glob('/kaggle/input/**/symfp/dec_clf_all.csv', recursive=True)[0]
!python {W}/tools/train_symfp.py --components {comp} --out /kaggle/working/models/symfp
shutil.copy(comp, '/kaggle/working/models/symfp/isles22_components_v4.csv')
from train_symfp import protected
from strokecad_trees import *  # noqa  (defined below if absent)
""".replace("from strokecad_trees import *  # noqa  (defined below if absent)\n", "") + """cfg = json.load(open('/kaggle/working/models/symfp/symfp.json'))
T = json.load(open('/kaggle/working/models/symfp/symfp_trees.json'))
def proba(X):
    raw = np.full(len(X), T['baseline'])
    for t in T['trees']:
        for i, x in enumerate(X):
            n = 0
            while not t['is_leaf'][n]:
                v = x[t['feature_idx'][n]]
                n = (t['left'][n] if t['missing_go_to_left'][n] else t['right'][n]) if np.isnan(v) else (t['left'][n] if v <= t['num_threshold'][n] else t['right'][n])
            raw[i] += t['value'][n]
    return 1 / (1 + np.exp(-raw))
c = pd.read_csv(comp); s = c[c.dataset == 'SOOP'].reset_index(drop=True)
sc = proba(s[cfg['features']].values)
rem = (sc < cfg['threshold']) & ~protected(s, sc) & (s.size_ml.values <= cfg['cap_ml'])
d = pd.read_csv(dec); m = s.assign(r=rem.astype(int)).merge(d[d.dataset == 'SOOP'], on=['dataset', 'fold', 'case_id', 'comp'])
report['symfp'] = {'sklearn': sklearn.__version__, 'soop_components': int(len(m)), 'agreement_with_paper': float((m.r == m.remove).mean()),
                   'removed_strokecad': int(m.r.sum()), 'removed_paper': int(m.remove.sum()), 'threshold': cfg['threshold'], 'cap_ml': cfg['cap_ml']}
print(report['symfp'])""")

code("""# 7. Rapport et archive
json.dump(report, open('/kaggle/working/validation_report.json', 'w'), indent=1)
shutil.copy('/kaggle/working/validation_report.json', '/kaggle/working/models/isles22_nnunet/validation_report.json')
shutil.make_archive('/kaggle/working/strokecad_models', 'zip', '/kaggle/working/models')
shutil.rmtree(W, ignore_errors=True)
A = report['A_single_fold']
print('A :', sum(r['differing_voxels'] for r in A), 'voxels différents sur', sum(r['voxels'] for r in A),
      '| Dice min vs nnU-Net', min(r['dice_vs_nnunet'] for r in A), '| Dice min vs prédictions enregistrées', min(r['dice_vs_saved_cv_prediction'] for r in A))
print('B :', [(r['case'], r['differing_voxels'], round(r['dice_vs_nnunet'], 5)) for r in report['B_ensemble']])
print('archive :', os.path.getsize('/kaggle/working/strokecad_models.zip') / 1e6, 'Mo')""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'tools', 'kaggle', '15_strokecad_export_onnx.ipynb')
json.dump(nb, open(out, 'w'), indent=1, ensure_ascii=False)
print('ok', out)
