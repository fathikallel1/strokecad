"""Builds 16_strokecad_seals_deepisles.ipynb (Kaggle): SEALS (ISLES'22 winner, part of DeepISLES, Apache 2.0) ->
StrokeCAD ONNX bundle, validated against nnU-Net v1, with CPU timing."""
import json, os, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
EMBED = {p: open(os.path.join(ROOT, p)).read() for p in
         ['backend/strokecad/engine/nnunet_np.py', 'tools/convert_nnunet_v1.py', 'tools/validate_against_nnunet_v1.py',
          'tools/export_onnx.py', 'tools/validate_against_nnunet.py']}
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})

md("""# StrokeCAD — 16 SEALS (DeepISLES) en ONNX pour une utilisation sans GPU

SEALS, vainqueur d'ISLES'22, est l'un des trois modèles de DeepISLES (de la Rosa et al., *Nature Communications* 2025).
Poids publics : Zenodo 14026715, licence **Apache 2.0** (archive de 9,1 Go contenant SEALS, NVAUTO et FACTORIZER).

**Settings** : Accelerator **GPU T4** (uniquement pour la référence nnU-Net), Internet **on**.
**Input** : la sortie du notebook **09** (`nnUNet_raw/Dataset822_ISLES22/imagesTr`, pour 3 cas de contrôle).

Étapes : téléchargement et contrôle MD5 → extraction de SEALS → conversion ONNX (nnU-Net v1 ou v2, détecté) →
validation contre nnU-Net sur 2 sujets ISLES (un pli, miroirs) → **temps d'analyse sur CPU** avec les 5 plis →
`strokecad_seals.zip` (à décompresser dans `models/` de StrokeCAD) + `seals_report.json`.

Remarque : SEALS a été entraîné sur ISLES'22 ; les Dice calculés ici sur des sujets ISLES sont un simple contrôle de
cohérence, pas une évaluation.""")

code("""# 1. Dépendances et code StrokeCAD embarqué
import os, glob, json, shutil, subprocess, sys, hashlib, time
subprocess.run('apt-get -qq install -y p7zip-full > /dev/null 2>&1; pip install -q nnunet onnx onnxruntime SimpleITK', shell=True)
W = '/kaggle/working/strokecad'
FILES = """ + repr(EMBED) + """
for p, s in FILES.items():
    os.makedirs(os.path.join(W, os.path.dirname(p)), exist_ok=True)
    open(os.path.join(W, p), 'w').write(s)
for p in ('backend/strokecad/__init__.py', 'backend/strokecad/engine/__init__.py'):
    open(os.path.join(W, p), 'w').close()
sys.path.insert(0, W + '/backend'); sys.path.insert(0, W + '/tools')
for k in ('nnUNet_raw_data_base', 'nnUNet_preprocessed', 'RESULTS_FOLDER'):
    os.environ.setdefault(k, '/tmp/nnunet_' + k); os.makedirs(os.environ[k], exist_ok=True)
print('ok')""")

code("""# 2. Téléchargement des poids DeepISLES (9,1 Go) et contrôle d'intégrité
URL = 'https://zenodo.org/records/14026715/files/stroke_ensemble_weights.7z?download=1'
ARC = '/tmp/stroke_ensemble_weights.7z'
if not os.path.exists(ARC):
    subprocess.run(f'wget -q -c --tries=20 --timeout=60 -O {ARC} "{URL}"', shell=True, check=True)
md5 = hashlib.md5()
with open(ARC, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 24), b''):
        md5.update(chunk)
print('MD5', md5.hexdigest(), '(attendu be5b6dfcd66b55c2e6dc6db9a5880f7f)')
assert md5.hexdigest() == 'be5b6dfcd66b55c2e6dc6db9a5880f7f', 'archive corrompue : relancer la cellule'
listing = subprocess.run(f'7z l {ARC}', shell=True, capture_output=True, text=True).stdout
seals_lines = [l for l in listing.splitlines() if 'SEALS' in l]
print(len(seals_lines), 'entrées SEALS ; exemples :'); print('\\n'.join(seals_lines[:25]))""")

code("""# 3. Extraction de SEALS seulement, puis détection du format (nnU-Net v1 ou v2)
OUTW = '/tmp/deepisles_weights'
subprocess.run(f'7z x -y {ARC} -o{OUTW} "-ir!*SEALS*" > /dev/null', shell=True, check=True)
v1 = sorted({os.path.dirname(os.path.dirname(p)) for p in glob.glob(OUTW + '/**/fold_*/*.model', recursive=True)})
v2 = sorted({os.path.dirname(os.path.dirname(p)) for p in glob.glob(OUTW + '/**/fold_*/checkpoint_*.pth', recursive=True)})
print('modèles nnU-Net v1 :', v1); print('modèles nnU-Net v2 :', v2)
for root, dirs, files in os.walk(OUTW):
    depth = root[len(OUTW):].count(os.sep)
    if depth <= 6:
        print('  ' * depth + os.path.basename(root) + '/', [f for f in files if not f.endswith('.npz')][:6])
assert v1 or v2, 'aucun modèle nnU-Net trouvé dans SEALS : envoyer la sortie de cette cellule'
VERSION = 1 if v1 else 2
MODEL = (v1 or v2)[0]
ckpts = glob.glob(MODEL + '/fold_0/*.model') if VERSION == 1 else glob.glob(MODEL + '/fold_0/checkpoint_*.pth')
CKPT = os.path.basename(ckpts[0]).replace('.model', '') if VERSION == 1 else os.path.basename(ckpts[0])
print('version', VERSION, '| dossier', MODEL, '| point de contrôle', CKPT)""")

code("""# 4. Canaux d'entrée du modèle et orientation des images ISLES
import pickle, SimpleITK as sitk
from collections import Counter
if VERSION == 1:
    plans = pickle.load(open(glob.glob(MODEL + '/plans.pkl')[0], 'rb'))
    mods = plans.get('modalities'); print('modalités déclarées :', mods, '| plans_per_stage :', {k: (v['patch_size'], v['current_spacing']) for k, v in plans['plans_per_stage'].items()})
else:
    mods = json.load(open(MODEL + '/dataset.json'))['channel_names']; print('canaux déclarés :', mods)
def role(name):
    n = str(name).upper()
    return 'ADC' if 'ADC' in n else 'FLAIR' if 'FLAIR' in n else 'DWI' if any(k in n for k in ('DWI', 'TRACE', 'DIFF', 'B1000')) else None
ROLES = [role(mods[k]) for k in sorted(mods, key=lambda k: int(k))]
if None in ROLES:
    ROLES = ['DWI', 'ADC'][:len(mods)]          # SEALS : DWI puis ADC (article ISLES'22) ; à confirmer ci-dessus
    print('ATTENTION : noms de canaux non explicites, rôles supposés', ROLES)
print('rôles des canaux :', ROLES)
IMGS = os.path.dirname(glob.glob('/kaggle/input/**/nnUNet_raw/Dataset822_ISLES22/imagesTr/*_0000.nii.gz', recursive=True)[0])
LBLS = IMGS.replace('imagesTr', 'labelsTr')
def code_of(path):
    r = sitk.ImageFileReader(); r.SetFileName(path); r.ReadImageInformation()
    return sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(r.GetDirection())
orient = Counter(code_of(p) for p in sorted(glob.glob(IMGS + '/*_0000.nii.gz'))[:250])
ORIENT = orient.most_common(1)[0][0]
print('orientations ISLES :', dict(orient), '->', ORIENT)""")

code("""# 4b. nnU-Net v1 : classe d'entraînement de SEALS disponible ? (sinon, récupérée dans le code DeepISLES, Apache 2.0)
if VERSION == 1:
    import nnunet
    from nnunet.training.model_restore import recursive_find_python_class
    info = pickle.load(open(glob.glob(MODEL + '/fold_0/' + CKPT + '.model.pkl')[0], 'rb'))
    tname = info['name']
    nt = os.path.join(os.path.dirname(nnunet.__file__), 'training', 'network_training')
    found = recursive_find_python_class([nt], tname, current_module='nnunet.training.network_training')
    print("classe d'entraînement :", tname, '->', 'présente' if found else 'absente du paquet nnunet')
    if found is None:
        subprocess.run('git clone -q --depth 1 https://github.com/ezequieldlrosa/DeepIsles /tmp/DeepIsles', shell=True)
        hits = subprocess.run(f'grep -rl "class {tname}" /tmp/DeepIsles --include=*.py', shell=True, capture_output=True, text=True).stdout.split()
        print('fichiers DeepISLES définissant la classe :', hits)
        assert hits, 'classe introuvable : envoyer la sortie de cette cellule'
        shutil.copy(hits[0], os.path.join(nt, os.path.basename(hits[0])))
        print('copiée dans', nt)""")

code("""# 5. Conversion en modèle StrokeCAD (ONNX)
OUT = '/kaggle/working/models/seals_deepisles'
SRC = 'DeepISLES (de la Rosa et al., Nat Commun 2025), SEALS ; poids Zenodo 10.5281/zenodo.14026715'
if VERSION == 1:
    !python {W}/tools/convert_nnunet_v1.py --model {MODEL} --out {OUT} --channels {','.join(ROLES)} --orientation {ORIENT} --checkpoint {CKPT} --name "SEALS (DeepISLES, vainqueur ISLES'22)" --source "{SRC}" --license "Apache-2.0"
else:
    !python {W}/tools/export_onnx.py --model {MODEL} --out {OUT} --orientation {ORIENT} --checkpoint {CKPT}
    m = json.load(open(OUT + '/model.json')); m.update(name="SEALS (DeepISLES, vainqueur ISLES'22)", source=SRC, license='Apache-2.0')
    json.dump(m, open(OUT + '/model.json', 'w'), indent=1)
print(json.dumps(json.load(open(OUT + '/model.json')), indent=1)[:1200])""")

code("""# 6. Validation contre nnU-Net (GPU) : 2 sujets ISLES, pli 0, miroirs ; contrôle de cohérence vs vérité terrain
CH = {'DWI': '0000', 'ADC': '0001', 'FLAIR': '0002'}          # ordre des canaux du notebook 09
cases = sorted(os.path.basename(p)[:-12] for p in glob.glob(IMGS + '/*_0000.nii.gz'))[:2]
args = ' '.join('--cases ' + ','.join(f'{IMGS}/{c}_{CH[r]}.nii.gz' for r in ROLES) for c in cases)
script = 'validate_against_nnunet_v1.py' if VERSION == 1 else 'validate_against_nnunet.py'
extra = f'--checkpoint {CKPT}' if VERSION == 1 else ''
!python {W}/tools/{script} --model {MODEL} --bundle {OUT} --folds 0 {extra} {args} --out /kaggle/working/seals_validation.json
report = {'version': VERSION, 'roles': ROLES, 'orientation': ORIENT, 'validation_fold0': json.load(open('/kaggle/working/seals_validation.json'))}""")

code("""# 7. Temps d'analyse sur CPU (5 plis, avec et sans miroirs) et Dice de cohérence sur 3 sujets ISLES
import numpy as np
from strokecad.engine import nnunet_np as nn
bundle = nn.load_bundle(OUT)
ses = nn.OnnxFolds(bundle)
print('CPU :', os.cpu_count(), 'cœurs')
timing = []
for c in sorted(os.path.basename(p)[:-12] for p in glob.glob(IMGS + '/*_0000.nii.gz'))[2:5]:
    files = [f'{IMGS}/{c}_{CH[r]}.nii.gz' for r in ROLES]
    arrs = [sitk.GetArrayFromImage(sitk.DICOMOrient(sitk.ReadImage(f, sitk.sitkFloat32), ORIENT)) for f in files]
    sp = list(sitk.DICOMOrient(sitk.ReadImage(files[0]), ORIENT).GetSpacing())[::-1]
    gt = sitk.GetArrayFromImage(sitk.DICOMOrient(sitk.ReadImage(f'{LBLS}/{c}.nii.gz'), ORIENT)) > 0
    row = {'case': c, 'shape': list(arrs[0].shape)}
    for mir in (False, True):
        t = time.time(); seg = nn.predict_case(arrs, sp, bundle, ses, mirroring=mir); row[f'cpu_s_mirroring_{mir}'] = round(time.time() - t, 1)
        s = seg.sum() + gt.sum(); row[f'dice_gt_mirroring_{mir}'] = float(1.0 if s == 0 else 2 * (seg.astype(bool) & gt).sum() / s)
    timing.append(row); print(row)
report['cpu'] = {'cores': os.cpu_count(), 'cases': timing}""")

code("""# 8. Rapport et archive
json.dump(report, open('/kaggle/working/seals_report.json', 'w'), indent=1)
shutil.copy('/kaggle/working/seals_report.json', OUT + '/validation_report.json')
shutil.make_archive('/kaggle/working/strokecad_seals', 'zip', '/kaggle/working/models')
shutil.rmtree(W, ignore_errors=True)
v = report['validation_fold0']
print('validation :', [(r['case'], r['differing_voxels'], round(r.get('dice_vs_nnunet_v1', r.get('dice_vs_nnunet', 0)), 5)) for r in v])
print('CPU :', [(r['case'], r['cpu_s_mirroring_False'], r['cpu_s_mirroring_True']) for r in report['cpu']['cases']])
print('archive :', round(os.path.getsize('/kaggle/working/strokecad_seals.zip') / 1e6), 'Mo')""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'tools', 'kaggle', '16_strokecad_seals_deepisles.ipynb')
json.dump(nb, open(out, 'w'), indent=1, ensure_ascii=False)
print('ok', out)
