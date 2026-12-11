"""Builds 17_strokecad_export_symunetpp.ipynb (Kaggle): export of the SymUNet++ folds (A6, or another configuration)
to ONNX for StrokeCAD, and end-to-end validation of StrokeCAD's SymUNet++ engine (NumPy + ONNX Runtime) against
the SymUNet++ code (PyTorch) on test subjects of each fold."""
import json, os, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
ENGINE = open(os.path.join(ROOT, 'backend/strokecad/engine/symunetpp_np.py')).read()
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})

md("""# StrokeCAD — 17 ONNX export of the SymUNet++ models and validation

**Settings**: Accelerator **GPU T4** (or CPU, slower), Internet **on**.
**Inputs**:
1. the code dataset **`symunetpp-v0-2-1`** (or the GitHub release v1.0 of https://github.com/fathikallel1/symunetpp);
2. the output of notebook **01** (`pp/` and the native ISLES-2022 files `isles22/`);
3. the outputs of the training notebooks that hold `runs/<CONFIG>/fold<k>/best.pt` for the folds to export
   (by default `A6_symunetpp`, folds 0 to 4).

The notebook:
- exports each fold to ONNX (opset 20, fixed input 1 × 3 × 96 × 128 × 160) and checks ONNX against PyTorch on a real patch;
- runs, on `N_CASES` test subjects of each fold, the SymUNet++ code (PyTorch, `scripts/infer.py` logic) and StrokeCAD's
  engine (NumPy + ONNX Runtime, from the native files) and compares their probabilities and masks;
- writes `strokecad_symunetpp.zip` (`isles22_symunetpp/`: `model.json`, `fold_k.onnx`, `validation_report.json`).

**Download** `strokecad_symunetpp.zip` and unzip it into StrokeCAD's `models/` folder.""")

code("""# 1. Settings
CONFIG = 'A6_symunetpp'      # A1_unetpp, A5_gate or A6_symunetpp
FOLDS = [0, 1, 2, 3, 4]
N_CASES = 3                  # test subjects per fold for the end-to-end check
MODEL_ID = 'isles22_symunetpp' if CONFIG == 'A6_symunetpp' else 'isles22_' + CONFIG.lower()""")

code("""# 2. Code: SymUNet++ (PyTorch) and StrokeCAD's SymUNet++ engine (embedded)
import os, glob, json, shutil, subprocess, sys, hashlib, time
subprocess.run('pip install -q onnx onnxruntime SimpleITK pyyaml', shell=True)
hits = glob.glob('/kaggle/input/**/symunetpp/models/networks.py', recursive=True)
assert hits, 'SymUNet++ code not found: add the symunetpp-v0-2-1 dataset as input'
CODE = os.path.dirname(os.path.dirname(os.path.dirname(hits[0])))
sys.path.insert(0, CODE)
W = '/kaggle/working/strokecad_engine'
os.makedirs(W, exist_ok=True)
open(os.path.join(W, 'symunetpp_np.py'), 'w').write(""" + repr(ENGINE) + """)
sys.path.insert(0, W)
import numpy as np, torch, SimpleITK as sitk, onnxruntime as ort
from symunetpp.models import build_model
from symunetpp import data as sd
from symunetpp.engine import predict_volume, postprocess as sp_post
import symunetpp_np as sym
meta = glob.glob('/kaggle/input/**/pp/meta.json', recursive=True)
PP = os.path.dirname(meta[0]); ISLES = os.path.join(os.path.dirname(PP), 'isles22')
print('code:', CODE, '| pp:', PP, '| ISLES:', ISLES, '| torch', torch.__version__, '| onnxruntime', ort.__version__)""")

code("""# 3. Checkpoints: one best.pt per fold (the 50-epoch run is preferred when several are found)
cands = {}
for p in glob.glob(f'/kaggle/input/**/runs/{CONFIG}/fold*/best.pt', recursive=True):
    k = int(p.split('/fold')[-1].split('/')[0])
    ck = torch.load(p, map_location='cpu', weights_only=False)
    cands.setdefault(k, []).append((p, ck.get('epoch'), ck['cfg']['train'].get('epochs')))
CKPT = {}
for k in FOLDS:
    c = sorted(cands.get(k, []), key=lambda t: (t[2] != 50, -(t[1] or 0)))
    assert c, f'no best.pt for fold {k}: add the output that holds runs/{CONFIG}/fold{k}/'
    CKPT[k] = c[0][0]
    print(f'fold {k}:', c[0], '' if len(c) == 1 else f'(also: {[x[0] for x in c[1:]]})')""")

code("""# 4. Export to ONNX and ONNX/PyTorch check on a real patch
OUT = f'/kaggle/working/models/{MODEL_ID}'
os.makedirs(OUT, exist_ok=True)
splits = json.load(open(os.path.join(PP, 'splits_5fold.json')))

class Logits(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, x):
        return self.m(x)['logits']

report = {'config': CONFIG, 'folds': {}, 'end_to_end': []}
models = {}
for k in FOLDS:
    ck = torch.load(CKPT[k], map_location='cpu', weights_only=False)
    cfg = ck['cfg']
    m = build_model(cfg).eval(); m.load_state_dict(ck['model']); models[k] = (m, cfg)
    pz, py = cfg['data']['patch']
    c = sd.load_case(PP, splits[f'fold{k}']['test'][0])
    img = c['image'].astype(np.float32)
    x = torch.from_numpy(np.ascontiguousarray(img[None, :, :pz, :py, :]))
    f = os.path.join(OUT, f'fold_{k}.onnx')
    torch.onnx.export(Logits(m).eval(), (x,), f, input_names=['x'], output_names=['logits'], opset_version=20, dynamo=False)
    with torch.no_grad():
        ref = Logits(m)(x).numpy()
    out = ort.InferenceSession(f, providers=['CPUExecutionProvider']).run(None, {'x': x.numpy()})[0]
    diff = float(np.abs(out - ref).max())
    report['folds'][f'fold_{k}.onnx'] = {'checkpoint': CKPT[k], 'epoch': ck.get('epoch'), 'max_abs_logit_diff': diff,
                                       'sha256': hashlib.sha256(open(f, 'rb').read()).hexdigest()}
    print(f'fold {k}: max |ONNX - PyTorch| = {diff:.2e}, {os.path.getsize(f) / 1e6:.0f} MB')
LR = int(img.shape[-1])
json.dump({'engine': 'symunetpp', 'name': f'SymUNet++ ({CONFIG}) ISLES-2022, {len(FOLDS)} fold(s)',
           'channels': ['DWI', 'ADC', 'FLAIR'], 'patch': [pz, py], 'lr_width': LR, 'spacing': 1.0,
           'thr': cfg.get('post', {}).get('thr', 0.5), 'min_voxels': cfg.get('post', {}).get('min_voxels', 10),
           'opset': 20, 'config': CONFIG, 'folds': report['folds'],
           'source': 'F. Kallel, SymUNet++ (https://github.com/fathikallel1/symunetpp, release v1.0, doi:10.5281/zenodo.25071104)',
           'license': 'MIT'}, open(os.path.join(OUT, 'model.json'), 'w'), indent=1)""")

code("""# 5. End-to-end check on test subjects: SymUNet++ code (PyTorch) vs StrokeCAD engine (NumPy + ONNX), from the native files
class OneFold:
    def __init__(self, f):
        self.sessions = [ort.InferenceSession(f, providers=['CPUExecutionProvider'])]
    def run(self, s, x):
        return s.run(None, {s.get_inputs()[0].name: x})[0]

cases = {c.case_id: c for c in sd.discover_isles22(ISLES)}
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
bundle = sym.load_bundle(OUT)
for k in FOLDS:
    m, cfg = models[k]; m.to(dev)
    for cid in splits[f'fold{k}']['test'][:N_CASES]:
        t0 = time.time()
        c = sd.load_case(PP, cid)
        prob = predict_volume(m, c['image'], tuple(cfg['data']['patch']), overlap=0.5, device=dev, amp=False)
        ref_p = sitk.GetArrayFromImage(sd.to_native(prob * c['brain'], c['geom'], sitk.sitkLinear, roots=[ISLES]))
        ref_m = sp_post(ref_p, None, thr=0.5, min_voxels=10)
        cs = cases[cid]
        dwi = sitk.ReadImage(cs.dwi, sitk.sitkFloat32); adc = sitk.ReadImage(cs.adc, sitk.sitkFloat32)
        fl = sitk.ReadImage(cs.flair, sitk.sitkFloat32) if cs.flair else None
        mk, pr = sym.segment(dwi, adc, fl, bundle, OneFold(os.path.join(OUT, f'fold_{k}.onnx')), mirroring=True)
        my_p, my_m = sitk.GetArrayFromImage(pr), sitk.GetArrayFromImage(mk)
        inter = int((my_m & ref_m).sum()); tot = int(my_m.sum() + ref_m.sum()); dice = 2 * inter / tot if tot else 1.0  # both empty: full agreement
        r = {'fold': k, 'case': cid, 'max_abs_prob_diff': float(np.abs(my_p - ref_p).max()),
             'voxels_strokecad': int(my_m.sum()), 'voxels_symunetpp': int(ref_m.sum()),
             'differing_voxels': int((my_m != ref_m).sum()), 'dice_agreement': dice}
        report['end_to_end'].append(r)
        print(r, f'{time.time() - t0:.0f}s')
    m.cpu()""")

code("""# 6. Report and archive
json.dump(report, open(os.path.join(OUT, 'validation_report.json'), 'w'), indent=1)
shutil.copy(os.path.join(OUT, 'validation_report.json'), '/kaggle/working/validation_report.json')
shutil.make_archive('/kaggle/working/strokecad_symunetpp', 'zip', '/kaggle/working/models')
shutil.rmtree(W, ignore_errors=True)
E = report['end_to_end']
print('max |ONNX - PyTorch| over folds:', max(v['max_abs_logit_diff'] for v in report['folds'].values()))
print('end to end: min Dice agreement', min(r['dice_agreement'] for r in E), '| differing voxels', sum(r['differing_voxels'] for r in E))
print('archive:', os.path.getsize('/kaggle/working/strokecad_symunetpp.zip') / 1e6, 'MB')""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'tools', 'kaggle', '17_strokecad_export_symunetpp.ipynb')
json.dump(nb, open(out, 'w'), indent=1, ensure_ascii=False)
print('ok', out)
