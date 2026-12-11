#!/usr/bin/env python
"""Train the symmetry-based false-positive filter (configuration "Clf-sym" of the companion paper).

Input: component table of notebook 14 v4 (ISLES-2022, nnU-Net 5-fold predictions, 1817 components).
The classifier, its threshold and the size cap are learned on all ISLES subjects, exactly as for the external
SOOP evaluation of the paper: histogram gradient boosting, threshold = the highest score threshold removing at most
2% of the TP components among eligible ones on out-of-fold scores (GroupKFold by subject), eligible = smaller
than the 95th percentile of FP volume and not protected (largest component and highest-score component of each
prediction).

  python tools/train_symfp.py --components models/symfp/isles22_components_v4.csv --out models/symfp
"""
import argparse, json, os, hashlib
import numpy as np, pandas as pd, sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

FEATS = ['size_ml', 'z_rel', 'dist_edge_mm', 'dwi_z', 'adc_r', 'dwi_z_mirror', 'adc_r_mirror', 'dwi_asym', 'adc_asym',
         'dwi_ratio', 'mirror_pred_frac', 'corr_mirror']
HGB = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=10, random_state=0)


def protected(d, s):
    t = pd.DataFrame({'k1': d.fold.values, 'k2': d.case_id.values, 's': s, 'z': d.size_ml.values})
    top = t.groupby(['k1', 'k2']).s.transform('max').values == s
    big = t.groupby(['k1', 'k2']).z.rank(method='first', ascending=False).eq(1).values
    return top | big


def export_trees(model):
    """Version-independent dump of a binary HistGradientBoostingClassifier (evaluated by strokecad.engine.symmetry)."""
    trees = []
    for it in model._predictors:
        n = it[0].nodes
        trees.append({k: n[k].tolist() for k in ("value", "feature_idx", "num_threshold", "missing_go_to_left",
                                                 "left", "right", "is_leaf")})
        assert not n["is_categorical"].any()
    return {"baseline": float(np.ravel(model._baseline_prediction)[0]), "trees": trees}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--components', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--budget', type=float, default=0.02); a = ap.parse_args()
    c = pd.read_csv(a.components); isl = c[c.dataset == 'ISLES'].reset_index(drop=True)
    X, y, g = isl[FEATS].values, isl.tp.values, isl.case_id.values
    oof = np.zeros(len(isl))
    for tr, te in GroupKFold(5).split(X, y, g):
        oof[te] = HistGradientBoostingClassifier(**HGB).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    model = HistGradientBoostingClassifier(**HGB).fit(X, y)
    cap = float(np.quantile(isl.size_ml[isl.tp == 0], 0.95))
    elig = ~protected(isl, oof) & (isl.size_ml.values <= cap)
    sv = np.sort(oof[(y == 1) & elig]); k = int(np.floor(a.budget * (y == 1).sum()))
    thr = float(sv[k]) if k < len(sv) else float('inf')
    rem = (oof < thr) & elig
    os.makedirs(a.out, exist_ok=True)
    json.dump(export_trees(model), open(os.path.join(a.out, 'symfp_trees.json'), 'w'))
    cfg = {'features': FEATS, 'threshold': thr, 'cap_ml': cap, 'budget': a.budget, 'sklearn_version': sklearn.__version__,
           'training': {'source': os.path.basename(a.components), 'sha256': hashlib.sha256(open(a.components, 'rb').read()).hexdigest(),
                        'subjects': int(isl.case_id.nunique()), 'components': int(len(isl)), 'tp': int(y.sum()), 'fp': int((y == 0).sum())},
           'oof_on_isles': {'removed': int(rem.sum()), 'removed_fp': int((rem & (y == 0)).sum()), 'removed_tp': int((rem & (y == 1)).sum())},
           'validated_for': ['isles22_nnunet'],
           'reference': 'Kallel F., Contralateral comparison for rejecting false-positive lesions in nnU-Net stroke segmentation (Clf-sym)'}
    json.dump(cfg, open(os.path.join(a.out, 'symfp.json'), 'w'), indent=1)
    print(json.dumps(cfg, indent=1))


if __name__ == '__main__':
    main()
