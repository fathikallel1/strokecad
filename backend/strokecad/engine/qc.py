"""Preprocessing quality control: one entry per step, with a status and a bilingual message.

status: "ok" (indicator within the expected range), "attention" (the physician must look at the control images
before signing) or "info" (nothing to check). The thresholds are stated in the messages; the one of the mirror
registration comes from the ISLES-2022 training cases of the symmetry filter (90th percentile of the registration
metric over the 247 subjects with at least one predicted component).
"""
from __future__ import annotations

# registration metric (Mattes MI, lower is better) above which a case is worse than 90 % of ISLES-2022 cases
MIRROR_METRIC_P90 = -0.395
MIRROR_ANGLE_MAX = 20.0     # degrees (heuristic, not calibrated): the flipped image is rotated by about twice the
#                             head's tilt from the scanner axes; a large rotation means a strongly tilted head or a
#                             failed registration
ADC_COVERAGE_OK = 0.95
FLAIR_DICE_OK = 0.80
BRAIN_ML = (800.0, 2200.0)
EDGE_FRAC = 0.70
MIRROR_CONV_DEG = 3.0       # rotation difference with the registration run with 5x more iterations
MIRROR_CONV_MM = 3.0        # displacement difference at the centre of the volume


def _f(v, nd=2):
    return f"{v:.{nd}f}".replace(".", ",")


def _item(key, step_fr, step_en, status, value_fr, value_en, msg_fr="", msg_en="", **extra):
    return {"id": key, "step": {"fr": step_fr, "en": step_en}, "status": status,
            "value": {"fr": value_fr, "en": value_en}, "msg": {"fr": msg_fr, "en": msg_en}, **extra}


def build(dwi_geo, cov, case, model_info, inputs, filt, mask_import=None):
    """dwi_geo: size, spacing, orientation of the native DWI; cov: coregistration measures; case: info from analyse()."""
    q = []
    sx, sy, sz = dwi_geo["spacing"]
    nx, ny, nz = dwi_geo["size"]
    thick = sz > 6.0
    q.append(_item(
        "dwi", "Acquisition DWI", "DWI acquisition", "attention" if thick else "info",
        f"{nx}×{ny}×{nz} voxels de {_f(sx, 1)}×{_f(sy, 1)}×{_f(sz, 1)} mm, orientation {dwi_geo['orientation']}",
        f"{nx}×{ny}×{nz} voxels of {sx:.1f}×{sy:.1f}×{sz:.1f} mm, orientation {dwi_geo['orientation']}",
        "Coupes de plus de 6 mm : petites lésions possiblement manquées." if thick else "",
        "Slices thicker than 6 mm: small lesions may be missed." if thick else ""))

    c = cov["adc"]
    ok = round(c, 2) >= ADC_COVERAGE_OK     # same precision as displayed
    q.append(_item(
        "adc", "ADC → DWI", "ADC → DWI", "ok" if ok else "attention",
        f"rééchantillonnage sur la grille DWI, recouvrement {c:.0%}".replace("%", " %"),
        f"resampled onto the DWI grid, coverage {c:.0%}",
        "" if ok else f"Recouvrement inférieur à {ADC_COVERAGE_OK:.0%} : vérifier l'alignement DWI/ADC.".replace("%", " %"),
        "" if ok else f"Coverage below {ADC_COVERAGE_OK:.0%}: check the DWI/ADC alignment.", compare="adc"))

    model_needs_flair = bool(model_info) and "FLAIR" in [r.upper() for r in model_info.get("channels", [])]
    if cov.get("flair") is None:
        q.append(_item(
            "flair", "FLAIR → DWI", "FLAIR → DWI", "attention" if model_needs_flair else "info",
            "pas de FLAIR", "no FLAIR",
            "Le modèle utilise la FLAIR : canal mis à zéro, situation non évaluée." if model_needs_flair else "",
            "The model uses FLAIR: channel set to zero, a situation that was not evaluated." if model_needs_flair else ""))
    else:
        d = case.get("flair_brain_dice")
        fc = cov["flair"]
        mi = cov.get("flair_metric")
        ok = d is not None and d >= FLAIR_DICE_OK
        vfr = f"recalage affine (information mutuelle {_f(mi, 3) if mi is not None else '—'}), recouvrement {fc:.0%}".replace("%", " %")
        ven = f"affine registration (mutual information {f'{mi:.3f}' if mi is not None else '—'}), coverage {fc:.0%}"
        if d is not None:
            vfr += f", Dice des masques tête/cerveau {_f(d)}"
            ven += f", head/brain mask Dice {d:.2f}"
        if d is None:
            mfr, men = ("Dice des masques non calculable (FLAIR presque vide) : comparer DWI et FLAIR.",
                        "Mask Dice not computable (FLAIR nearly empty): compare DWI and FLAIR.")
        elif not ok:
            mfr, men = (f"Dice < {_f(FLAIR_DICE_OK)} : recalage FLAIR possiblement raté ; comparer DWI et FLAIR.",
                        f"Dice < {FLAIR_DICE_OK:.2f}: FLAIR registration may have failed; compare DWI and FLAIR.")
        else:   # the mask overlap only detects gross failures: say so
            mfr, men = ("Contrôle grossier (échec manifeste exclu) : un décalage de quelques millimètres se juge sur les images.",
                        "Coarse check (gross failure excluded): a shift of a few millimetres must be judged on the images.")
        q.append(_item("flair", "FLAIR → DWI", "FLAIR → DWI", "ok" if ok else "attention", vfr, ven, mfr, men,
                       compare="flair"))

    if model_info:
        o = model_info.get("orientation")
        q.append(_item(
            "orient", "Orientation du modèle", "Model orientation", "info" if o else "attention",
            f"examen réorienté en {o} pour l'inférence, puis remis dans sa géométrie" if o else "inconnue",
            f"exam reoriented to {o} for inference, then back to its geometry" if o else "unknown",
            "" if o else "Orientation d'entraînement absente de model.json : images non réorientées.",
            "" if o else "Training orientation missing from model.json: images not reoriented."))
    elif mask_import:
        q.append(_item(
            "mask", "Masque importé", "Imported mask", "info",
            f"{_f(mask_import['vol_raw'])} mL importés, {_f(mask_import['vol_new'])} mL sur la grille DWI",
            f"{mask_import['vol_raw']:.2f} mL imported, {mask_import['vol_new']:.2f} mL on the DWI grid"))

    b = case.get("brain_ml", 0.0)
    edge = case.get("edge_slice_frac") or [0.0, 0.0]
    bad_vol = not (BRAIN_ML[0] <= b <= BRAIN_ML[1])
    cut = [n for n, f in zip(("inférieure", "supérieure"), edge) if f > EDGE_FRAC]
    cut_en = [n for n, f in zip(("inferior", "superior"), edge) if f > EDGE_FRAC]
    msg_fr, msg_en = [], []
    if bad_vol:
        msg_fr.append(f"Volume hors de {BRAIN_ML[0]:.0f}–{BRAIN_ML[1]:.0f} mL : masque ou couverture à vérifier.")
        msg_en.append(f"Volume outside {BRAIN_ML[0]:.0f}–{BRAIN_ML[1]:.0f} mL: check the mask or the coverage.")
    if cut:
        msg_fr.append("Cerveau coupé à la limite " + " et ".join(cut) + " du volume : couverture partielle possible.")
        msg_en.append("Brain cut at the " + " and ".join(cut_en) + " edge of the volume: partial coverage possible.")
    q.append(_item(
        "brain", "Masque cérébral", "Brain mask", "attention" if (bad_vol or cut) else "ok",
        f"{b:.0f} mL", f"{b:.0f} mL", " ".join(msg_fr), " ".join(msg_en), compare="brain"))

    m = case.get("reg_metric")
    ang = case.get("mirror_angle_deg")
    bad_m = m is None or m > MIRROR_METRIC_P90
    bad_a = ang is not None and ang > MIRROR_ANGLE_MAX
    msg_fr, msg_en = [], []
    if bad_m:
        msg_fr.append("Métrique moins bonne que 90 % des cas ISLES-2022 : comparaisons controlatérales moins fiables.".replace("%", " %"))
        msg_en.append("Metric worse than 90% of ISLES-2022 cases: contralateral comparisons less reliable.")
    if bad_a:
        msg_fr.append(f"Rotation > {MIRROR_ANGLE_MAX:.0f}° : tête très inclinée ou recalage raté.")
        msg_en.append(f"Rotation > {MIRROR_ANGLE_MAX:.0f}°: strongly tilted head or failed registration.")
    dr, dt = case.get("mirror_conv_rot_deg"), case.get("mirror_conv_shift_mm")
    bad_c = dr is not None and (dr > MIRROR_CONV_DEG or dt > MIRROR_CONV_MM)
    if bad_c:
        msg_fr.append(f"Recalage non convergé : le même recalage avec 5 fois plus d'itérations diffère de {_f(dr, 1)}° et {_f(dt, 1)} mm ; "
                      "vérifier le plan médian (les mesures controlatérales utilisent le recalage de l'article).")
        msg_en.append(f"Registration not converged: the same registration with 5 times more iterations differs by {dr:.1f}° and {dt:.1f} mm; "
                      "check the mid-plane (contralateral measures use the paper's registration).")
    corr = case.get("mirror_corr")
    vfr = f"métrique {_f(m, 3) if m is not None else '—'} (seuil {_f(MIRROR_METRIC_P90, 3)})"
    ven = f"metric {f'{m:.3f}' if m is not None else '—'} (threshold {MIRROR_METRIC_P90:.3f})"
    if ang is not None:
        vfr += f", rotation {_f(ang, 1)}°"
        ven += f", rotation {ang:.1f}°"
    if corr is not None:
        vfr += f", corrélation DWI/miroir {_f(corr)}"
        ven += f", DWI/mirror correlation {corr:.2f}"
    q.append(_item("mirror", "Recalage miroir", "Mirror registration", "attention" if (bad_m or bad_a or bad_c) else "ok",
                   vfr, ven, " ".join(msg_fr), " ".join(msg_en), compare="mirror"))

    if filt is not None and not filt.get("validated_for_model", True):
        q.append(_item(
            "filter", "Filtre de symétrie", "Symmetry filter", "attention",
            "non validé pour cette source de segmentation", "not validated for this segmentation source",
            "Appris sur les prédictions du nnU-Net ISLES-2022 : propositions de rejet à vérifier une à une.",
            "Learned on the predictions of the ISLES-2022 nnU-Net: check each rejection proposal."))
    return q


def warnings(qc):
    return [it for it in (qc or []) if it["status"] == "attention"]
