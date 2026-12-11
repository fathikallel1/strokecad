"""DICOM import: finds the series of an examination (folder or ZIP), separates diffusion volumes by b-value,
guesses the role of each series (DWI b1000/trace, ADC, FLAIR) and converts the chosen ones to NIfTI."""
from __future__ import annotations

import os
import re
import zipfile
from collections import defaultdict

import SimpleITK as sitk

from .i18n import M

TAGS = {"desc": "0008|103e", "image_type": "0008|0008", "modality": "0008|0060", "manufacturer": "0008|0070",
        "model": "0008|1090", "field": "0018|0087", "study_date": "0008|0020", "patient_name": "0010|0010",
        "patient_id": "0010|0020", "birth": "0010|0030", "sex": "0010|0040", "protocol": "0018|1030",
        "series_number": "0020|0011"}
BVAL_TAGS = ["0018|9087", "0019|100c", "0043|1039", "2001|1003"]   # standard, Siemens, GE, Philips
DIR_TAGS = ["0018|9089", "0019|100e"]                              # diffusion gradient direction (standard, Siemens)


MAX_UNZIPPED = 6 * 1024 ** 3


def safe_extract(zip_path, dest):
    with zipfile.ZipFile(zip_path) as z:
        if sum(m.file_size for m in z.infolist()) > MAX_UNZIPPED:
            raise ValueError(M("archive trop volumineuse une fois décompressée", "archive too large once decompressed"))
        for m in z.infolist():
            target = os.path.realpath(os.path.join(dest, m.filename))
            if not target.startswith(os.path.realpath(dest) + os.sep) and target != os.path.realpath(dest):
                raise ValueError(M("archive ZIP invalide (chemin hors du dossier)", "invalid ZIP archive (path outside the folder)"))
        z.extractall(dest)


def _read_tags(path):
    r = sitk.ImageFileReader()
    r.SetFileName(path)
    r.LoadPrivateTagsOn()
    r.ReadImageInformation()
    out = {k: r.GetMetaData(t).strip() if r.HasMetaDataKey(t) else "" for k, t in TAGS.items()}
    b = None
    for t in BVAL_TAGS:
        if r.HasMetaDataKey(t):
            m = re.search(r"\d+(\.\d+)?", r.GetMetaData(t))
            if m:
                b = float(m.group())
                if b > 1e5:   # GE stores b + 1e9
                    b = b % 1e5
                break
    out["b"] = b
    g = None
    for t in DIR_TAGS:
        if r.HasMetaDataKey(t):
            v = re.findall(r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?", r.GetMetaData(t))
            if len(v) >= 3:
                g = tuple(round(float(x), 3) for x in v[:3])
                break
    out["gradient"] = g
    out["position"] = r.GetMetaData("0020|0032").strip() if r.HasMetaDataKey("0020|0032") else ""
    out["frames"] = int(r.GetMetaData("0028|0008").strip() or 1) if r.HasMetaDataKey("0028|0008") else 1
    return out


def guess_role(info):
    txt = f"{info['desc']} {info['protocol']} {info['image_type']}".upper()
    if "ADC" in txt or "APPARENT" in txt:
        return "adc"
    if "FLAIR" in txt or "DARK" in txt and "FLUID" in txt:
        return "flair"
    if any(k in txt for k in ("DWI", "DIFF", "TRACE", "EP2D", "B1000", "EPI")):
        b = info.get("b")
        return "dwi" if (b if b is not None else 1000) >= 500 else "b0"
    return None


def scan(folder):
    """Returns a list of volumes: dict(uid, files, role, info, b, n_slices). Diffusion series are split by b-value."""
    vols = []
    reader = sitk.ImageSeriesReader()
    dirs = {root for root, _, files in os.walk(folder) if files}
    for d in sorted(dirs):
        for uid in reader.GetGDCMSeriesIDs(d) or []:
            files = list(reader.GetGDCMSeriesFileNames(d, uid))
            if not files:
                continue
            groups = defaultdict(list)
            first, pos = None, defaultdict(list)
            for f in files:
                try:
                    t = _read_tags(f)
                except RuntimeError:
                    continue
                first = first or t
                key = (t["b"], t["gradient"])     # one volume per b-value AND diffusion direction
                groups[key].append(f)
                pos[key].append(t["position"])
            if first is None:
                continue
            for (b, g), fl in groups.items():
                info = dict(first, b=b, gradient=g)
                tag = "" if len(groups) == 1 else f":{b}:{g}"
                v = {"uid": uid + tag, "files": fl, "info": info, "b": b, "n_slices": len(fl), "role": guess_role(info)}
                v["problem"] = check_geometry(fl, pos[(b, g)], first.get("frames", 1))
                if v["problem"]:
                    v["role"] = None
                vols.append(v)
    # if several DWI candidates: keep the role on the highest b-value (b1000 trace), others become "b0/autre"
    dwis = [v for v in vols if v["role"] == "dwi"]
    if len(dwis) > 1:
        best = max(dwis, key=lambda v: ((v["b"] or 0), "TRACE" in v["info"]["image_type"].upper(), v["n_slices"]))
        for v in dwis:
            if v is not best:
                v["role"] = None
    for r in ("adc", "flair"):
        cands = [v for v in vols if v["role"] == r]
        for v in cands[1:]:
            v["role"] = None
    return vols


def check_geometry(files, positions, frames):
    """Returns a reason if the files do not form one regular 3D volume (else None)."""
    if len(files) == 1 and frames > 1:
        return None                     # enhanced multi-frame file, read as a whole
    if len(files) < 3:
        return M("moins de 3 coupes", "fewer than 3 slices")
    if any(not p for p in positions):
        return M("position des coupes absente", "slice position missing")
    pts = [tuple(float(x) for x in p.split("\\")) for p in positions]
    if len(set(pts)) != len(pts):
        return M("positions de coupe dupliquées (plusieurs volumes mélangés : directions, valeurs de b ou répétitions)",
                 "duplicated slice positions (several volumes mixed: directions, b-values or repetitions)")
    import numpy as _np
    P = _np.array(pts)
    d = _np.linalg.norm(P - P[0], axis=1)
    d = _np.sort(d)
    steps = _np.diff(d)
    if steps.min() <= 0 or steps.max() - steps.min() > 0.05 * max(steps.mean(), 1e-6):
        return M("espacement des coupes irrégulier", "irregular slice spacing")
    return None


def identity_mismatch(meta, patient):
    """Differences between the DICOM identity and the selected patient (empty fields are ignored)."""
    import unicodedata

    def norm(x):
        x = unicodedata.normalize("NFKD", (x or "").upper())
        return "".join(c for c in x if c.isalnum())
    out = []
    if meta.get("last_name") and patient.last_name and norm(meta["last_name"]) != norm(patient.last_name):
        out.append(M(f"nom DICOM « {meta['last_name']} » ≠ « {patient.last_name} »", f"DICOM name \"{meta['last_name']}\" ≠ \"{patient.last_name}\""))
    if meta.get("ipp") and patient.ipp and meta["ipp"].strip() != patient.ipp.strip():
        out.append(M(f"identifiant DICOM « {meta['ipp']} » ≠ IPP « {patient.ipp} »", f"DICOM ID \"{meta['ipp']}\" ≠ hospital ID \"{patient.ipp}\""))
    if meta.get("birth_date") and patient.birth_date and meta["birth_date"] != patient.birth_date:
        out.append(M(f"naissance DICOM {meta['birth_date']} ≠ {patient.birth_date}", f"DICOM birth date {meta['birth_date']} ≠ {patient.birth_date}"))
    return out


def to_nifti(vol, out_path):
    if len(vol["files"]) == 1:
        img = sitk.ReadImage(vol["files"][0])          # multi-frame file
    else:
        r = sitk.ImageSeriesReader()
        r.SetFileNames(vol["files"])
        img = r.Execute()
    if img.GetDimension() == 4:
        if img.GetSize()[3] != 1:
            raise ValueError(M("série 4D : plusieurs volumes dans une même série", "4D series: several volumes in one series"))
        img = img[:, :, :, 0]
    sitk.WriteImage(sitk.Cast(img, sitk.sitkFloat32), out_path)
    return out_path


def patient_from(info):
    name = info.get("patient_name", "").replace("^", " ").strip()
    parts = name.split()
    birth = info.get("birth", "")
    birth = f"{birth[:4]}-{birth[4:6]}-{birth[6:8]}" if len(birth) == 8 else None
    date = info.get("study_date", "")
    date = f"{date[:4]}-{date[4:6]}-{date[6:8]}" if len(date) == 8 else None
    field = None
    try:
        field = float(info.get("field") or "nan")
        field = None if field != field else field
    except ValueError:
        pass
    return {"last_name": parts[0] if parts else "", "first_name": " ".join(parts[1:]), "ipp": info.get("patient_id", ""),
            "birth_date": birth, "sex": info.get("sex", "")[:1] or None, "exam_date": date,
            "manufacturer": info.get("manufacturer", ""), "scanner": info.get("model", ""), "field_t": field}
