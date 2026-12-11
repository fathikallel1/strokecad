"""StrokeCAD HTTP API (FastAPI). Run: uvicorn strokecad.app:app  (or python -m strokecad)."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import secrets
import shutil
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import numpy as np
import SimpleITK as sitk
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select

from . import dicom as dcm
from . import report as rep
from .i18n import M, both, lang_of, pick, stored
from .db import Analysis, Audit, Exam, Patient, SessionLocal, Token, User, audit, check_password, hash_password, init_db, now
from .settings import VERSION, settings

executor = ThreadPoolExecutor(max_workers=1)


@asynccontextmanager
async def lifespan(_app):
    init_db()
    # analyses interrupted by a shutdown are marked as failed
    with SessionLocal() as s:
        for a in s.scalars(select(Analysis).where(Analysis.status.in_(["queued", "running"]))):
            a.status, a.message = "error", stored(M("interrompue (redémarrage du serveur)", "interrupted (server restart)"))
        s.commit()
    yield


app = FastAPI(title="StrokeCAD", version=VERSION, lifespan=lifespan)


# ----------------------------------------------------------------------------------------------- helpers
def db():
    s = SessionLocal()
    try:
        yield s
    finally:
        s.close()


TOKEN_HOURS = 12


def _hash_token(tok):
    return hashlib.sha256(tok.encode()).hexdigest()


def _user(authorization, s):
    tok = authorization.removeprefix("Bearer ").strip()
    t = s.get(Token, _hash_token(tok)) if tok else None
    if t and now() - t.created_at > dt.timedelta(hours=TOKEN_HOURS):
        s.delete(t)
        s.commit()
        t = None
    u = s.get(User, t.user_id) if t else None
    if not u or not u.active:
        raise HTTPException(401, M("non authentifié ou session expirée", "not authenticated or session expired"))
    return u


def _revoke(s, user_id, keep=None):
    for t in s.scalars(select(Token).where(Token.user_id == user_id)):
        if t.token != keep:
            s.delete(t)


def any_user(authorization: str = Header(default=""), s=Depends(db)) -> User:
    """Authenticated, even if the initial password has not been changed yet (auth endpoints only)."""
    return _user(authorization, s)


def current_user(authorization: str = Header(default=""), s=Depends(db)) -> User:
    u = _user(authorization, s)
    if u.must_change_password:
        raise HTTPException(403, M("changez votre mot de passe initial avant de continuer", "change your initial password before continuing"))
    return u


def require(*roles):
    def dep(u: User = Depends(current_user)):
        if u.role not in roles:
            raise HTTPException(403, M("droits insuffisants", "insufficient rights"))
        return u
    return dep


def row(o, *fields):
    d = {f: getattr(o, f) for f in fields}
    for k, v in d.items():
        if isinstance(v, dt.datetime):
            d[k] = v.isoformat(timespec="seconds") + "Z"   # stored as naive UTC
    return d


PATIENT_F = ("id", "cin", "ipp", "last_name", "first_name", "birth_date", "sex", "notes", "created_at")
EXAM_F = ("id", "patient_id", "exam_date", "onset_hours", "onset_unknown", "manufacturer", "scanner", "field_t",
          "source", "files", "provenance", "created_by", "created_at")
ANALYSIS_F = ("id", "exam_id", "status", "progress", "message", "params", "state", "comment", "validated_by",
              "validated_at", "created_by", "created_at", "finished_at")


def list_models():
    """Model bundles: every sub-folder of models/ with fold_k.onnx files (plus STROKECAD_MODEL if set)."""
    from .engine.models import engine_label, load_any_bundle
    dirs = []
    if os.path.isdir(settings.models_dir):
        dirs += [os.path.join(settings.models_dir, d) for d in sorted(os.listdir(settings.models_dir))]
    if settings.model_dir:
        dirs.append(settings.model_dir)
    out = []
    for d in dirs:
        if not os.path.isdir(d) or not any(f.startswith("fold_") and f.endswith(".onnx") for f in os.listdir(d)):
            continue
        mid = os.path.basename(os.path.normpath(d))
        try:
            b = load_any_bundle(d)
            out.append({"engine": engine_label(b), "id": mid, "folder": d, "name": b.meta.get("name") or mid, "folds": [os.path.basename(f) for f in b.fold_files],
                        "channels": b.channels, "patch_size": list(b.patch_size), "spacing": b.spacing,
                        "orientation": b.orientation, "nnunet_version": b.meta.get("nnunet_version", 2),
                        "source": b.meta.get("source", ""), "license": b.meta.get("license", ""),
                        "default": mid == settings.default_model})
        except Exception as ex:   # an invalid bundle is reported, not fatal
            out.append({"id": mid, "folder": d, "error": f"{type(ex).__name__}: {ex}"})
    usable = [m for m in out if "error" not in m]
    if usable and not any(m.get("default") for m in usable):
        usable[0]["default"] = True
    return out


def model_status():
    models = list_models()
    usable = [m for m in models if "error" not in m]
    symfp = os.path.join(settings.symfp_dir, "symfp.json")
    validated = json.load(open(symfp)).get("validated_for", ["isles22_nnunet"]) if os.path.exists(symfp) else []
    return {"available": bool(usable), "models": models, "symfp": os.path.exists(symfp), "symfp_validated_for": validated}


# ----------------------------------------------------------------------------------------------- auth & users
@app.post("/api/auth/login")
def login(body: dict, s=Depends(db)):
    u = s.scalar(select(User).where(User.username == body.get("username", "")))
    if not u or not u.active or not check_password(body.get("password", ""), u.pw_hash):
        raise HTTPException(401, M("identifiant ou mot de passe incorrect", "wrong username or password"))
    tok = secrets.token_hex(24)
    s.add(Token(token=_hash_token(tok), user_id=u.id))
    audit(s, u.username, "connexion")
    s.commit()
    return {"token": tok, "user": row(u, "id", "username", "full_name", "role", "lang", "must_change_password")}


@app.post("/api/auth/logout")
def logout(authorization: str = Header(default=""), s=Depends(db)):
    t = s.get(Token, _hash_token(authorization.removeprefix("Bearer ").strip()))
    if t:
        s.delete(t)
        s.commit()
    return {"ok": True}


@app.get("/api/auth/me")
def me(u: User = Depends(any_user)):
    return row(u, "id", "username", "full_name", "role", "lang", "must_change_password")


@app.post("/api/auth/password")
def change_password(body: dict, u: User = Depends(any_user), authorization: str = Header(default=""), s=Depends(db)):
    u = s.get(User, u.id)
    if not check_password(body.get("old", ""), u.pw_hash):
        raise HTTPException(400, M("ancien mot de passe incorrect", "wrong current password"))
    if len(body.get("new", "")) < 8:
        raise HTTPException(400, M("le nouveau mot de passe doit comporter au moins 8 caractères", "the new password must have at least 8 characters"))
    u.pw_hash, u.must_change_password = hash_password(body["new"]), False
    _revoke(s, u.id, keep=_hash_token(authorization.removeprefix("Bearer ").strip()))   # other sessions closed
    audit(s, u.username, "mot de passe modifié")
    s.commit()
    return {"ok": True}


@app.put("/api/auth/lang")
def set_lang(body: dict, u: User = Depends(any_user), s=Depends(db)):
    u = s.get(User, u.id)
    u.lang = "fr" if body.get("lang") == "fr" else "en"
    s.commit()
    return {"lang": u.lang}


@app.get("/api/users")
def users(u=Depends(require("admin")), s=Depends(db)):
    return [row(x, "id", "username", "full_name", "role", "active", "lang", "created_at") for x in s.scalars(select(User))]


@app.post("/api/users")
def create_user(body: dict, u=Depends(require("admin")), s=Depends(db)):
    if body.get("role") not in ("admin", "medecin", "manipulateur"):
        raise HTTPException(400, M("rôle invalide", "invalid role"))
    if not re.fullmatch(r"[a-zA-Z0-9._-]{3,64}", body.get("username", "")):
        raise HTTPException(400, M("identifiant invalide (3 à 64 caractères : lettres, chiffres, . _ -)", "invalid username (3 to 64 characters: letters, digits, . _ -)"))
    if s.scalar(select(User).where(User.username == body["username"])):
        raise HTTPException(409, M("identifiant déjà utilisé", "username already in use"))
    if len(body.get("password", "")) < 8:
        raise HTTPException(400, M("mot de passe trop court (8 caractères minimum)", "password too short (at least 8 characters)"))
    x = User(username=body["username"], full_name=body.get("full_name", ""), role=body["role"],
             pw_hash=hash_password(body["password"]), must_change_password=True)
    s.add(x)
    audit(s, u.username, "utilisateur créé", body["username"], body["role"])
    s.commit()
    return row(x, "id", "username", "full_name", "role", "active")


@app.put("/api/users/{uid}")
def update_user(uid: int, body: dict, u=Depends(require("admin")), s=Depends(db)):
    x = s.get(User, uid) or (_ for _ in ()).throw(HTTPException(404, M("introuvable", "not found")))
    if "role" in body and body["role"] not in ("admin", "medecin", "manipulateur"):
        raise HTTPException(400, M("rôle invalide", "invalid role"))
    if x.role == "admin" and (body.get("role", "admin") != "admin" or body.get("active") is False):
        others = s.scalars(select(User).where(User.role == "admin", User.active == True, User.id != x.id)).all()  # noqa: E712
        if not others:
            raise HTTPException(409, M("impossible : c'est le dernier administrateur actif", "impossible: this is the last active administrator"))
    for k in ("full_name", "role", "active"):
        if k in body:
            setattr(x, k, body[k])
    if body.get("password"):
        if len(body["password"]) < 8:
            raise HTTPException(400, M("mot de passe trop court (8 caractères minimum)", "password too short (at least 8 characters)"))
        x.pw_hash, x.must_change_password = hash_password(body["password"]), True
    if body.get("password") or body.get("active") is False or "role" in body:
        _revoke(s, x.id)
    audit(s, u.username, "utilisateur modifié", x.username, json.dumps({k: body[k] for k in body if k != "password"}))
    s.commit()
    return row(x, "id", "username", "full_name", "role", "active")


# ----------------------------------------------------------------------------------------------- patients
def _check_cin(cin):
    if cin in (None, ""):
        return None
    if not re.fullmatch(r"\d{8}", cin):
        raise HTTPException(400, M("le CIN doit comporter 8 chiffres", "the national ID (CIN) must have 8 digits"))
    return cin


@app.get("/api/patients")
def list_patients(q: str = "", u=Depends(current_user), s=Depends(db)):
    st = select(Patient).order_by(Patient.created_at.desc())
    out = []
    for p in s.scalars(st):
        txt = f"{p.last_name} {p.first_name} {p.cin or ''} {p.ipp or ''}".lower()
        if q and q.lower() not in txt:
            continue
        d = row(p, *PATIENT_F)
        d["n_exams"] = len(p.exams)
        last = max((a for e in p.exams for a in e.analyses), key=lambda a: a.created_at, default=None)
        d["last_analysis"] = row(last, "id", "status", "state", "created_at") if last else None
        out.append(d)
    return out


@app.post("/api/patients")
def create_patient(body: dict, u=Depends(require("admin", "medecin", "manipulateur")), s=Depends(db)):
    cin = _check_cin(body.get("cin"))
    if cin and s.scalar(select(Patient).where(Patient.cin == cin)):
        raise HTTPException(409, M("un patient avec ce CIN existe déjà", "a patient with this national ID already exists"))
    if not (body.get("last_name") or "").strip():
        raise HTTPException(400, M("nom obligatoire", "last name required"))
    p = Patient(cin=cin, **{k: body.get(k) for k in ("ipp", "last_name", "first_name", "birth_date", "sex")},
                notes=body.get("notes", ""))
    s.add(p)
    s.flush()
    audit(s, u.username, "patient créé", p.id)
    s.commit()
    return row(p, *PATIENT_F)


@app.get("/api/patients/{pid}")
def get_patient(pid: int, u=Depends(current_user), s=Depends(db)):
    p = s.get(Patient, pid) or (_ for _ in ()).throw(HTTPException(404, M("patient introuvable", "patient not found")))
    d = row(p, *PATIENT_F)
    d["exams"] = []
    for e in sorted(p.exams, key=lambda e: (e.exam_date or "", e.id), reverse=True):
        x = row(e, *EXAM_F)
        x["analyses"] = [row(a, *ANALYSIS_F) | {"summary": _summary(a)} for a in sorted(e.analyses, key=lambda a: a.id, reverse=True)]
        d["exams"].append(x)
    return d


@app.put("/api/patients/{pid}")
def update_patient(pid: int, body: dict, u=Depends(require("admin", "medecin", "manipulateur")), s=Depends(db)):
    p = s.get(Patient, pid) or (_ for _ in ()).throw(HTTPException(404, M("patient introuvable", "patient not found")))
    if "cin" in body:
        cin = _check_cin(body["cin"])
        other = s.scalar(select(Patient).where(Patient.cin == cin)) if cin else None
        if other and other.id != pid:
            raise HTTPException(409, M("un patient avec ce CIN existe déjà", "a patient with this national ID already exists"))
        p.cin = cin
    for k in ("ipp", "last_name", "first_name", "birth_date", "sex", "notes"):
        if k in body:
            setattr(p, k, body[k])
    audit(s, u.username, "patient modifié", pid)
    s.commit()
    return row(p, *PATIENT_F)


@app.delete("/api/patients/{pid}")
def delete_patient(pid: int, u=Depends(require("admin")), s=Depends(db)):
    p = s.get(Patient, pid) or (_ for _ in ()).throw(HTTPException(404, M("patient introuvable", "patient not found")))
    if any(a.state == "valide" for e in p.exams for a in e.analyses):
        raise HTTPException(409, M("suppression impossible : le patient a des analyses validées", "cannot delete: the patient has validated analyses"))
    if any(a.status in ("queued", "running") for e in p.exams for a in e.analyses):
        raise HTTPException(409, M("suppression impossible : analyse en cours", "cannot delete: analysis running"))
    for e in p.exams:
        shutil.rmtree(e.folder, ignore_errors=True)
    s.delete(p)
    audit(s, u.username, "patient supprimé", pid)
    s.commit()
    return {"ok": True}


# ----------------------------------------------------------------------------------------------- exams
def _exam_dir(pid):
    d = os.path.join(settings.data_dir, "patients", str(pid), "exam_" + uuid.uuid4().hex[:10])
    os.makedirs(d, exist_ok=True)
    return d


MAX_UPLOAD = int(os.environ.get("STROKECAD_MAX_UPLOAD_MB", "2048")) * 1024 * 1024


def _save_upload(up: UploadFile, dest):
    n = 0
    with open(dest, "wb") as f:
        while chunk := up.file.read(1 << 20):
            n += len(chunk)
            if n > MAX_UPLOAD:
                f.close()
                os.remove(dest)
                raise HTTPException(413, M(f"fichier trop volumineux (limite {MAX_UPLOAD >> 20} Mo)", f"file too large (limit {MAX_UPLOAD >> 20} MB)"))
            f.write(chunk)
    return dest


def _validate_volume(path, role):
    try:
        img = sitk.ReadImage(path)
    except RuntimeError:
        raise HTTPException(400, M(f"{role.upper()} : fichier illisible (NIfTI .nii ou .nii.gz attendu)", f"{role.upper()}: unreadable file (NIfTI .nii or .nii.gz expected)"))
    if img.GetDimension() == 4 and img.GetSize()[3] == 1:
        img = img[:, :, :, 0]
        sitk.WriteImage(img, path)
    if img.GetDimension() == 4:
        raise HTTPException(400, M(f"{role.upper()} : volume 4D ({img.GetSize()[3]} volumes) ; importer un seul volume 3D "
                                   "(pour la DWI : l'image trace b1000)",
                                   f"{role.upper()}: 4D volume ({img.GetSize()[3]} volumes); import a single 3D volume "
                                   "(for DWI: the b1000 trace image)"))
    if img.GetDimension() != 3 or min(img.GetSize()) < 2:
        raise HTTPException(400, M(f"{role.upper()} : volume 3D attendu", f"{role.upper()}: 3D volume expected"))
    return {"size": list(img.GetSize()), "spacing": [round(v, 3) for v in img.GetSpacing()]}


@app.post("/api/patients/{pid}/exams")
def create_exam(pid: int, dwi: UploadFile = File(...), adc: UploadFile = File(...), flair: UploadFile | None = File(None),
                mask: UploadFile | None = File(None), exam_date: str = Form(""), onset_hours: str = Form(""),
                onset_unknown: bool = Form(False), manufacturer: str = Form(""), scanner: str = Form(""),
                field_t: str = Form(""), u=Depends(require("admin", "medecin", "manipulateur")), s=Depends(db)):
    p = s.get(Patient, pid) or (_ for _ in ()).throw(HTTPException(404, M("patient introuvable", "patient not found")))
    d = _exam_dir(pid)
    files, prov = {}, {}
    try:
        for role, up in (("dwi", dwi), ("adc", adc), ("flair", flair), ("mask", mask)):
            if up is None or not up.filename:
                continue
            ext = ".nii.gz" if up.filename.endswith(".gz") else ".nii"
            path = _save_upload(up, os.path.join(d, role + ext))
            prov[role] = {"filename": up.filename} | _validate_volume(path, role)
            files[role] = os.path.basename(path)
    except HTTPException:
        shutil.rmtree(d, ignore_errors=True)
        raise
    e = Exam(patient_id=p.id, exam_date=exam_date or None, onset_hours=float(onset_hours) if onset_hours else None,
             onset_unknown=onset_unknown, manufacturer=manufacturer, scanner=scanner,
             field_t=float(field_t) if field_t else None, source="nifti", folder=d, files=files, provenance=prov,
             created_by=u.username)
    s.add(e)
    s.flush()
    audit(s, u.username, "examen importé (NIfTI)", e.id, json.dumps(prov))
    s.commit()
    return row(e, *EXAM_F)


UPLOADS = {}


@app.post("/api/dicom/scan")
def dicom_scan(archive: UploadFile = File(...), u=Depends(require("admin", "medecin", "manipulateur"))):
    """Upload a ZIP of a DICOM examination; returns the series found with their guessed role."""
    for k, v in list(UPLOADS.items()):          # staging older than 2 h is discarded
        if (now() - v["t"]).total_seconds() > 7200:
            shutil.rmtree(v["dir"], ignore_errors=True)
            UPLOADS.pop(k, None)
    tok = uuid.uuid4().hex
    d = os.path.join(settings.data_dir, "tmp", tok)
    os.makedirs(d)
    zp = _save_upload(archive, os.path.join(d, "upload.zip"))
    try:
        dcm.safe_extract(zp, os.path.join(d, "x"))
    except Exception as ex:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, M(f"archive illisible : {pick(ex, 'fr')}", f"unreadable archive: {pick(ex, 'en')}"))
    os.remove(zp)
    vols = dcm.scan(os.path.join(d, "x"))
    if not vols:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, M("aucune série DICOM trouvée dans l'archive", "no DICOM series found in the archive"))
    UPLOADS[tok] = {"dir": d, "vols": vols, "t": now()}
    first = next((v for v in vols if v["role"] == "dwi"), vols[0])
    return {"upload": tok, "patient": dcm.patient_from(first["info"]),
            "series": [{"uid": v["uid"], "description": v["info"]["desc"] or v["info"]["protocol"], "b": v["b"],
                        "n_slices": v["n_slices"], "role": v["role"], "image_type": v["info"]["image_type"],
                        "series_number": v["info"]["series_number"], "problem": v.get("problem")} for v in vols]}


@app.post("/api/patients/{pid}/exams/dicom")
def create_exam_dicom(pid: int, body: dict, u=Depends(require("admin", "medecin", "manipulateur")), s=Depends(db)):
    p = s.get(Patient, pid) or (_ for _ in ()).throw(HTTPException(404, M("patient introuvable", "patient not found")))
    up = UPLOADS.get(body.get("upload"))
    if not up:
        raise HTTPException(404, M("import DICOM expiré : recommencer", "DICOM import expired: start again"))
    roles = body.get("roles", {})   # role -> uid
    if not roles.get("dwi") or not roles.get("adc"):
        raise HTTPException(400, M("il faut au moins une série DWI et une série ADC", "at least one DWI series and one ADC series are needed"))
    d = _exam_dir(pid)
    files, prov = {}, {}
    for role, uid in roles.items():
        if not uid or role not in ("dwi", "adc", "flair"):
            continue
        v = next((v for v in up["vols"] if v["uid"] == uid), None)
        if v is None:
            raise HTTPException(400, M(f"série {uid} inconnue", f"unknown series {uid}"))
        if v.get("problem"):
            shutil.rmtree(d, ignore_errors=True)
            raise HTTPException(400, M(f"série « {v['info']['desc']} » inutilisable : {pick(v['problem'], 'fr')}", f"series \"{v['info']['desc']}\" unusable: {pick(v['problem'], 'en')}"))
        try:
            path = dcm.to_nifti(v, os.path.join(d, role + ".nii.gz"))
        except (ValueError, RuntimeError) as ex:
            shutil.rmtree(d, ignore_errors=True)
            raise HTTPException(400, M(f"série « {v['info']['desc']} » illisible : {pick(ex, 'fr')}", f"series \"{v['info']['desc']}\" unreadable: {pick(ex, 'en')}"))
        prov[role] = {"series": v["info"]["desc"], "b": v["b"], "n_slices": v["n_slices"]} | _validate_volume(path, role)
        files[role] = os.path.basename(path)
    meta = dcm.patient_from(next(v for v in up["vols"] if v["uid"] == roles["dwi"])["info"])
    mism = dcm.identity_mismatch(meta, p)
    if mism and not body.get("confirm_identity"):
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(409, M("identité DICOM différente du patient sélectionné : " + "; ".join(pick(m, "fr") for m in mism),
                                   "DICOM identity differs from the selected patient: " + "; ".join(pick(m, "en") for m in mism)))
    e = Exam(patient_id=p.id, exam_date=body.get("exam_date") or meta["exam_date"],
             onset_hours=body.get("onset_hours"), onset_unknown=bool(body.get("onset_unknown")),
             manufacturer=meta["manufacturer"], scanner=meta["scanner"], field_t=meta["field_t"], source="dicom",
             folder=d, files=files, provenance=prov, created_by=u.username)
    s.add(e)
    s.flush()
    audit(s, u.username, "examen importé (DICOM)", e.id, json.dumps(prov | ({"identite_confirmee_malgre": [pick(m, "fr") for m in mism]} if mism else {}), ensure_ascii=False))
    s.commit()
    shutil.rmtree(up["dir"], ignore_errors=True)
    UPLOADS.pop(body["upload"], None)
    return row(e, *EXAM_F)


@app.put("/api/exams/{eid}")
def update_exam(eid: int, body: dict, u=Depends(require("admin", "medecin", "manipulateur")), s=Depends(db)):
    e = s.get(Exam, eid) or (_ for _ in ()).throw(HTTPException(404, M("examen introuvable", "examination not found")))
    if any(a.state == "valide" for a in e.analyses):
        raise HTTPException(409, M("examen avec analyse validée : modification impossible", "examination with a validated analysis: cannot be changed"))
    for k in ("exam_date", "onset_hours", "onset_unknown", "manufacturer", "scanner", "field_t"):
        if k in body:
            setattr(e, k, body[k])
    audit(s, u.username, "examen modifié", eid)
    s.commit()
    return row(e, *EXAM_F)


@app.delete("/api/exams/{eid}")
def delete_exam(eid: int, u=Depends(require("admin", "medecin")), s=Depends(db)):
    e = s.get(Exam, eid) or (_ for _ in ()).throw(HTTPException(404, M("examen introuvable", "examination not found")))
    if any(a.state == "valide" for a in e.analyses):
        raise HTTPException(409, M("suppression impossible : examen avec analyse validée", "cannot delete: examination with a validated analysis"))
    if any(a.status in ("queued", "running") for a in e.analyses):
        raise HTTPException(409, M("suppression impossible : analyse en cours", "cannot delete: analysis running"))
    shutil.rmtree(e.folder, ignore_errors=True)
    s.delete(e)
    audit(s, u.username, "examen supprimé", eid)
    s.commit()
    return {"ok": True}


# ----------------------------------------------------------------------------------------------- analyses
def _run(aid):
    try:
        _run_inner(aid)
    except Exception:   # never let the worker die silently
        traceback.print_exc()
        with SessionLocal() as s:
            a = s.get(Analysis, aid)
            if a is not None and a.status in ("queued", "running"):
                a.status, a.message = "error", stored(M("erreur interne (voir error.txt / journal du serveur)", "internal error (see error.txt / server log)"))
                s.commit()


def _run_inner(aid):
    from .engine.pipeline import run_analysis
    with SessionLocal() as s:
        a = s.get(Analysis, aid)
        e = a.exam
        a.status, a.progress = "running", 0.0
        s.commit()
        p = a.params
        f = {k: os.path.join(e.folder, v) for k, v in e.files.items()}

        def progress(frac, msg):
            with SessionLocal() as s2:
                x = s2.get(Analysis, aid)
                if frac is not None:
                    x.progress = float(frac)
                if msg:
                    x.message = stored(msg)
                s2.commit()
        try:
            run_analysis(a.folder, f["dwi"], f["adc"], f.get("flair") if p.get("use_flair", True) else None,
                         mask_path=f.get("mask") if p.get("mode") == "masque" else None,
                         model_dir=p.get("model_folder"), symfp_dir=settings.symfp_dir if p.get("filter", True) else None,
                         folds=p.get("folds"), mirroring=p.get("mirroring", True), threads=settings.threads or None,
                         progress=progress)
            a = s.get(Analysis, aid)
            s.refresh(a)
            a.status, a.progress, a.message, a.finished_at = "done", 1.0, stored(M("terminée", "finished")), now()
        except Exception as ex:
            a = s.get(Analysis, aid)
            s.refresh(a)
            a.status, a.message = "error", stored(ex) if isinstance(ex, ValueError) else stored(M(f"{type(ex).__name__} : {ex}", f"{type(ex).__name__}: {ex}"))
            open(os.path.join(a.folder, "error.txt"), "w").write(traceback.format_exc())
        s.commit()


@app.post("/api/exams/{eid}/analyses")
def start_analysis(eid: int, body: dict, u=Depends(require("admin", "medecin", "manipulateur")), s=Depends(db)):
    e = s.get(Exam, eid) or (_ for _ in ()).throw(HTTPException(404, M("examen introuvable", "examination not found")))
    mode = body.get("mode", "auto")
    if mode == "masque" and "mask" not in e.files:
        raise HTTPException(400, M("aucun masque importé pour cet examen", "no imported mask for this examination"))
    model = None
    if mode == "auto":
        usable = [m for m in list_models() if "error" not in m]
        if not usable:
            raise HTTPException(409, M("aucun modèle installé : installer les fichiers ONNX (voir docs/MODELS.md) ou utiliser un masque importé", "no model installed: install the ONNX files (see docs/MODELS.md) or use an imported mask"))
        want = body.get("model")
        model = next((m for m in usable if m["id"] == want), None) if want else next(m for m in usable if m.get("default"))
        if model is None:
            raise HTTPException(400, M(f"modèle inconnu : {want}", f"unknown model: {want}"))
    folds = None
    if model is not None and body.get("folds") is not None:
        avail = sorted(int(f[5:-5]) for f in model["folds"])
        req = body.get("folds")
        if isinstance(req, int) and not isinstance(req, bool):        # a number of folds: the first n available
            if not 1 <= req <= len(avail):
                raise HTTPException(400, M(f"nombre de folds entre 1 et {len(avail)}", f"number of folds must be between 1 and {len(avail)}"))
            req = avail[:req]
        if (not isinstance(req, list) or not req or any(not isinstance(k, int) or isinstance(k, bool) for k in req)
                or not set(req) <= set(avail)):
            raise HTTPException(400, M(f"folds disponibles : {avail}", f"available folds: {avail}"))
        folds = sorted(set(req)) if len(set(req)) < len(avail) else None   # None = all folds (ensemble)
    params = {"mode": mode, "model": model["id"] if model else None, "model_folder": model["folder"] if model else None,
              "mirroring": bool(body.get("mirroring", True)), "filter": bool(body.get("filter", True)),
              "use_flair": bool(body.get("use_flair", True)) and "flair" in e.files, "folds": folds}
    a = Analysis(exam_id=e.id, params=params, created_by=u.username)
    s.add(a)
    s.flush()
    a.folder = os.path.join(e.folder, f"analysis_{a.id}")
    audit(s, u.username, "analyse lancée", a.id, json.dumps(params))
    s.commit()
    executor.submit(_run, a.id)
    return row(a, *ANALYSIS_F)


def _load_result(a):
    path = os.path.join(a.folder, "result.json")
    if not os.path.exists(path):
        return None
    r = json.load(open(path))
    for c in r["components"]:
        d = a.decisions.get(str(c["comp"]))
        if d is not None:
            c["kept"] = d["kept"]
            c["decision"] = ("medecin_garde" if d["kept"] else "medecin_rejet")
            c["decided_by"] = d.get("by")
    from .engine.symmetry import summarise
    r["summary"] = summarise(r["components"])
    ack = os.path.join(a.folder, "qc_ack.json")
    if a.state == "valide" and os.path.exists(ack):
        r["qc_ack"] = json.load(open(ack))
    return r


def _summary(a):
    if a.status != "done":
        return None
    r = _load_result(a)
    if not r:
        return None
    return r["summary"] | {"qc_warnings": sum(it["status"] == "attention" for it in r.get("qc") or []),
                           "qc_checked": "qc" in r}


@app.get("/api/analyses/{aid}")
def get_analysis(aid: int, u=Depends(current_user), s=Depends(db)):
    a = s.get(Analysis, aid) or (_ for _ in ()).throw(HTTPException(404, M("analyse introuvable", "analysis not found")))
    d = row(a, *ANALYSIS_F)
    d["result"] = _load_result(a) if a.status == "done" else None
    d["exam"] = row(a.exam, *EXAM_F)
    d["patient"] = row(a.exam.patient, *PATIENT_F)
    return d


def _display(a):
    path = os.path.join(a.folder, "display.npz")
    if not os.path.exists(path):
        raise HTTPException(404, M("volumes d'affichage absents", "display volumes missing"))
    return np.load(path)


@app.get("/api/analyses/{aid}/volume/{name}")
def get_volume(aid: int, name: str, u=Depends(current_user), s=Depends(db)):
    """Raw bytes of a display volume (z, rows, cols) in radiological convention: rows from anterior to posterior,
    columns from the patient's right to left. uint8 for images, uint16 for the component labels."""
    a = s.get(Analysis, aid) or (_ for _ in ()).throw(HTTPException(404, M("analyse introuvable", "analysis not found")))
    z = _display(a)
    if name not in z.files or name == "spacing":
        raise HTTPException(404, M("volume inconnu", "unknown volume"))
    v = np.ascontiguousarray(z[name][:, ::-1, ::-1])
    sp = z["spacing"]
    return Response(v.tobytes(), media_type="application/octet-stream",
                    headers={"X-Shape": ",".join(map(str, v.shape)), "X-Dtype": str(v.dtype),
                             "X-Spacing": ",".join(f"{x:.4f}" for x in sp), "Access-Control-Expose-Headers": "X-Shape,X-Dtype,X-Spacing"})


def _editable(a):
    if a.status != "done":
        raise HTTPException(409, M("analyse non terminée", "analysis not finished"))
    if a.state == "valide":
        raise HTTPException(409, M("analyse validée : modification impossible", "validated analysis: cannot be changed"))


@app.put("/api/analyses/{aid}/decisions")
def set_decision(aid: int, body: dict, u=Depends(require("medecin")), s=Depends(db)):
    a = s.get(Analysis, aid) or (_ for _ in ()).throw(HTTPException(404, M("analyse introuvable", "analysis not found")))
    _editable(a)
    comp, kept = str(int(body["comp"])), bool(body["kept"])
    r = json.load(open(os.path.join(a.folder, "result.json")))
    c = next((c for c in r["components"] if str(c["comp"]) == comp), None)
    if c is None:
        raise HTTPException(404, M("composante inconnue", "unknown component"))
    dec = dict(a.decisions)
    auto_kept = not c.get("removed_by_filter", False)
    if kept == auto_kept:
        dec.pop(comp, None)                # back to the automatic decision
    else:
        dec[comp] = {"kept": kept, "by": u.username, "at": now().isoformat(timespec="seconds")}
    a.decisions = dec
    if a.state == "enregistre":
        a.state = "brouillon"
    audit(s, u.username, "décision lésion", aid, f"composante {comp} -> {'retenue' if kept else 'rejetée'}")
    s.commit()
    return get_analysis(aid, u, s)


@app.post("/api/analyses/{aid}/save")
def save_analysis(aid: int, body: dict, u=Depends(require("medecin")), s=Depends(db)):
    a = s.get(Analysis, aid) or (_ for _ in ()).throw(HTTPException(404, M("analyse introuvable", "analysis not found")))
    _editable(a)
    a.comment = body.get("comment", a.comment)
    a.state = "enregistre"
    audit(s, u.username, "analyse enregistrée", aid)
    s.commit()
    return get_analysis(aid, u, s)


@app.post("/api/analyses/{aid}/validate")
def validate_analysis(aid: int, body: dict, u=Depends(require("medecin")), s=Depends(db)):
    a = s.get(Analysis, aid) or (_ for _ in ()).throw(HTTPException(404, M("analyse introuvable", "analysis not found")))
    _editable(a)
    user = s.get(User, u.id)
    if not check_password(body.get("password", ""), user.pw_hash):
        raise HTTPException(403, M("signature refusée : mot de passe incorrect", "signature refused: wrong password"))
    r = _load_result(a)
    warn = [it["id"] for it in r.get("qc") or [] if it["status"] == "attention"]
    if warn and body.get("qc_ack") is not True:
        raise HTTPException(409, M(f"{len(warn)} point(s) du contrôle du prétraitement à vérifier : confirmer leur "
                                   "vérification sur les images de contrôle avant de signer",
                                   f"{len(warn)} preprocessing control point(s) to check: confirm that they were checked "
                                   "on the control images before signing"))
    a.comment = body.get("comment", a.comment)
    a.state, a.validated_by, a.validated_at = "valide", user.full_name or user.username, now()
    if warn:
        r["qc_ack"] = {"by": a.validated_by, "username": user.username, "at": a.validated_at.isoformat() + "Z", "items": warn}
        audit(s, u.username, "contrôle du prétraitement vérifié", aid, ", ".join(warn))
    # the signed reports are produced once, at signing, and never rebuilt (patient data may be edited later)
    sig = {"at": a.validated_at.isoformat() + "Z", "by": a.validated_by, "summary": r["summary"],
           "qc_ack": r.get("qc_ack"), "files": {}}
    for lg in ("fr", "en"):
        path = os.path.join(a.folder, f"rapport_signe_{lg}.pdf")
        rep.build(path, a.exam.patient, a.exam, a, r, _display(a), lang=lg)
        sig["files"][lg] = {"file": os.path.basename(path), "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest()}
    json.dump(sig, open(os.path.join(a.folder, "signature.json"), "w"), indent=1)
    if warn:   # written only once the signed reports exist, so that a failed signature leaves no acknowledgement
        json.dump(r["qc_ack"], open(os.path.join(a.folder, "qc_ack.json"), "w"), indent=1)
    audit(s, u.username, "analyse validée (signée)", aid, json.dumps({"summary": r["summary"], "pdf_sha256": {k: v["sha256"] for k, v in sig["files"].items()}}))
    s.commit()
    return get_analysis(aid, u, s)


@app.delete("/api/analyses/{aid}")
def delete_analysis(aid: int, u=Depends(require("admin", "medecin")), s=Depends(db)):
    a = s.get(Analysis, aid) or (_ for _ in ()).throw(HTTPException(404, M("analyse introuvable", "analysis not found")))
    if a.state == "valide":
        raise HTTPException(409, M("analyse validée : suppression impossible", "validated analysis: cannot be deleted"))
    if a.status in ("queued", "running"):
        raise HTTPException(409, M("analyse en cours", "analysis running"))
    shutil.rmtree(a.folder, ignore_errors=True)
    s.delete(a)
    audit(s, u.username, "analyse supprimée", aid)
    s.commit()
    return {"ok": True}


@app.get("/api/analyses/{aid}/report.pdf")
def report_pdf(aid: int, lang: str = "en", u=Depends(current_user), s=Depends(db)):
    a = s.get(Analysis, aid) or (_ for _ in ()).throw(HTTPException(404, M("analyse introuvable", "analysis not found")))
    if a.status != "done":
        raise HTTPException(409, M("analyse non terminée", "analysis not finished"))
    lang = "fr" if lang == "fr" else "en"
    signed = os.path.join(a.folder, f"rapport_signe_{lang}.pdf")
    if a.state == "valide" and os.path.exists(signed):
        path = signed
    else:
        path = os.path.join(a.folder, f"rapport_brouillon_{lang}.pdf")
        rep.build(path, a.exam.patient, a.exam, a, _load_result(a), _display(a), lang=lang)
    audit(s, u.username, "rapport généré", aid, f"{a.state} {lang}")
    s.commit()
    name = f"StrokeCAD_{a.exam.patient.last_name}_{a.exam.exam_date or a.id}_{'valide' if a.state == 'valide' else 'brouillon'}.pdf"
    return FileResponse(path, media_type="application/pdf", filename=re.sub(r"[^\w.-]+", "_", name))


@app.get("/api/analyses/{aid}/mask.nii.gz")
def export_mask(aid: int, u=Depends(current_user), s=Depends(db)):
    """Retained lesions, as a binary mask on the original DWI grid."""
    a = s.get(Analysis, aid) or (_ for _ in ()).throw(HTTPException(404, M("analyse introuvable", "analysis not found")))
    if a.status != "done":
        raise HTTPException(409, M("analyse non terminée", "analysis not finished"))
    r = _load_result(a)
    lab = sitk.ReadImage(os.path.join(a.folder, "components_ras.nii.gz"))
    kept = [c["comp"] for c in r["components"] if c["kept"]]
    arr = np.isin(sitk.GetArrayFromImage(lab), kept).astype(np.uint8)
    m = sitk.GetImageFromArray(arr)
    m.CopyInformation(lab)
    dwi = sitk.ReadImage(os.path.join(a.exam.folder, a.exam.files["dwi"]))
    m = sitk.Resample(m, dwi, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    path = os.path.join(a.folder, "lesions_retenues.nii.gz")
    sitk.WriteImage(m, path)
    audit(s, u.username, "masque exporté", aid)
    s.commit()
    tag = "valide" if a.state == "valide" else "brouillon"
    return FileResponse(path, media_type="application/gzip", filename=f"lesions_analyse_{aid}_{tag}.nii.gz")


# ----------------------------------------------------------------------------------------------- system
@app.get("/api/system")
def system(u=Depends(current_user)):
    return {"version": VERSION, "model": model_status(), "data_dir": settings.data_dir, "institution": settings.institution}


@app.get("/api/audit")
def get_audit(limit: int = 300, u=Depends(require("admin")), s=Depends(db)):
    q = select(Audit).order_by(Audit.id.desc()).limit(limit)
    return [row(x, "id", "ts", "username", "action", "target", "detail") for x in s.scalars(q)]


@app.exception_handler(HTTPException)
def _http_err(request: Request, exc: HTTPException):
    return JSONResponse({"detail": pick(exc.detail, lang_of(request))}, status_code=exc.status_code)


if os.path.isdir(settings.frontend_dir):
    app.mount("/assets", StaticFiles(directory=os.path.join(settings.frontend_dir, "assets")), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        root = os.path.realpath(settings.frontend_dir)
        f = os.path.realpath(os.path.join(root, path.lstrip("/\\")))
        if path and f.startswith(root + os.sep) and os.path.isfile(f):
            return FileResponse(f)
        return FileResponse(os.path.join(root, "index.html"))
