"""End-to-end API tests on a synthetic phantom (no real patient data)."""
import importlib
import json
import os
import sys
import time

import numpy as np
import pytest
import SimpleITK as sitk

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp("strokecad")
    os.environ["STROKECAD_DATA"] = str(d / "data")
    os.environ["STROKECAD_FRONTEND"] = str(d / "nofrontend")
    os.environ.pop("STROKECAD_DB", None)
    # test models: a folder holding one or several model bundles (e.g. synthetic nnU-Net v2 and v1 bundles)
    os.environ["STROKECAD_MODELS"] = os.environ.get("STROKECAD_TEST_MODELS", str(d / "nomodels"))
    os.environ["STROKECAD_MODEL"] = ""
    import make_phantom
    ph = make_phantom.make(str(d / "phantom"), seed=1, side="D")
    # simulated raw prediction: the lesion + a small contralateral false positive + a 1-voxel speck
    m = sitk.ReadImage(os.path.join(ph, "mask.nii.gz"))
    a = sitk.GetArrayFromImage(m)
    a[14, 120:123, 60:63] = 1
    a[20, 150, 100] = 1
    p = sitk.GetImageFromArray(a)
    p.CopyInformation(m)
    sitk.WriteImage(p, os.path.join(ph, "pred_sim.nii.gz"))
    for mod in [k for k in list(sys.modules) if k.startswith("strokecad")]:
        del sys.modules[mod]
    from fastapi.testclient import TestClient
    app = importlib.import_module("strokecad.app").app
    with TestClient(app) as c:
        yield c, ph


def login(c, user, pw):
    r = c.post("/api/auth/login", json={"username": user, "password": pw})
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["token"]}


def test_full_workflow(env):
    c, ph = env
    assert c.get("/api/patients").status_code == 401
    adm = login(c, "admin", "admin")
    assert c.get("/api/auth/me", headers=adm).json()["must_change_password"] is True
    assert c.get("/api/patients", headers=adm).status_code == 403          # initial password must be changed first
    assert c.post("/api/auth/password", headers=adm, json={"old": "admin", "new": "court"}).status_code == 400
    assert c.post("/api/auth/password", headers=adm, json={"old": "admin", "new": "admin-nouveau"}).status_code == 200
    r = c.post("/api/users", headers=adm, json={"username": "dr.test", "full_name": "Dr Test", "role": "medecin", "password": "motdepasse1"})
    assert r.status_code == 200
    r = c.post("/api/users", headers=adm, json={"username": "manip", "role": "manipulateur", "password": "motdepasse2"})
    assert r.status_code == 200
    doc = login(c, "dr.test", "motdepasse1")
    c.post("/api/auth/password", headers=doc, json={"old": "motdepasse1", "new": "motdepasse1b"})
    man = login(c, "manip", "motdepasse2")
    c.post("/api/auth/password", headers=man, json={"old": "motdepasse2", "new": "motdepasse2b"})
    # patients
    assert c.post("/api/patients", headers=man, json={"last_name": "X", "cin": "123"}).status_code == 400
    r = c.post("/api/patients", headers=man, json={"last_name": "Fantome", "first_name": "Test", "cin": "01234567", "sex": "M"})
    pid = r.json()["id"]
    assert c.post("/api/patients", headers=man, json={"last_name": "Y", "cin": "01234567"}).status_code == 409
    assert len(c.get("/api/patients?q=fanto", headers=doc).json()) == 1
    # exam (NIfTI) with an imported mask
    files = {k: (f"{k}.nii.gz", open(os.path.join(ph, f), "rb"), "application/gzip")
             for k, f in (("dwi", "dwi.nii.gz"), ("adc", "adc.nii.gz"), ("flair", "flair.nii.gz"), ("mask", "pred_sim.nii.gz"))}
    r = c.post(f"/api/patients/{pid}/exams", headers=man, files=files, data={"exam_date": "2026-11-02", "onset_hours": "3.5"})
    assert r.status_code == 200, r.text
    eid = r.json()["id"]
    # automatic mode refused without a model (unless a test model is configured)
    if not os.environ.get("STROKECAD_TEST_MODELS"):
        assert c.post(f"/api/exams/{eid}/analyses", headers=man, json={"mode": "auto"}).status_code == 409
    r = c.post(f"/api/exams/{eid}/analyses", headers=man, json={"mode": "masque"})
    aid = r.json()["id"]
    for _ in range(300):
        a = c.get(f"/api/analyses/{aid}", headers=doc).json()
        if a["status"] in ("done", "error"):
            break
        time.sleep(0.5)
    assert a["status"] == "done", a["message"]
    res = a["result"]
    comps = res["components"]
    assert len(comps) >= 3
    big = max(comps, key=lambda c: c["size_ml"])
    assert big["hemisphere"] == "D" and big["kept"] and big["protected"]
    assert 15 < big["size_ml"] < 40
    # display volumes
    r = c.get(f"/api/analyses/{aid}/volume/dwi", headers=doc)
    shape = tuple(int(x) for x in r.headers["X-Shape"].split(","))
    assert len(r.content) == np.prod(shape)
    r = c.get(f"/api/analyses/{aid}/volume/lab", headers=doc)
    assert r.headers["X-Dtype"] == "uint16"
    # preprocessing control: one entry per step, control volumes on the display grid, mid-sagittal plane
    qc = {it["id"]: it for it in res["qc"]}
    assert {"dwi", "adc", "brain", "mirror"} <= set(qc) and qc["mirror"]["status"] == "ok"
    assert all(it["status"] in ("ok", "attention", "info") and it["value"]["fr"] and it["value"]["en"] for it in res["qc"])
    for name in ("dwi_mirror", "brain"):
        r = c.get(f"/api/analyses/{aid}/volume/{name}", headers=doc)
        assert tuple(int(x) for x in r.headers["X-Shape"].split(",")) == shape
    mp = res["case"]["midplane"]
    assert abs(mp["a"]) < 0.05 and abs(mp["c"] - (shape[2] - 1) / 2) < 3     # phantom is centred and not tilted
    warn = [it["id"] for it in res["qc"] if it["status"] == "attention"]
    assert "filter" in warn                     # filter not validated for an imported mask
    lst = c.get(f"/api/patients/{pid}", headers=doc).json()
    s = next(x for e in lst["exams"] for x in e["analyses"] if x["id"] == aid)["summary"]
    assert s["qc_warnings"] == len(warn)
    # physician decisions (the technician may not decide)
    small = min(comps, key=lambda c: c["size_ml"])
    assert c.put(f"/api/analyses/{aid}/decisions", headers=man, json={"comp": small["comp"], "kept": False}).status_code == 403
    a = c.put(f"/api/analyses/{aid}/decisions", headers=doc, json={"comp": small["comp"], "kept": not small["kept"]}).json()
    ch = next(x for x in a["result"]["components"] if x["comp"] == small["comp"])
    assert ch["decision"].startswith("medecin")
    # report (draft), save, validate with signature
    r = c.get(f"/api/analyses/{aid}/report.pdf?lang=fr", headers=doc)
    assert r.status_code == 200 and r.content[:4] == b"%PDF"
    assert c.post(f"/api/analyses/{aid}/save", headers=doc, json={"comment": "RAS"}).json()["state"] == "enregistre"
    assert c.post(f"/api/analyses/{aid}/validate", headers=adm, json={"password": "admin-nouveau"}).status_code == 403
    assert c.post(f"/api/analyses/{aid}/validate", headers=doc, json={"password": "faux"}).status_code == 403
    # flagged control points must be acknowledged before signing
    r = c.post(f"/api/analyses/{aid}/validate", headers=doc, json={"password": "motdepasse1b"})
    assert r.status_code == 409 and "preprocessing control" in r.json()["detail"]          # English by default
    r = c.post(f"/api/analyses/{aid}/validate", headers=doc | {"X-Lang": "fr"}, json={"password": "motdepasse1b"})
    assert r.status_code == 409 and "contrôle du prétraitement" in r.json()["detail"]
    assert c.get(f"/api/analyses/{aid}", headers=doc).json()["state"] == "enregistre"
    a = c.post(f"/api/analyses/{aid}/validate", headers=doc, json={"password": "motdepasse1b", "comment": "Lésion sylvienne droite",
                                                                "qc_ack": True}).json()
    assert a["state"] == "valide" and a["validated_by"] == "Dr Test"
    assert a["result"]["qc_ack"]["items"] == warn and a["result"]["qc_ack"]["by"] == "Dr Test"
    assert c.put(f"/api/analyses/{aid}/decisions", headers=doc, json={"comp": small["comp"], "kept": True}).status_code == 409
    r = c.get(f"/api/analyses/{aid}/report.pdf?lang=en", headers=doc)
    assert r.content[:4] == b"%PDF"
    r = c.get(f"/api/analyses/{aid}/mask.nii.gz", headers=doc)
    assert r.status_code == 200 and len(r.content) > 100
    assert c.delete(f"/api/patients/{pid}", headers=adm).status_code == 409
    log = c.get("/api/audit", headers=adm).json()
    assert any(x["action"] == "analyse validée (signée)" for x in log)
    assert any(x["action"] == "contrôle du prétraitement vérifié" for x in log)
    assert c.get("/api/audit", headers=doc).status_code == 403


def test_auto_mode(env):
    if not os.environ.get("STROKECAD_TEST_MODELS"):
        pytest.skip("STROKECAD_TEST_MODELS non défini")
    c, ph = env
    doc = login(c, "dr.test", "motdepasse1b")
    models = [m for m in c.get("/api/system", headers=doc).json()["model"]["models"] if "error" not in m]
    assert models
    pid = c.post("/api/patients", headers=doc, json={"last_name": "Auto"}).json()["id"]
    files = {k: (f"{k}.nii.gz", open(os.path.join(ph, f), "rb"), "application/gzip")
             for k, f in (("dwi", "dwi.nii.gz"), ("adc", "adc.nii.gz"))}
    eid = c.post(f"/api/patients/{pid}/exams", headers=doc, files=files).json()["id"]
    assert c.post(f"/api/exams/{eid}/analyses", headers=doc, json={"mode": "auto", "model": "inconnu"}).status_code == 400
    for bad in (0, 99, [], [99], ["0"], True):   # number of folds or list of fold indices, checked against the model
        r = c.post(f"/api/exams/{eid}/analyses", headers=doc, json={"mode": "auto", "model": models[0]["id"], "folds": bad})
        assert r.status_code == 400, (bad, r.text)
    multi = next((m for m in models if len(m["folds"]) > 1), None)
    if multi:   # a number of folds keeps the first n folds, and the result states them
        aid = c.post(f"/api/exams/{eid}/analyses", headers=doc, json={"mode": "auto", "model": multi["id"], "folds": 1, "mirroring": False}).json()["id"]
        a = c.get(f"/api/analyses/{aid}", headers=doc).json()
        assert a["params"]["folds"] == [int(sorted(multi["folds"])[0][5:-5])]
        for _ in range(1200):
            a = c.get(f"/api/analyses/{aid}", headers=doc).json()
            if a["status"] in ("done", "error"):
                break
            time.sleep(0.5)
        assert a["status"] == "done", a["message"]
        assert a["result"]["model"]["folds"] == [sorted(multi["folds"])[0]]
    for m in models:
        aid = c.post(f"/api/exams/{eid}/analyses", headers=doc, json={"mode": "auto", "model": m["id"], "folds": [0], "mirroring": False}).json()["id"]
        for _ in range(1200):
            a = c.get(f"/api/analyses/{aid}", headers=doc).json()
            if a["status"] in ("done", "error"):
                break
            time.sleep(0.5)
        assert a["status"] == "done", (m["id"], a["message"])
        r = a["result"]
        assert r["model"]["id"] == m["id"] and r["model"]["folds"] == ["fold_0.onnx"]
        assert r["inputs"] == [x.upper() for x in m["channels"]] or "FLAIR" in m["channels"]
        if r["filter"]:
            assert r["filter"]["validated_for_model"] is (m["id"] == "isles22_nnunet")

def test_dicom_import(env):
    c, ph = env
    import make_dicom_phantom
    out = os.path.join(os.path.dirname(ph), "dcm")
    make_dicom_phantom.main.__globals__["sys"].argv = ["x", "--out", out]
    make_dicom_phantom.main()
    doc = login(c, "dr.test", "motdepasse1b")
    pid = c.post("/api/patients", headers=doc, json={"last_name": "Dicom"}).json()["id"]
    r = c.post("/api/dicom/scan", headers=doc, files={"archive": ("ex.zip", open(out + ".zip", "rb"), "application/zip")})
    assert r.status_code == 200, r.text
    scan = r.json()
    roles = {s["role"]: s["uid"] for s in scan["series"] if s["role"] in ("dwi", "adc", "flair")}
    assert any(s["role"] == "b0" and s["b"] == 0 for s in scan["series"])
    assert set(roles) == {"dwi", "adc", "flair"}
    assert next(s for s in scan["series"] if s["uid"] == roles["dwi"])["b"] == 1000
    assert scan["patient"]["last_name"] == "FANTOME" and scan["patient"]["exam_date"] == "2026-11-02"
    r = c.post(f"/api/patients/{pid}/exams/dicom", headers=doc, json={"upload": scan["upload"], "roles": roles})
    assert r.status_code == 409 and "FANTOME" in r.json()["detail"]          # DICOM identity differs from the patient
    r = c.post(f"/api/patients/{pid}/exams/dicom", headers=doc, json={"upload": scan["upload"], "roles": roles, "confirm_identity": True})
    assert r.status_code == 200, r.text
    e = r.json()
    assert e["source"] == "dicom" and e["field_t"] == 3.0 and set(e["files"]) == {"dwi", "adc", "flair"}
    # the reconstructed DWI has the geometry of the original volume
    from strokecad.settings import settings
    folder = [d for d in os.listdir(os.path.join(settings.data_dir, "patients", str(pid)))][0]
    img = sitk.ReadImage(os.path.join(settings.data_dir, "patients", str(pid), folder, "dwi.nii.gz"))
    assert img.GetSize() == (192, 192, 28)
    assert np.allclose(img.GetSpacing(), (1.2, 1.2, 5.0), atol=1e-3)
    assert np.allclose(img.GetDirection(), (-1, 0, 0, 0, -1, 0, 0, 0, 1), atol=1e-6)


def test_security_and_integrity(env):
    c, ph = env
    from strokecad.settings import settings
    # 1. no file outside the front-end folder is served
    os.makedirs(settings.frontend_dir, exist_ok=True)
    open(os.path.join(settings.frontend_dir, "index.html"), "w").write("<html>ok</html>")
    db_path = os.path.join(settings.data_dir, "strokecad.db")
    for url in ("/" + db_path, "//" + db_path.lstrip("/"), "/../../" + db_path, "/%2e%2e/%2e%2e" + db_path):
        r = c.get(url)
        assert b"SQLite" not in r.content[:16], url
    # 2. tokens are not stored in clear
    adm = login(c, "admin", "admin-nouveau")
    import sqlite3
    raw = adm["Authorization"].split()[1]
    rows = [r[0] for r in sqlite3.connect(db_path).execute("select token from tokens")]
    assert raw not in rows
    # 3. changing a password closes the other sessions
    d1 = login(c, "dr.test", "motdepasse1b")
    d2 = login(c, "dr.test", "motdepasse1b")
    assert c.post("/api/auth/password", headers=d1, json={"old": "motdepasse1b", "new": "motdepasse1c"}).status_code == 200
    assert c.get("/api/auth/me", headers=d2).status_code == 401
    assert c.get("/api/auth/me", headers=d1).status_code == 200
    # 4. the last active administrator cannot be demoted, roles are validated
    me = c.get("/api/auth/me", headers=adm).json()
    assert c.put(f"/api/users/{me['id']}", headers=adm, json={"role": "medecin"}).status_code == 409
    assert c.put(f"/api/users/{me['id']}", headers=adm, json={"role": "chef"}).status_code == 400
    # 5. 4D NIfTI rejected
    pid = c.post("/api/patients", headers=d1, json={"last_name": "Controle"}).json()["id"]
    v = sitk.ReadImage(os.path.join(ph, "dwi.nii.gz"))
    v4 = sitk.JoinSeries([v, v])
    p4 = os.path.join(os.path.dirname(ph), "dwi4d.nii.gz")
    sitk.WriteImage(v4, p4)
    files = {"dwi": ("d.nii.gz", open(p4, "rb")), "adc": ("a.nii.gz", open(os.path.join(ph, "adc.nii.gz"), "rb"))}
    r = c.post(f"/api/patients/{pid}/exams", headers=d1, files=files)
    assert r.status_code == 400 and "4D" in r.json()["detail"]
    # 6. a mask whose header does not match the DWI makes the analysis fail instead of reporting "no lesion"
    m = sitk.ReadImage(os.path.join(ph, "mask.nii.gz"))
    m.SetOrigin((5000, 5000, 5000))
    pm = os.path.join(os.path.dirname(ph), "mask_bad.nii.gz")
    sitk.WriteImage(m, pm)
    files = {k: (f"{k}.nii.gz", open(f, "rb")) for k, f in (("dwi", os.path.join(ph, "dwi.nii.gz")),
                                                             ("adc", os.path.join(ph, "adc.nii.gz")), ("mask", pm))}
    eid = c.post(f"/api/patients/{pid}/exams", headers=d1, files=files).json()["id"]
    aid = c.post(f"/api/exams/{eid}/analyses", headers=d1, json={"mode": "masque"}).json()["id"]
    for _ in range(200):
        a = c.get(f"/api/analyses/{aid}", headers=d1).json()
        if a["status"] in ("done", "error"):
            break
        time.sleep(0.3)
    assert a["status"] == "error" and "masque importé" in a["message"]


def test_signed_report_frozen_and_markup(env):
    c, ph = env
    doc = login(c, "dr.test", "motdepasse1c")
    pid = c.post("/api/patients", headers=doc, json={"last_name": "Gel"}).json()["id"]
    files = {k: (f"{k}.nii.gz", open(os.path.join(ph, f), "rb")) for k, f in (("dwi", "dwi.nii.gz"), ("adc", "adc.nii.gz"), ("mask", "pred_sim.nii.gz"))}
    eid = c.post(f"/api/patients/{pid}/exams", headers=doc, files=files).json()["id"]
    aid = c.post(f"/api/exams/{eid}/analyses", headers=doc, json={"mode": "masque"}).json()["id"]
    for _ in range(300):
        a = c.get(f"/api/analyses/{aid}", headers=doc).json()
        if a["status"] in ("done", "error"):
            break
        time.sleep(0.3)
    # unbalanced markup in the comment must not break the report
    r = c.post(f"/api/analyses/{aid}/save", headers=doc, json={"comment": "x <b>y & <font color='white'>caché"})
    assert c.get(f"/api/analyses/{aid}/report.pdf", headers=doc).status_code == 200
    c.post(f"/api/analyses/{aid}/validate", headers=doc, json={"password": "motdepasse1c", "qc_ack": True})
    r1 = c.get(f"/api/analyses/{aid}/report.pdf", headers=doc).content
    c.put(f"/api/patients/{pid}", headers=doc, json={"last_name": "Renommé"})
    r2 = c.get(f"/api/analyses/{aid}/report.pdf", headers=doc).content
    assert r1 == r2                                  # the signed report is not rebuilt
    assert c.put(f"/api/exams/{eid}", headers=doc, json={"exam_date": "2020-01-01"}).status_code == 409
    r = c.get(f"/api/analyses/{aid}/mask.nii.gz", headers=doc)
    assert "valide" in r.headers["content-disposition"]


def test_dicom_directions(tmp_path):
    """Three b1000 directions in one series: split by direction when the tag exists, refused when it does not."""
    import make_dicom_phantom as mdp, make_phantom
    from strokecad import dicom as dcm
    ph = make_phantom.make(str(tmp_path / "ph"), seed=7)
    dwi = sitk.ReadImage(os.path.join(ph, "dwi.nii.gz"))
    for case, with_dir in (("avec", True), ("sans", False)):
        base = str(tmp_path / case)
        for i, g in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 1))):
            mdp.write_series(dwi, base, "1.2.9", "ep2d_diff 3dir", 7, "DIFFUSION", b=1000, start=100 * i,
                             tags_extra={"0018|9089": "\\".join(map(str, g))} if with_dir else {})
        vols = dcm.scan(base)
        if with_dir:
            assert len(vols) == 3 and all(v["n_slices"] == 28 and v["problem"] is None for v in vols)
        else:
            assert len(vols) == 1 and vols[0]["n_slices"] == 84 and vols[0]["problem"] and vols[0]["role"] is None


def test_qc_thresholds():
    from strokecad.engine import qc as qcm
    geo = {"size": [128, 128, 25], "spacing": [1.8, 1.8, 5.0], "orientation": "LPS"}
    cov = {"adc": 1.0, "flair": 0.99, "flair_metric": -0.8}
    case = {"brain_ml": 1300.0, "edge_slice_frac": [0.3, 0.1], "reg_metric": -0.50, "mirror_angle_deg": 6.0,
            "mirror_corr": 0.9, "flair_brain_dice": 0.9}
    model = {"orientation": "LPS", "channels": ["DWI", "ADC", "FLAIR"]}
    st = lambda q: {it["id"]: it["status"] for it in q}                       # noqa: E731
    ok = st(qcm.build(geo, cov, case, model, ["DWI", "ADC", "FLAIR"], {"validated_for_model": True}))
    assert ok == {"dwi": "info", "adc": "ok", "flair": "ok", "orient": "info", "brain": "ok", "mirror": "ok"}
    bad = st(qcm.build({**geo, "spacing": [1.8, 1.8, 7.0]}, {"adc": 0.85, "flair": None}, {**case, "reg_metric": -0.35,
                       "brain_ml": 500.0, "edge_slice_frac": [0.9, 0.1]}, {**model, "orientation": None}, ["DWI", "ADC"],
                       {"validated_for_model": False}))
    assert bad == {"dwi": "attention", "adc": "attention", "flair": "attention", "orient": "attention",
                   "brain": "attention", "mirror": "attention", "filter": "attention"}
    tilt = st(qcm.build(geo, cov, {**case, "mirror_angle_deg": 30.0}, model, [], None))
    assert tilt["mirror"] == "attention"
    flair = st(qcm.build(geo, cov, {**case, "flair_brain_dice": 0.6}, model, [], None))
    assert flair["flair"] == "attention"


def test_qc_tilted_head(tmp_path):
    """A head tilted by 14 degrees: the paper's mirror registration stops early and the convergence check flags it."""
    import SimpleITK as sitk
    import make_phantom
    from strokecad.engine import qc as qcm, symmetry as sy
    ph = make_phantom.make(str(tmp_path / "ph"), seed=5, side="G")
    im = sitk.ReadImage(os.path.join(ph, "dwi.nii.gz"), sitk.sitkFloat32)
    adc = sitk.ReadImage(os.path.join(ph, "adc.nii.gz"), sitk.sitkFloat32)
    ctr = im.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2 for s in im.GetSize()])
    tr = sitk.Euler3DTransform(ctr, 0, 0, np.radians(14), (0, 0, 0))
    pred = sitk.Image(im.GetSize(), sitk.sitkUInt8)
    pred.CopyInformation(im)
    _, info, _ = sy.analyse(pred, sitk.Resample(im, im, tr, sitk.sitkLinear, 0.0), sitk.Resample(adc, adc, tr, sitk.sitkLinear, 0.0))
    assert info["mirror_conv_rot_deg"] > qcm.MIRROR_CONV_DEG and info["mirror_conv_gain"] > 0
    q = qcm.build({"size": list(im.GetSize()), "spacing": list(im.GetSpacing()), "orientation": "RAS"},
                  {"adc": 1.0, "flair": None}, info, None, ["DWI", "ADC"], None)
    m = next(it for it in q if it["id"] == "mirror")
    assert m["status"] == "attention" and "non convergé" in m["msg"]["fr"]


def test_qc_ack_not_kept_when_signing_fails(env, monkeypatch):
    c, ph = env
    doc = login(c, "dr.test", "motdepasse1c")
    pid = c.post("/api/patients", headers=doc, json={"last_name": "Echec"}).json()["id"]
    files = {k: (f"{k}.nii.gz", open(os.path.join(ph, f), "rb")) for k, f in (("dwi", "dwi.nii.gz"), ("adc", "adc.nii.gz"), ("mask", "pred_sim.nii.gz"))}
    eid = c.post(f"/api/patients/{pid}/exams", headers=doc, files=files).json()["id"]
    aid = c.post(f"/api/exams/{eid}/analyses", headers=doc, json={"mode": "masque"}).json()["id"]
    for _ in range(300):
        if c.get(f"/api/analyses/{aid}", headers=doc).json()["status"] in ("done", "error"):
            break
        time.sleep(0.3)
    from strokecad import app as appmod

    def boom(*a, **k):
        raise RuntimeError("pdf")
    monkeypatch.setattr(appmod.rep, "build", boom)
    try:
        c.post(f"/api/analyses/{aid}/validate", headers=doc, json={"password": "motdepasse1c", "qc_ack": True})
    except RuntimeError:
        pass
    a = c.get(f"/api/analyses/{aid}", headers=doc).json()
    assert a["state"] != "valide" and "qc_ack" not in a["result"]


def test_languages(env):
    """English is the default language; French on request (X-Lang header, user setting); stored messages bilingual."""
    c, ph = env
    r = c.post("/api/auth/login", json={"username": "nobody", "password": "x"})
    assert r.status_code == 401 and r.json()["detail"] == "wrong username or password"
    r = c.post("/api/auth/login", headers={"X-Lang": "fr"}, json={"username": "nobody", "password": "x"})
    assert r.json()["detail"] == "identifiant ou mot de passe incorrect"
    adm = login(c, "admin", "admin-nouveau")
    c.post("/api/users", headers=adm, json={"username": "dr.en", "full_name": "Dr En", "role": "medecin", "password": "motdepasse9"})
    u = c.post("/api/auth/login", json={"username": "dr.en", "password": "motdepasse9"}).json()["user"]
    assert u["lang"] == "en"
    doc = login(c, "dr.test", "motdepasse1c")
    pid = c.post("/api/patients", headers=doc, json={"last_name": "Langue"}).json()["id"]
    files = {k: (f"{k}.nii.gz", open(os.path.join(ph, f), "rb")) for k, f in (("dwi", "dwi.nii.gz"), ("adc", "adc.nii.gz"), ("mask", "pred_sim.nii.gz"))}
    eid = c.post(f"/api/patients/{pid}/exams", headers=doc, files=files).json()["id"]
    aid = c.post(f"/api/exams/{eid}/analyses", headers=doc, json={"mode": "masque"}).json()["id"]
    for _ in range(300):
        a = c.get(f"/api/analyses/{aid}", headers=doc).json()
        if a["status"] in ("done", "error"):
            break
        time.sleep(0.3)
    assert json.loads(a["message"]) == {"fr": "terminée", "en": "finished"}
    assert all(set(st["msg"]) == {"fr", "en"} and st["msg"]["en"] for st in a["result"]["steps"])
    en = c.get(f"/api/analyses/{aid}/report.pdf", headers=doc)
    assert en.status_code == 200 and en.content[:4] == b"%PDF"
