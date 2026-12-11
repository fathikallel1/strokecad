"""PDF report (French or English), with key images. Draft reports carry a BROUILLON / DRAFT watermark."""
from __future__ import annotations

import datetime as dt
import io
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image, ImageDraw
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .settings import VERSION, settings

T = {
    "fr": {"title": "Rapport d'analyse IRM de l'AVC ischémique", "patient": "Patient", "exam": "Examen",
           "name": "Nom", "cin": "CIN", "ipp": "IPP", "birth": "Naissance", "sex": "Sexe", "date": "Date de l'examen",
           "onset": "Délai depuis les symptômes", "unknown": "inconnu", "scanner": "Machine",
           "method": "Méthode", "results": "Résultats", "lesions": "Lésions retenues", "total": "Volume total",
           "largest": "Plus grande lésion", "side": "Côté", "n": "N°", "vol": "Volume (mL)", "slices": "Coupes",
           "radc": "ADC rel. (vs miroir)", "rflair": "FLAIR rel. (vs miroir)", "decision": "Décision",
           "kept": "retenue", "rej_f": "rejetée (filtre)", "rej_m": "rejetée (médecin)", "add_m": "retenue (médecin)",
           "G": "gauche", "D": "droite", "images": "Images clés (DWI b1000, convention radiologique)",
           "status": "Statut", "draft": "BROUILLON — non validé", "saved": "Enregistré — non validé",
           "valid": "Validé par {who} le {when}", "comment": "Commentaire du médecin",
           "disclaimer": "Outil d'aide à l'analyse issu de la recherche, non marqué CE. Les volumes et lésions proposés "
                         "doivent être vérifiés par un médecin et ne remplacent pas l'interprétation radiologique. Les "
                         "rapports FLAIR/miroir sont indicatifs et non validés cliniquement.",
           "seg_auto": "Segmentation automatique : {name} ({engine}, exécuté en ONNX) ; séquences utilisées : {inputs} ; ensemble de {k} modèle(s){tta}.{src}",
           "src": " Source : {source}{lic}.", "lic": ", licence {license}",
           "filter_nv": "Ce filtre a été appris et validé sur les prédictions du nnU-Net ISLES-2022 du groupe ; pour ce modèle, ses propositions ne sont pas validées.",
           "no_flair": "FLAIR absente : le canal FLAIR a été mis à zéro, configuration non évaluée lors de la validation.",
           "tta": ", miroirs", "seg_mask": "Masque de lésion importé.",
           "filter": "Filtre de faux positifs par comparaison controlatérale (classifieur Clf-sym) : {n} composante(s) "
                     "proposée(s) au rejet, toutes soumises au médecin.",
           "none": "Aucune lésion retenue.", "generated": "Généré par StrokeCAD {v} le {d}",
           "qc": "Contrôle du prétraitement", "qc_step": "Étape", "qc_status": "État", "qc_value": "Mesures",
           "qc_ok": "conforme", "qc_att": "à vérifier", "qc_info": "information",
           "qc_ack": "{n} point(s) signalé(s), vérifié(s) sur les images de contrôle par {who} avant la signature.",
           "qc_open": "{n} point(s) à vérifier sur les images de contrôle avant la signature."},
    "en": {"title": "Ischaemic stroke MRI analysis report", "patient": "Patient", "exam": "Examination",
           "name": "Name", "cin": "National ID", "ipp": "Hospital ID", "birth": "Birth date", "sex": "Sex",
           "date": "Examination date", "onset": "Time since symptom onset", "unknown": "unknown", "scanner": "Scanner",
           "method": "Method", "results": "Results", "lesions": "Retained lesions", "total": "Total volume",
           "largest": "Largest lesion", "side": "Side", "n": "No.", "vol": "Volume (mL)", "slices": "Slices",
           "radc": "Rel. ADC (vs mirror)", "rflair": "Rel. FLAIR (vs mirror)", "decision": "Decision",
           "kept": "retained", "rej_f": "rejected (filter)", "rej_m": "rejected (physician)", "add_m": "retained (physician)",
           "G": "left", "D": "right", "images": "Key images (DWI b1000, radiological convention)",
           "status": "Status", "draft": "DRAFT — not validated", "saved": "Saved — not validated",
           "valid": "Validated by {who} on {when}", "comment": "Physician's comment",
           "disclaimer": "Research-based analysis aid, not CE-marked. Proposed volumes and lesions must be checked by a "
                         "physician and do not replace radiological interpretation. FLAIR/mirror ratios are indicative and "
                         "not clinically validated.",
           "seg_auto": "Automatic segmentation: {name} ({engine}, run with ONNX); sequences used: {inputs}; ensemble of {k} model(s){tta}.{src}",
           "src": " Source: {source}{lic}.", "lic": ", licence {license}",
           "filter_nv": "This filter was trained and validated on the predictions of the group's ISLES-2022 nnU-Net; for this model its proposals are not validated.",
           "no_flair": "FLAIR missing: the FLAIR channel was set to zero, a configuration not evaluated during validation.",
           "tta": ", mirroring", "seg_mask": "Imported lesion mask.",
           "filter": "False-positive filter by contralateral comparison (Clf-sym classifier): {n} component(s) proposed "
                     "for rejection, all submitted to the physician.",
           "none": "No lesion retained.", "generated": "Generated by StrokeCAD {v} on {d}",
           "qc": "Preprocessing control", "qc_step": "Step", "qc_status": "Status", "qc_value": "Measures",
           "qc_ok": "within range", "qc_att": "to check", "qc_info": "information",
           "qc_ack": "{n} flagged point(s), checked on the control images by {who} before signing.",
           "qc_open": "{n} point(s) to check on the control images before signing."},
}


def _local(d):
    """Database times are naive UTC; reports show local time."""
    return d.replace(tzinfo=dt.timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M") if d else ""


def _ml(v):
    return f"{v:.3f}" if v < 0.1 else f"{v:.2f}"


def display_slices(npz, comps, max_images=4):
    """PNG images of the axial slices with the largest retained lesion area (radiological convention)."""
    dwi, lab = npz["dwi"], npz["lab"]
    kept = {c["comp"] for c in comps if c["kept"]}
    rej = {c["comp"] for c in comps if not c["kept"]}
    area = np.array([np.isin(lab[z], list(kept)).sum() if kept else 0 for z in range(lab.shape[0])])
    order = [int(z) for z in np.argsort(-area) if area[z] > 0][:max_images]
    if not order:
        order = [lab.shape[0] // 2]
    sp = npz["spacing"]
    out = []
    for z in sorted(order):
        img = dwi[z][::-1, ::-1]
        L = lab[z][::-1, ::-1]
        rgb = np.stack([img] * 3, -1).astype(np.uint8)
        k = np.isin(L, list(kept)) if kept else np.zeros_like(L, bool)
        r = np.isin(L, list(rej)) if rej else np.zeros_like(L, bool)
        rgb[k] = (0.45 * rgb[k] + 0.55 * np.array([230, 40, 40])).astype(np.uint8)
        rgb[r] = (0.6 * rgb[r] + 0.4 * np.array([90, 160, 255])).astype(np.uint8)
        im = Image.fromarray(rgb)
        h, w = L.shape
        im = im.resize((int(w * sp[0] / min(sp[:2]) * 2), int(h * sp[1] / min(sp[:2]) * 2)), Image.NEAREST)
        d = ImageDraw.Draw(im)
        d.text((4, 4), f"{z + 1}", fill=(255, 255, 0))
        d.text((4, im.height // 2), "D", fill=(255, 255, 0))
        d.text((im.width - 12, im.height // 2), "G", fill=(255, 255, 0))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        buf.seek(0)
        out.append((buf, im.width, im.height))
    return out


def build(path, patient, exam, analysis, result, npz, lang="en", user_name=""):
    t = T.get(lang, T["en"])
    ss = getSampleStyleSheet()
    small = ss["BodyText"].clone("small", fontSize=8, leading=10)
    story = []
    story.append(Paragraph(t["title"], ss["Title"]))
    if settings.institution:
        story.append(Paragraph(escape(settings.institution), ss["Normal"]))
    state = analysis.state
    status = t["valid"].format(who=escape(analysis.validated_by or ""), when=_local(analysis.validated_at)) \
        if state == "valide" else (t["saved"] if state == "enregistre" else t["draft"])
    story.append(Paragraph(f"<b>{t['status']} :</b> {status}", ss["Normal"]))
    story.append(Spacer(1, 4 * mm))
    onset = t["unknown"] if exam.onset_unknown else (f"{exam.onset_hours:g} h" if exam.onset_hours is not None else "—")
    info = [[t["name"], f"{patient.last_name} {patient.first_name}", t["date"], exam.exam_date or "—"],
            [t["cin"], patient.cin or "—", t["onset"], onset],
            [t["ipp"], patient.ipp or "—", t["scanner"], " ".join(x for x in (exam.manufacturer, exam.scanner,
                                                                          f"{exam.field_t:g} T" if exam.field_t else "") if x) or "—"],
            [t["birth"], patient.birth_date or "—", t["sex"], patient.sex or "—"]]
    tb = Table(info, colWidths=[30 * mm, 55 * mm, 45 * mm, 50 * mm])
    tb.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 9), ("TEXTCOLOR", (0, 0), (0, -1), colors.grey),
                            ("TEXTCOLOR", (2, 0), (2, -1), colors.grey)]))
    story += [tb, Spacer(1, 4 * mm), Paragraph(t["method"], ss["Heading3"])]
    m = result.get("model")
    used = ", ".join(result.get("inputs", ["DWI", "ADC", "FLAIR"]))
    if m:
        src = t["src"].format(source=escape(m.get("source", "")), lic=t["lic"].format(license=escape(m["license"])) if m.get("license") else "") if m.get("source") else ""
        story.append(Paragraph(t["seg_auto"].format(name=escape(m.get("name") or "nnU-Net"), engine=escape(m.get("engine") or "nnU-Net v%s" % m.get("nnunet_version", 2)), k=len(m["folds"]),
                                                    tta=t["tta"] if m["mirroring"] else "", inputs=used, src=src), small))
    else:
        story.append(Paragraph(t["seg_mask"], small))
    if m and "FLAIR" in [c.upper() for c in m.get("channels", ["FLAIR"])] and "FLAIR" not in result.get("inputs", ["FLAIR"]):
        story.append(Paragraph(t["no_flair"], small))
    if result.get("filter"):
        story.append(Paragraph(t["filter"].format(n=sum(c.get("removed_by_filter", False) for c in result["components"])), small))
        if result["filter"].get("validated_for_model") is False:
            story.append(Paragraph(t["filter_nv"], small))
    qc = result.get("qc")
    if qc:
        story += [Spacer(1, 3 * mm), Paragraph(t["qc"], ss["Heading3"])]
        cell = small.clone("cell", fontSize=7.5, leading=9)
        lab = {"ok": t["qc_ok"], "attention": t["qc_att"], "info": t["qc_info"]}
        rows = [[t["qc_step"], t["qc_status"], t["qc_value"]]]
        style = [("FONTSIZE", (0, 0), (-1, -1), 7.5), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                 ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef5")),
                 ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#b0b8c4"))]
        for i, it in enumerate(qc, start=1):
            txt = escape(it["value"].get(lang) or it["value"].get("en", ""))
            msg = it["msg"].get(lang, "")
            if msg:
                txt += "<br/><i>" + escape(msg) + "</i>"
            rows.append([Paragraph(escape(it["step"].get(lang, "")), cell), lab.get(it["status"], it["status"]), Paragraph(txt, cell)])
            if it["status"] == "attention":
                style.append(("TEXTCOLOR", (1, i), (1, i), colors.HexColor("#a4461a")))
        tb = Table(rows, colWidths=[32 * mm, 22 * mm, 126 * mm], repeatRows=1)
        tb.setStyle(TableStyle(style))
        story.append(tb)
        n_att = sum(it["status"] == "attention" for it in qc)
        ack = result.get("qc_ack")
        if n_att and ack:
            story.append(Paragraph(t["qc_ack"].format(n=n_att, who=escape(ack.get("by", ""))), small))
        elif n_att:
            story.append(Paragraph(t["qc_open"].format(n=n_att), small))
    comps = result["components"]
    kept = [c for c in comps if c["kept"]]
    story += [Spacer(1, 3 * mm), Paragraph(t["results"], ss["Heading3"])]
    if kept:
        tot = sum(c["size_ml"] for c in kept)
        big = max(kept, key=lambda c: c["size_ml"])
        sides = ", ".join(t[s] for s in sorted({c["hemisphere"] for c in kept}))
        story.append(Paragraph(f"<b>{t['lesions']} :</b> {len(kept)} &nbsp; <b>{t['total']} :</b> {tot:.1f} mL &nbsp; "
                               f"<b>{t['largest']} :</b> {big['size_ml']:.1f} mL &nbsp; <b>{t['side']} :</b> {sides}", ss["Normal"]))
    else:
        story.append(Paragraph(t["none"], ss["Normal"]))
    rows = [[t["n"], t["vol"], t["side"], t["slices"], t["radc"], t["rflair"], t["decision"]]]
    for c in sorted(comps, key=lambda c: -c["size_ml"]):
        dec = {"auto": t["kept"], "filtre": t["rej_f"], "medecin_rejet": t["rej_m"], "medecin_garde": t["add_m"]}.get(c["decision"], c["decision"])
        rows.append([c["comp"], _ml(c["size_ml"]), t[c["hemisphere"]], f"{c['slice_range'][0] + 1}–{c['slice_range'][1] + 1}",
                     f"{c['adc_ratio_mirror']:.2f}", "—" if c.get("flair_ratio_mirror") is None else f"{c['flair_ratio_mirror']:.2f}", dec])
    if len(rows) > 1:
        tb = Table(rows, repeatRows=1)
        tb.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef5")),
                                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#b0b8c4"))]))
        story += [Spacer(1, 2 * mm), tb]
    story += [Spacer(1, 4 * mm), Paragraph(t["images"], ss["Heading3"])]
    imgs = display_slices(npz, comps)
    cells = []
    for buf, w, h in imgs:
        width = 42 * mm
        cells.append(RLImage(buf, width=width, height=width * h / w))
    if cells:
        story.append(Table([cells]))
    if analysis.comment:
        story += [Spacer(1, 3 * mm), Paragraph(f"<b>{t['comment']} :</b> {escape(analysis.comment)}", ss["Normal"])]
    story += [Spacer(1, 5 * mm), Paragraph(t["disclaimer"], small),
              Paragraph(t["generated"].format(v=VERSION, d=dt.datetime.now().strftime("%Y-%m-%d %H:%M")), small)]

    def watermark(canvas, doc):
        if state != "valide":
            canvas.saveState()
            canvas.setFont("Helvetica-Bold", 60)
            canvas.setFillColor(colors.Color(0.85, 0.2, 0.2, alpha=0.12))
            canvas.translate(A4[0] / 2, A4[1] / 2)
            canvas.rotate(35)
            canvas.drawCentredString(0, 0, "BROUILLON" if lang == "fr" else "DRAFT")
            canvas.restoreState()

    SimpleDocTemplate(path, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=14 * mm,
                      bottomMargin=14 * mm, title=t["title"]).build(story, onFirstPage=watermark, onLaterPages=watermark)
    return path
