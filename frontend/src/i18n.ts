import { createContext, useContext } from 'react'

export type Lang = 'fr' | 'en'

const fr = {
  app: 'StrokeCAD', tagline: 'Analyse IRM de l’AVC ischémique',
  login: 'Se connecter', username: 'Identifiant', password: 'Mot de passe', logout: 'Se déconnecter',
  patients: 'Patients', admin: 'Administration', search: 'Rechercher un nom, un CIN ou un IPP', newPatient: 'Nouveau patient',
  lastName: 'Nom', firstName: 'Prénom', cin: 'CIN', ipp: 'IPP', birth: 'Date de naissance', sex: 'Sexe', notes: 'Notes',
  exams: 'Examens', noPatients: 'Aucun patient. Créez le premier patient pour importer un examen.',
  noExams: 'Aucun examen. Importez les séquences DWI et ADC (et FLAIR si disponible).',
  importExam: 'Importer un examen', fromNifti: 'Fichiers NIfTI', fromDicom: 'Archive DICOM (ZIP)', create: 'Créer', cancel: 'Annuler', save: 'Enregistrer',
  examDate: 'Date de l’examen', onset: 'Délai depuis les symptômes (h)', onsetUnknown: 'Début inconnu (réveil)',
  dwi: 'DWI b1000', adc: 'ADC', flair: 'FLAIR', mask: 'Masque de lésion (facultatif)', maskShort: 'masque', optional: 'facultatif',
  scanSeries: 'Lire l’archive', seriesFound: 'Séries trouvées : vérifiez le rôle de chaque série.', role: 'Rôle', series: 'Série', dicomIdentity: 'Identité lue dans le DICOM', unusable: 'inutilisable', confirmIdentity: 'J’ai vérifié : ces images appartiennent bien à ce patient', none: '—',
  analyse: 'Lancer l’analyse', analyses: 'Analyses', mode: 'Segmentation', modeAuto: 'Automatique (modèle d’IA)', modeMask: 'Masque importé',
  tta: 'Augmentation par miroirs (plus lent, conforme à la validation)', folds: 'Folds', foldsAll: 'Les {n} (ensemble, recommandé)', foldsOne: '1 seul (plus rapide)', foldsN: 'Les {n} premiers', foldsNote: 'Moins de folds : analyse plus rapide, mais différente de la configuration par défaut (ensemble de tous les folds). Le rapport indique les folds utilisés.', symFilter: 'Filtre de faux positifs par symétrie', useFlair: 'Utiliser la FLAIR',
  queued: 'en attente', running: 'en cours', done: 'terminée', error: 'échec', open: 'Ouvrir',
  brouillon: 'Brouillon', enregistre: 'Enregistré', valide: 'Validé',
  lesions: 'Lésions', retained: 'retenues', total: 'Volume total', largest: 'Plus grande', side: 'Côté', G: 'gauche', D: 'droite',
  slices: 'coupes', keep: 'Retenir', reject: 'Rejeter', byFilter: 'rejetée par le filtre', byDoctor: 'décision du médecin',
  protectedLbl: 'protégée', score: 'score', rADC: 'ADC/miroir', rFLAIR: 'FLAIR/miroir',
  saveDraft: 'Enregistrer', validate: 'Valider et signer', report: 'Rapport PDF', exportMask: 'Exporter le masque',
  comment: 'Commentaire du médecin', signTitle: 'Signature de la validation', signHelp: 'Confirmez avec votre mot de passe. Une analyse validée ne peut plus être modifiée.',
  sign: 'Signer', validatedBy: 'Validé par', mirror: 'Région miroir', opacity: 'Superposition', contrast: 'Contraste', neuro: 'Convention neurologique',
  slice: 'Coupe', method: 'Méthode', modelMissing: 'Aucun modèle de segmentation installé : seule l’analyse d’un masque importé est possible. Voir docs/MODELS.md.',
  users: 'Utilisateurs', audit: 'Journal', system: 'Système', newUser: 'Nouvel utilisateur', fullName: 'Nom complet',
  roleAdmin: 'administrateur', roleMed: 'médecin', roleManip: 'manipulateur', active: 'actif',
  changePw: 'Changer le mot de passe', oldPw: 'Mot de passe actuel', newPw: 'Nouveau mot de passe (8 caractères minimum)', mustChange: 'Choisissez un nouveau mot de passe avant de continuer.',
  noLesion: 'Aucune lésion retenue', mirrorHelp: 'Pointillés : région controlatérale à laquelle la lésion sélectionnée est comparée.',
  filterNote: 'Les composantes rejetées par le filtre restent visibles (pointillés bleus) et peuvent être retenues par le médecin.',
  disclaimer: 'Outil d’aide à l’analyse issu de la recherche, non marqué CE. Les résultats doivent être vérifiés par un médecin.',
  edit: 'Modifier', back: 'Retour', model: 'Modèle', modelInputs: 'Séquences utilisées par le modèle', licence: 'licence',
  filterNotValidated: 'Le filtre de symétrie a été appris et validé sur les prédictions du nnU-Net ISLES-2022 du groupe ; pour ce modèle, ses propositions ne sont pas validées (désactivé par défaut).', deleteLbl: 'Supprimer', confirmDelete: 'Supprimer définitivement ?', regMetric: 'Recalage miroir',
  progress: 'Progression', steps: 'Étapes', lang: 'English', loading: 'Chargement…',
  tabRead: 'Lecture', tabQc: 'Contrôle du prétraitement', qcTitle: 'Contrôle du prétraitement',
  qcIntro: 'Chaque étape du prétraitement est mesurée automatiquement. Les points « à vérifier » doivent être regardés sur les images de contrôle avant la signature.',
  qcOk: 'conforme', qcAtt: 'à vérifier', qcInfo: 'information', qcShow: 'Voir les images',
  qcPairAdc: 'DWI / ADC', qcPairFlair: 'DWI / FLAIR', qcPairMirror: 'DWI / miroir', qcPairBrain: 'Masque cérébral',
  qcBlend: 'Fondu', qcChecker: 'Damier', qcColor: 'Couleurs', qcMix: 'Mélange', qcTile: 'Case', qcMid: 'Plan médian',
  qcHelpBlend: 'Faites varier le mélange : les structures doivent rester immobiles.',
  qcHelpChecker: 'Les contours doivent se prolonger sans décalage d’une case à l’autre.',
  qcHelpColor: 'DWI en vert, autre image en magenta : les structures bien alignées paraissent grises, un décalage fait apparaître des liserés colorés.',
  qcHelpMirror: 'L’image retournée et recalée doit se superposer à la DWI ; le plan médian estimé (pointillés jaunes) doit suivre la scissure interhémisphérique.',
  qcHelpBrain: 'Le contour bleu doit suivre le cerveau ; les mesures de position et de distance au bord en dépendent.',
  qcLegacy: 'Analyse réalisée avec une version antérieure à 0.3 : relancez l’analyse pour obtenir le contrôle du prétraitement.',
  qcBanner: (n: number) => `${n} point${n > 1 ? 's' : ''} du contrôle du prétraitement à vérifier`,
  qcAck: (n: number) => `J’ai vérifié sur les images de contrôle ${n > 1 ? `les ${n} points signalés` : 'le point signalé'} du prétraitement`,
  qcAcked: (who: string) => `Points signalés vérifiés par ${who} avant la signature`,
  qcBadge: (n: number) => `${n} à vérifier`, qcSeeSteps: 'Journal de l’analyse',
}
const en: typeof fr = {
  app: 'StrokeCAD', tagline: 'Ischaemic stroke MRI analysis',
  login: 'Sign in', username: 'Username', password: 'Password', logout: 'Sign out',
  patients: 'Patients', admin: 'Administration', search: 'Search a name, national ID or hospital ID', newPatient: 'New patient',
  lastName: 'Last name', firstName: 'First name', cin: 'National ID', ipp: 'Hospital ID', birth: 'Birth date', sex: 'Sex', notes: 'Notes',
  exams: 'Examinations', noPatients: 'No patients yet. Create the first patient to import an examination.',
  noExams: 'No examination. Import the DWI and ADC sequences (and FLAIR if available).',
  importExam: 'Import an examination', fromNifti: 'NIfTI files', fromDicom: 'DICOM archive (ZIP)', create: 'Create', cancel: 'Cancel', save: 'Save',
  examDate: 'Examination date', onset: 'Time since symptom onset (h)', onsetUnknown: 'Unknown onset (wake-up)',
  dwi: 'DWI b1000', adc: 'ADC', flair: 'FLAIR', mask: 'Lesion mask (optional)', maskShort: 'mask', optional: 'optional',
  scanSeries: 'Read the archive', seriesFound: 'Series found: check the role of each series.', role: 'Role', series: 'Series', dicomIdentity: 'Identity read from DICOM', unusable: 'unusable', confirmIdentity: 'I have checked: these images belong to this patient', none: '—',
  analyse: 'Run the analysis', analyses: 'Analyses', mode: 'Segmentation', modeAuto: 'Automatic (AI model)', modeMask: 'Imported mask',
  tta: 'Mirroring augmentation (slower, as validated)', folds: 'Folds', foldsAll: 'All {n} (ensemble, recommended)', foldsOne: 'Only 1 (fastest)', foldsN: 'First {n}', foldsNote: 'Fewer folds: faster analysis, but different from the default configuration (ensemble of all folds). The report states the folds used.', symFilter: 'Symmetry-based false-positive filter', useFlair: 'Use FLAIR',
  queued: 'queued', running: 'running', done: 'finished', error: 'failed', open: 'Open',
  brouillon: 'Draft', enregistre: 'Saved', valide: 'Validated',
  lesions: 'Lesions', retained: 'retained', total: 'Total volume', largest: 'Largest', side: 'Side', G: 'left', D: 'right',
  slices: 'slices', keep: 'Retain', reject: 'Reject', byFilter: 'rejected by the filter', byDoctor: 'physician’s decision',
  protectedLbl: 'protected', score: 'score', rADC: 'ADC/mirror', rFLAIR: 'FLAIR/mirror',
  saveDraft: 'Save', validate: 'Validate and sign', report: 'PDF report', exportMask: 'Export the mask',
  comment: 'Physician’s comment', signTitle: 'Sign the validation', signHelp: 'Confirm with your password. A validated analysis can no longer be changed.',
  sign: 'Sign', validatedBy: 'Validated by', mirror: 'Mirror region', opacity: 'Overlay', contrast: 'Contrast', neuro: 'Neurological convention',
  slice: 'Slice', method: 'Method', modelMissing: 'No segmentation model installed: only an imported mask can be analysed. See docs/MODELS.md.',
  users: 'Users', audit: 'Log', system: 'System', newUser: 'New user', fullName: 'Full name',
  roleAdmin: 'administrator', roleMed: 'physician', roleManip: 'technician', active: 'active',
  changePw: 'Change password', oldPw: 'Current password', newPw: 'New password (at least 8 characters)', mustChange: 'Choose a new password before continuing.',
  noLesion: 'No retained lesion', mirrorHelp: 'Dashed: contralateral region the selected lesion is compared with.',
  filterNote: 'Components rejected by the filter stay visible (dashed blue) and can be retained by the physician.',
  disclaimer: 'Research-based analysis aid, not CE-marked. Results must be checked by a physician.',
  edit: 'Edit', back: 'Back', model: 'Model', modelInputs: 'Sequences used by the model', licence: 'licence',
  filterNotValidated: 'The symmetry filter was trained and validated on the predictions of the group’s ISLES-2022 nnU-Net; for this model its proposals are not validated (off by default).', deleteLbl: 'Delete', confirmDelete: 'Delete permanently?', regMetric: 'Mirror registration',
  progress: 'Progress', steps: 'Steps', lang: 'Français', loading: 'Loading…',
  tabRead: 'Reading', tabQc: 'Preprocessing control', qcTitle: 'Preprocessing control',
  qcIntro: 'Each preprocessing step is measured automatically. Points marked “to check” must be looked at on the control images before signing.',
  qcOk: 'within range', qcAtt: 'to check', qcInfo: 'information', qcShow: 'Show images',
  qcPairAdc: 'DWI / ADC', qcPairFlair: 'DWI / FLAIR', qcPairMirror: 'DWI / mirror', qcPairBrain: 'Brain mask',
  qcBlend: 'Blend', qcChecker: 'Checkerboard', qcColor: 'Colours', qcMix: 'Mix', qcTile: 'Tile', qcMid: 'Mid-plane',
  qcHelpBlend: 'Move the mix slider: structures must stay still.',
  qcHelpChecker: 'Edges must continue without a step from one tile to the next.',
  qcHelpColor: 'DWI in green, other image in magenta: well-aligned structures look grey, misalignment shows coloured fringes.',
  qcHelpMirror: 'The flipped, registered image must overlay the DWI; the estimated mid-sagittal plane (dashed yellow) must follow the interhemispheric fissure.',
  qcHelpBrain: 'The blue outline must follow the brain; position and distance-to-edge measures depend on it.',
  qcLegacy: 'Analysis run with a version older than 0.3: run it again to get the preprocessing control.',
  qcBanner: (n: number) => `${n} preprocessing control point${n > 1 ? 's' : ''} to check`,
  qcAck: (n: number) => `I have checked the ${n > 1 ? `${n} flagged preprocessing points` : 'flagged preprocessing point'} on the control images`,
  qcAcked: (who: string) => `Flagged points checked by ${who} before signing`,
  qcBadge: (n: number) => `${n} to check`, qcSeeSteps: 'Analysis log',
}
export const dict = { fr, en }
export type Dict = typeof fr
export const LangCtx = createContext<{ t: Dict; lang: Lang; setLang: (l: Lang) => void }>({ t: en, lang: 'en', setLang: () => {} })

/** Text of a server message in the interface language: bilingual {fr, en} object, the same encoded as JSON (stored
 *  analysis messages) or plain text (older records). */
export function tx(m: any, lang: Lang): string {
  if (m == null) return ''
  if (typeof m === 'string' && m.startsWith('{"fr"')) { try { m = JSON.parse(m) } catch { return m } }
  if (typeof m === 'object') return m[lang] || m.en || m.fr || ''
  return String(m)
}

/** Audit actions are recorded in French; shown translated in the English interface. */
const AUDIT_EN: Record<string, string> = {
  'analyse enregistrée': 'analysis saved', 'analyse lancée': 'analysis started', 'analyse supprimée': 'analysis deleted',
  'analyse validée (signée)': 'analysis validated (signed)', 'connexion': 'sign-in',
  'contrôle du prétraitement vérifié': 'preprocessing control checked', 'décision lésion': 'lesion decision',
  'examen importé (DICOM)': 'examination imported (DICOM)', 'examen importé (NIfTI)': 'examination imported (NIfTI)',
  'examen modifié': 'examination edited', 'examen supprimé': 'examination deleted', 'masque exporté': 'mask exported',
  'mot de passe modifié': 'password changed', 'patient créé': 'patient created', 'patient modifié': 'patient edited',
  'patient supprimé': 'patient deleted', 'rapport généré': 'report generated', 'utilisateur créé': 'user created',
  'utilisateur modifié': 'user edited',
}
export const auditAction = (a: string, lang: Lang) => (lang === 'en' ? AUDIT_EN[a] || a : a)
export const useT = () => useContext(LangCtx)
