import { FormEvent, useEffect, useState } from 'react'
import { api, fmtDate, User } from '../api'
import { useT, tx } from '../i18n'
import { PatientForm } from './Patients'

function ImportExam({ pid, onDone }: { pid: number; onDone: () => void }) {
  const { t, lang } = useT()
  const [src, setSrc] = useState<'nifti' | 'dicom'>('nifti')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const [meta, setMeta] = useState({ exam_date: '', onset_hours: '', onset_unknown: false })
  const [scan, setScan] = useState<any>(null)
  const [roles, setRoles] = useState<Record<string, string>>({})
  const [mismatch, setMismatch] = useState('')
  const [confirmId, setConfirmId] = useState(false)

  const sendNifti = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault(); setErr(''); setBusy(true)
    const fd = new FormData(e.currentTarget)
    for (const k of ['flair', 'mask']) { const f = fd.get(k) as File; if (!f || !f.name) fd.delete(k) }
    fd.set('onset_unknown', String(meta.onset_unknown))
    try { await api.post(`/api/patients/${pid}/exams`, fd); onDone() } catch (x: any) { setErr(x.message) } finally { setBusy(false) }
  }
  const readZip = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault(); setErr(''); setBusy(true)
    try {
      const r = await api.post('/api/dicom/scan', new FormData(e.currentTarget))
      setScan(r)
      const init: Record<string, string> = {}
      for (const s of r.series) if (s.role && ['dwi', 'adc', 'flair'].includes(s.role)) init[s.role] = s.uid
      setRoles(init)
      if (!meta.exam_date && r.patient.exam_date) setMeta({ ...meta, exam_date: r.patient.exam_date })
    } catch (x: any) { setErr(x.message) } finally { setBusy(false) }
  }
  const createDicom = async () => {
    setErr(''); setBusy(true)
    try {
      await api.post(`/api/patients/${pid}/exams/dicom`, { upload: scan.upload, roles, exam_date: meta.exam_date || null,
        onset_hours: meta.onset_hours ? Number(meta.onset_hours) : null, onset_unknown: meta.onset_unknown, confirm_identity: confirmId })
      onDone()
    } catch (x: any) {
      if (x.status === 409 && !confirmId) setMismatch(x.message)
      else setErr(x.message)
    } finally { setBusy(false) }
  }
  const roleOf = (uid: string) => Object.entries(roles).find(([, u]) => u === uid)?.[0] || ''
  const setRole = (uid: string, role: string) => {
    const r = Object.fromEntries(Object.entries(roles).filter(([k, u]) => u !== uid && k !== role))
    if (role) r[role] = uid
    setRoles(r)
  }
  const common = (
    <div className="grid2">
      <label className="field">{t.examDate}<input type="date" name="exam_date" value={meta.exam_date} onChange={e => setMeta({ ...meta, exam_date: e.target.value })} /></label>
      <label className="field">{t.onset}<input type="number" step="0.5" min="0" name="onset_hours" disabled={meta.onset_unknown} value={meta.onset_hours} onChange={e => setMeta({ ...meta, onset_hours: e.target.value })} /></label>
      <label className="check" style={{ alignSelf: 'end' }}><input type="checkbox" checked={meta.onset_unknown} onChange={e => setMeta({ ...meta, onset_unknown: e.target.checked, onset_hours: '' })} />{t.onsetUnknown}</label>
    </div>
  )
  return (
    <div className="panel stack">
      <div className="row"><h2 className="grow">{t.importExam}</h2>
        <div className="seg" style={{ borderColor: 'var(--line)' }}>
          {(['nifti', 'dicom'] as const).map(s => <button key={s} type="button" aria-pressed={src === s} style={{ color: 'var(--ink)' }} onClick={() => setSrc(s)}>{s === 'nifti' ? t.fromNifti : t.fromDicom}</button>)}
        </div>
      </div>
      {err && <div className="error" role="alert">{err}</div>}
      {src === 'nifti' ? (
        <form className="stack" onSubmit={sendNifti}>
          <div className="grid2">
            <label className="field">{t.dwi}<input type="file" name="dwi" accept=".nii,.gz" required /></label>
            <label className="field">{t.adc}<input type="file" name="adc" accept=".nii,.gz" required /></label>
            <label className="field">{t.flair} ({t.optional})<input type="file" name="flair" accept=".nii,.gz" /></label>
            <label className="field">{t.mask}<input type="file" name="mask" accept=".nii,.gz" /></label>
          </div>
          {common}
          <div className="row"><button className="btn primary" disabled={busy}>{t.importExam}</button></div>
        </form>
      ) : !scan ? (
        <form className="stack" onSubmit={readZip}>
          <label className="field">{t.fromDicom}<input type="file" name="archive" accept=".zip" required /></label>
          <div className="row"><button className="btn primary" disabled={busy}>{busy ? t.loading : t.scanSeries}</button></div>
        </form>
      ) : (
        <div className="stack">
          <p className="note">{t.dicomIdentity} : <strong>{scan.patient.last_name} {scan.patient.first_name}</strong>
            {scan.patient.ipp ? ` · ${scan.patient.ipp}` : ''}{scan.patient.birth_date ? ` · ${scan.patient.birth_date}` : ''}{scan.patient.exam_date ? ` · ${t.examDate} ${scan.patient.exam_date}` : ''}</p>
          <p>{t.seriesFound}</p>
          <table className="list"><thead><tr><th>#</th><th>{t.series}</th><th>b</th><th>{t.slices}</th><th>{t.role}</th></tr></thead>
            <tbody>{scan.series.map((s: any) => (
              <tr key={s.uid}><td className="num">{s.series_number}</td><td>{s.description || <span className="muted">{s.image_type}</span>}</td>
                <td className="num">{s.b ?? '—'}</td><td className="num">{s.n_slices}</td>
                <td>{s.problem ? <span className="small" style={{ color: 'var(--danger)' }}>{t.unusable}{lang === 'fr' ? ' : ' : ': '}{tx(s.problem, lang)}</span> :
                <select value={roleOf(s.uid)} onChange={e => setRole(s.uid, e.target.value)} aria-label={t.role}>
                  <option value="">{t.none}</option><option value="dwi">{t.dwi}</option><option value="adc">{t.adc}</option><option value="flair">{t.flair}</option></select>}</td></tr>))}
            </tbody></table>
          {common}
          {mismatch && <div className="error" role="alert">{mismatch}
            <label className="check" style={{ marginTop: 6, color: 'var(--ink)' }}><input type="checkbox" checked={confirmId} onChange={e => setConfirmId(e.target.checked)} />{t.confirmIdentity}</label></div>}
          <div className="row"><button className="btn primary" disabled={busy || !roles.dwi || !roles.adc || (!!mismatch && !confirmId)} onClick={createDicom}>{t.importExam}</button><button className="btn" onClick={() => setScan(null)}>{t.cancel}</button></div>
        </div>
      )}
    </div>
  )
}

function AnalysisLauncher({ exam, model, onStarted }: { exam: any; model: any; onStarted: () => void }) {
  const { t, lang } = useT()
  const hasMask = !!exam.files.mask
  const [mode, setMode] = useState(model?.available ? 'auto' : 'masque')
  const usable: any[] = (model?.models || []).filter((m: any) => !m.error)
  const [mid, setMid] = useState<string>(usable.find(m => m.default)?.id || usable[0]?.id || '')
  const chosen = usable.find(m => m.id === mid)
  const filterValidated = mode === 'auto' && chosen ? (model?.symfp_validated_for || []).includes(chosen.id) : true
  const [tta, setTta] = useState(true)
  const nFolds: number = chosen?.folds?.length || 0
  const [nf, setNf] = useState<number>(0)            // 0 = all folds (ensemble)
  useEffect(() => { setNf(0) }, [mid])
  const [filter, setFilter] = useState(true)
  useEffect(() => { setFilter(filterValidated) }, [mid, mode])
  const [flair, setFlair] = useState(true)
  const [err, setErr] = useState('')
  const go = async () => {
    setErr('')
    try { await api.post(`/api/exams/${exam.id}/analyses`, { mode, model: mode === 'auto' ? mid : undefined, mirroring: tta, filter, use_flair: flair, folds: mode === 'auto' && nf > 0 && nf < nFolds ? nf : undefined }); onStarted() } catch (x: any) { setErr(x.message) }
  }
  return (
    <div className="stack" style={{ marginTop: 10 }}>
      {err && <div className="error" role="alert">{err}</div>}
      {!model?.available && <div className="note small">{t.modelMissing}</div>}
      <div className="row">
        <label className="field">{t.mode}<select value={mode} onChange={e => setMode(e.target.value)}>
          <option value="auto" disabled={!model?.available}>{t.modeAuto}</option>
          <option value="masque" disabled={!hasMask}>{t.modeMask}</option></select></label>
        {mode === 'auto' && usable.length > 0 && <label className="field">{t.model}<select value={mid} onChange={e => setMid(e.target.value)}>
          {usable.map(m => <option key={m.id} value={m.id}>{m.name}</option>)}</select></label>}
        {mode === 'auto' && nFolds > 1 && <label className="field">{t.folds}<select value={nf} onChange={e => setNf(+e.target.value)}>
          <option value={0}>{t.foldsAll.replace('{n}', String(nFolds))}</option>
          {Array.from({ length: nFolds - 1 }, (_, i) => i + 1).map(k => <option key={k} value={k}>{k === 1 ? t.foldsOne : t.foldsN.replace('{n}', String(k))}</option>)}
          </select></label>}
        {mode === 'auto' && <label className="check small"><input type="checkbox" checked={tta} onChange={e => setTta(e.target.checked)} />{t.tta}</label>}
        <label className="check small"><input type="checkbox" checked={filter} onChange={e => setFilter(e.target.checked)} />{t.symFilter}</label>
        {exam.files.flair && <label className="check small"><input type="checkbox" checked={flair} onChange={e => setFlair(e.target.checked)} />{t.useFlair}</label>}
        <span className="grow" />
        <button className="btn primary" disabled={mode === 'auto' ? !model?.available : !hasMask} onClick={go}>{t.analyse}</button>
      </div>
      {mode === 'auto' && chosen && <p className="small muted">{t.modelInputs} : {chosen.channels.join(', ')}{chosen.license ? ` · ${t.licence} ${chosen.license}` : ''}{chosen.source ? ` · ${chosen.source}` : ''}</p>}
      {mode === 'auto' && nf > 0 && nf < nFolds && <div className="note small">{t.foldsNote}</div>}
      {filter && !filterValidated && <div className="note small">{t.filterNotValidated}</div>}
    </div>
  )
}

export function PatientPage({ id, user }: { id: number; user: User }) {
  const { t, lang } = useT()
  const [p, setP] = useState<any>(null)
  const [model, setModel] = useState<any>(null)
  const [editing, setEditing] = useState(false)
  const [importing, setImporting] = useState(false)
  const load = () => api.get(`/api/patients/${id}`).then(setP)
  useEffect(() => { load(); api.get('/api/system').then(s => setModel(s.model)) }, [id])
  // refresh while an analysis is running
  useEffect(() => {
    const running = p?.exams?.some((e: any) => e.analyses.some((a: any) => a.status === 'queued' || a.status === 'running'))
    if (!running) return
    const h = setInterval(load, 1500)
    return () => clearInterval(h)
  }, [p])
  if (!p) return <main className="page"><p className="muted">{t.loading}</p></main>
  return (
    <main className="page stack">
      <a href="#/patients" className="small">{t.back}</a>
      {editing ? <div className="panel"><PatientForm initial={p} onSaved={() => { setEditing(false); load() }} onCancel={() => setEditing(false)} /></div> : (
        <div className="row">
          <div className="grow"><h1>{p.last_name} {p.first_name}</h1>
            <div className="muted num">{t.cin} {p.cin || '—'} &nbsp; {t.ipp} {p.ipp || '—'} &nbsp; {t.birth} {p.birth_date || '—'} &nbsp; {t.sex} {p.sex || '—'}</div></div>
          <button className="btn" onClick={() => setEditing(true)}>{t.edit}</button>
          {!importing && <button className="btn primary" onClick={() => setImporting(true)}>{t.importExam}</button>}
        </div>)}
      {importing && <ImportExam pid={id} onDone={() => { setImporting(false); load() }} />}
      <h2>{t.exams}</h2>
      {p.exams.length === 0 && !importing && <p className="muted">{t.noExams}</p>}
      {p.exams.map((e: any) => (
        <section key={e.id} className="panel">
          <div className="row">
            <h3 className="grow num">{e.exam_date || '—'} <span className="muted small">{[e.manufacturer, e.scanner, e.field_t ? e.field_t + ' T' : ''].filter(Boolean).join(' ')}</span></h3>
            <span className="small muted">{[Object.keys(e.files).map(k => k === 'mask' ? t.maskShort : (t as any)[k] || k).join(', '),
              e.onset_unknown ? t.onsetUnknown : e.onset_hours != null ? e.onset_hours + ' h' : ''].filter(Boolean).join(' · ')}</span>
          </div>
          {e.analyses.length > 0 && <table className="list" style={{ marginTop: 6 }}><tbody>{e.analyses.map((a: any) => (
            <tr key={a.id} className={a.status === 'done' ? 'click' : ''} onClick={() => { if (a.status === 'done') location.hash = '#/analyse/' + a.id }}>
              <td className="num small muted">#{a.id} {fmtDate(a.created_at)}</td>
              <td className="small">{a.params.mode === 'auto' ? t.modeAuto + (a.params.folds ? ` · ${a.params.folds.length} fold(s)` : '') : t.modeMask}{a.params.filter ? ' + ' + t.symFilter.toLowerCase() : ''}</td>
              <td>{a.status === 'done' ? <span className={'chip ' + a.state}>{(t as any)[a.state]}</span> :
                a.status === 'error' ? <span className="chip error" title={tx(a.message, lang)}>{t.error}</span> :
                  <div className="row small"><span className="chip running">{(t as any)[a.status]}</span><div className="bar"><i style={{ width: `${Math.round(a.progress * 100)}%` }} /></div><span className="muted">{tx(a.message, lang)}</span></div>}</td>
              <td className="num">{a.summary ? `${a.summary.n_lesions} ${t.lesions.toLowerCase()} · ${a.summary.total_ml.toFixed(1)} mL` : ''}
                {a.summary?.qc_warnings > 0 && a.state !== 'valide' && <> <span className="chip warn" title={t.qcBanner(a.summary.qc_warnings)}>! {t.qcBadge(a.summary.qc_warnings)}</span></>}</td>
              <td>{a.status === 'done' && <a href={'#/analyse/' + a.id}>{t.open}</a>}</td>
            </tr>))}</tbody></table>}
          <AnalysisLauncher exam={e} model={model} onStarted={load} />
        </section>))}
    </main>
  )
}
