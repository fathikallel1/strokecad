import { FormEvent, useEffect, useState } from 'react'
import { api, User } from '../api'
import { useT } from '../i18n'

export function PatientForm({ initial, onSaved, onCancel }: { initial?: any; onSaved: (p: any) => void; onCancel: () => void }) {
  const { t } = useT()
  const [p, setP] = useState<any>(initial || { last_name: '', first_name: '', cin: '', ipp: '', birth_date: '', sex: '' })
  const [err, setErr] = useState('')
  const set = (k: string) => (e: any) => setP({ ...p, [k]: e.target.value })
  const submit = async (e: FormEvent) => {
    e.preventDefault(); setErr('')
    try {
      const body = { ...p, cin: p.cin || null, birth_date: p.birth_date || null, sex: p.sex || null }
      onSaved(initial ? await api.put(`/api/patients/${initial.id}`, body) : await api.post('/api/patients', body))
    } catch (x: any) { setErr(x.message) }
  }
  return (
    <form className="stack" onSubmit={submit}>
      {err && <div className="error" role="alert">{err}</div>}
      <div className="grid2">
        <label className="field">{t.lastName}<input required value={p.last_name} onChange={set('last_name')} /></label>
        <label className="field">{t.firstName}<input value={p.first_name} onChange={set('first_name')} /></label>
        <label className="field">{t.cin}<input inputMode="numeric" pattern="\d{8}" title="8 chiffres" value={p.cin || ''} onChange={set('cin')} /></label>
        <label className="field">{t.ipp}<input value={p.ipp || ''} onChange={set('ipp')} /></label>
        <label className="field">{t.birth}<input type="date" value={p.birth_date || ''} onChange={set('birth_date')} /></label>
        <label className="field">{t.sex}<select value={p.sex || ''} onChange={set('sex')}><option value="">—</option><option value="F">F</option><option value="M">M</option></select></label>
      </div>
      <div className="row"><button className="btn primary">{initial ? t.save : t.create}</button><button type="button" className="btn" onClick={onCancel}>{t.cancel}</button></div>
    </form>
  )
}

export function Patients({ user }: { user: User }) {
  const { t } = useT()
  const [list, setList] = useState<any[] | null>(null)
  const [q, setQ] = useState('')
  const [creating, setCreating] = useState(false)
  useEffect(() => { const h = setTimeout(() => api.get('/api/patients?q=' + encodeURIComponent(q)).then(setList), 150); return () => clearTimeout(h) }, [q])
  return (
    <main className="page stack">
      <div className="row">
        <h1 className="grow">{t.patients}</h1>
        {!creating && <button className="btn primary" onClick={() => setCreating(true)}>{t.newPatient}</button>}
      </div>
      {creating && <div className="panel"><h2>{t.newPatient}</h2><PatientForm onSaved={p => { location.hash = '#/patient/' + p.id }} onCancel={() => setCreating(false)} /></div>}
      <input className="panel" style={{ width: '100%', padding: '10px 14px' }} placeholder={t.search} aria-label={t.search} value={q} onChange={e => setQ(e.target.value)} />
      <div className="panel" style={{ padding: 0 }}>
        {list === null ? <p className="muted" style={{ padding: 18 }}>{t.loading}</p> : list.length === 0 ? <p className="muted" style={{ padding: 18 }}>{t.noPatients}</p> :
          <table className="list">
            <thead><tr><th>{t.lastName}</th><th>{t.cin}</th><th>{t.ipp}</th><th>{t.birth}</th><th>{t.exams}</th><th>{t.analyses}</th></tr></thead>
            <tbody>{list.map(p => (
              <tr key={p.id} className="click" tabIndex={0} onClick={() => { location.hash = '#/patient/' + p.id }} onKeyDown={e => { if (e.key === 'Enter') location.hash = '#/patient/' + p.id }}>
                <td><strong>{p.last_name}</strong> {p.first_name}</td><td className="num">{p.cin || '—'}</td><td className="num">{p.ipp || '—'}</td>
                <td className="num">{p.birth_date || '—'}</td><td className="num">{p.n_exams}</td>
                <td>{p.last_analysis ? <span className={'chip ' + (p.last_analysis.status === 'done' ? p.last_analysis.state : p.last_analysis.status)}>{p.last_analysis.status === 'done' ? (t as any)[p.last_analysis.state] : (t as any)[p.last_analysis.status]}</span> : '—'}</td>
              </tr>))}</tbody>
          </table>}
      </div>
    </main>
  )
}
