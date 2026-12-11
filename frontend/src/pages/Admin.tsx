import { FormEvent, useEffect, useState } from 'react'
import { api, fmtDate } from '../api'
import { useT, auditAction } from '../i18n'

export function Admin() {
  const { t, lang } = useT()
  const [tab, setTab] = useState<'users' | 'audit' | 'system'>('users')
  const [users, setUsers] = useState<any[]>([])
  const [log, setLog] = useState<any[]>([])
  const [sys, setSys] = useState<any>(null)
  const [nu, setNu] = useState({ username: '', full_name: '', role: 'medecin', password: '' })
  const [err, setErr] = useState('')
  const load = () => { api.get('/api/users').then(setUsers); api.get('/api/audit').then(setLog); api.get('/api/system').then(setSys) }
  useEffect(load, [])
  const roleName = (r: string) => (r === 'admin' ? t.roleAdmin : r === 'medecin' ? t.roleMed : t.roleManip)
  const create = async (e: FormEvent) => {
    e.preventDefault(); setErr('')
    try { await api.post('/api/users', nu); setNu({ username: '', full_name: '', role: 'medecin', password: '' }); load() } catch (x: any) { setErr(x.message) }
  }
  const toggle = async (u: any) => { await api.put(`/api/users/${u.id}`, { active: !u.active }); load() }
  return (
    <main className="page stack">
      <h1>{t.admin}</h1>
      <div className="seg" style={{ borderColor: 'var(--line)', alignSelf: 'start' }}>
        {(['users', 'audit', 'system'] as const).map(k => <button key={k} aria-pressed={tab === k} style={{ color: 'var(--ink)' }} onClick={() => setTab(k)}>{(t as any)[k]}</button>)}
      </div>
      {tab === 'users' && <>
        <form className="panel stack" onSubmit={create}>
          <h2>{t.newUser}</h2>
          {err && <div className="error">{err}</div>}
          <div className="grid2">
            <label className="field">{t.username}<input required value={nu.username} onChange={e => setNu({ ...nu, username: e.target.value })} /></label>
            <label className="field">{t.fullName}<input value={nu.full_name} onChange={e => setNu({ ...nu, full_name: e.target.value })} /></label>
            <label className="field">{t.role}<select value={nu.role} onChange={e => setNu({ ...nu, role: e.target.value })}>
              <option value="medecin">{t.roleMed}</option><option value="manipulateur">{t.roleManip}</option><option value="admin">{t.roleAdmin}</option></select></label>
            <label className="field">{t.password}<input type="password" required minLength={8} value={nu.password} onChange={e => setNu({ ...nu, password: e.target.value })} autoComplete="new-password" /></label>
          </div>
          <div className="row"><button className="btn primary">{t.create}</button></div>
        </form>
        <div className="panel" style={{ padding: 0 }}>
          <table className="list"><thead><tr><th>{t.username}</th><th>{t.fullName}</th><th>{t.role}</th><th>{t.active}</th></tr></thead>
            <tbody>{users.map(u => <tr key={u.id}><td>{u.username}</td><td>{u.full_name}</td><td>{roleName(u.role)}</td>
              <td><label className="check"><input type="checkbox" checked={u.active} onChange={() => toggle(u)} />{t.active}</label></td></tr>)}</tbody></table>
        </div>
      </>}
      {tab === 'audit' && <div className="panel" style={{ padding: 0 }}>
        <table className="list"><tbody>{log.map(x => <tr key={x.id}><td className="num small muted">{fmtDate(x.ts)}</td><td>{x.username}</td><td>{auditAction(x.action, lang)}</td><td className="small muted">{x.target}</td><td className="small muted" style={{ maxWidth: 380, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={x.detail}>{x.detail}</td></tr>)}</tbody></table>
      </div>}
      {tab === 'system' && sys && <div className="panel stack">
        <p>StrokeCAD {sys.version} · {sys.data_dir}</p>
        {!sys.model.available && <div className="note">{t.modelMissing}</div>}
        {sys.model.models.map((m: any) => <div key={m.id} className="panel small">
          {m.error ? <span className="error">{m.id} : {m.error}</span> : <>
            <strong>{m.name}</strong> {m.default && <span className="chip enregistre">défaut</span>}<br />
            {m.engine || ('nnU-Net v' + m.nnunet_version)} · {m.folds.length} fold(s) · patch {m.patch_size.join('×')} · {m.spacing.map((v: number) => v.toFixed(2)).join('×')} mm · {m.channels.join(', ')}{m.orientation ? ' · ' + m.orientation : ''}
            {(m.license || m.source) && <><br /><span className="muted">{[m.license, m.source].filter(Boolean).join(' · ')}</span></>}</>}
        </div>)}
        <p>{t.symFilter} : {sys.model.symfp ? 'OK' : '—'}</p>
      </div>}
    </main>
  )
}
