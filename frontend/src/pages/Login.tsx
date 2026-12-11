import { FormEvent, useState } from 'react'
import { api, setToken, User } from '../api'
import { useT } from '../i18n'
import { Logo } from '../Logo'

export function Login({ onLogin }: { onLogin: (u: User) => void }) {
  const { t, lang, setLang } = useT()
  const [username, setU] = useState('')
  const [password, setP] = useState('')
  const [err, setErr] = useState('')
  const submit = async (e: FormEvent) => {
    e.preventDefault(); setErr('')
    try {
      const r = await api.post('/api/auth/login', { username, password })
      setToken(r.token); onLogin(r.user)
    } catch (x: any) { setErr(x.message) }
  }
  return (
    <div className="login">
      <form className="card stack" onSubmit={submit}>
        <div className="mark" style={{ color: 'var(--primary)' }}><Logo size={40} /><div><h1 style={{ margin: 0 }}>{t.app}</h1><div className="muted">{t.tagline}</div></div></div>
        {err && <div className="error" role="alert">{err}</div>}
        <label className="field">{t.username}<input autoFocus value={username} onChange={e => setU(e.target.value)} autoComplete="username" /></label>
        <label className="field">{t.password}<input type="password" value={password} onChange={e => setP(e.target.value)} autoComplete="current-password" /></label>
        <button className="btn primary" type="submit">{t.login}</button>
        <p className="small muted">{t.disclaimer}</p>
        <button type="button" className="linkbtn small" style={{ alignSelf: 'flex-start', color: 'var(--primary)' }} onClick={() => setLang(lang === 'en' ? 'fr' : 'en')}>{t.lang}</button>
      </form>
    </div>
  )
}

export function PasswordForm({ onDone }: { onDone: () => void }) {
  const { t } = useT()
  const [old, setOld] = useState('')
  const [nw, setNw] = useState('')
  const [err, setErr] = useState('')
  const submit = async (e: FormEvent) => {
    e.preventDefault(); setErr('')
    try { await api.post('/api/auth/password', { old, new: nw }); onDone() } catch (x: any) { setErr(x.message) }
  }
  return (
    <form className="stack" onSubmit={submit}>
      {err && <div className="error" role="alert">{err}</div>}
      <label className="field">{t.oldPw}<input type="password" value={old} onChange={e => setOld(e.target.value)} autoComplete="current-password" /></label>
      <label className="field">{t.newPw}<input type="password" value={nw} onChange={e => setNw(e.target.value)} autoComplete="new-password" /></label>
      <button className="btn primary">{t.changePw}</button>
    </form>
  )
}
