import React, { useEffect, useMemo, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import './styles.css'
import { api, getToken, setToken, User, getLang, setUiLang } from './api'
import { dict, Lang, LangCtx } from './i18n'
import { Login, PasswordForm } from './pages/Login'
import { Patients } from './pages/Patients'
import { PatientPage } from './pages/PatientPage'
import { AnalysisPage } from './pages/AnalysisPage'
import { Admin } from './pages/Admin'
import { Logo } from './Logo'

function useRoute() {
  const [hash, setHash] = useState(location.hash || '#/patients')
  useEffect(() => {
    const f = () => setHash(location.hash || '#/patients')
    window.addEventListener('hashchange', f)
    return () => window.removeEventListener('hashchange', f)
  }, [])
  return hash.slice(1).split('/').filter(Boolean)
}

function App() {
  const [user, setUser] = useState<User | null>(null)
  const [ready, setReady] = useState(false)
  const [lang, setLangRaw] = useState<Lang>(getLang())
  const setLangState = (l: Lang) => { setUiLang(l); setLangRaw(l) }
  const route = useRoute()
  const t = dict[lang]

  useEffect(() => {
    const out = () => setUser(null)
    window.addEventListener('strokecad:logout', out)
    if (getToken()) api.get('/api/auth/me').then(u => { setUser(u); setLangState(u.lang) }).catch(() => {}).finally(() => setReady(true))
    else setReady(true)
    return () => window.removeEventListener('strokecad:logout', out)
  }, [])
  useEffect(() => { document.documentElement.lang = lang }, [lang])

  const setLang = (l: Lang) => { setLangState(l); if (user) api.put('/api/auth/lang', { lang: l }).catch(() => {}) }
  const ctx = useMemo(() => ({ t, lang, setLang }), [lang, user])
  const chosen = useRef<Lang | null>(null)
  const ctxLogin = useMemo(() => ({ t, lang, setLang: (l: Lang) => { chosen.current = l; setLangState(l) } }), [lang])

  if (!ready) return null
  // a language chosen on the sign-in page becomes the account's language; otherwise the account's language applies
  const onLogin = (u: User) => {
    setUser(u)
    if (chosen.current && chosen.current !== u.lang) api.put('/api/auth/lang', { lang: chosen.current }).catch(() => {})
    else setLangState(u.lang)
    chosen.current = null
  }
  if (!user) return <LangCtx.Provider value={ctxLogin}><Login onLogin={onLogin} /></LangCtx.Provider>

  const logout = async () => { await api.post('/api/auth/logout').catch(() => {}); setToken(null); setUser(null) }
  const [section, id] = route
  let page
  if (user.must_change_password) page = <main className="page"><div className="panel" style={{ maxWidth: 460 }}><h2>{t.changePw}</h2><p>{t.mustChange}</p><PasswordForm onDone={() => setUser({ ...user, must_change_password: false })} /></div></main>
  else if (section === 'patient' && id) page = <PatientPage id={Number(id)} user={user} />
  else if (section === 'analyse' && id) page = <AnalysisPage key={id} id={Number(id)} user={user} />
  else if (section === 'admin' && user.role === 'admin') page = <Admin />
  else page = <Patients user={user} />

  return (
    <LangCtx.Provider value={ctx}>
      <header className="topbar">
        <a className="brand" href="#/patients" style={{ color: 'inherit', textDecoration: 'none' }}><Logo />{t.app}</a>
        <nav aria-label="principal">
          <a href="#/patients" aria-current={section === 'patients' || section === 'patient' || !section ? 'page' : undefined}>{t.patients}</a>
          {user.role === 'admin' && <a href="#/admin" aria-current={section === 'admin' ? 'page' : undefined}>{t.admin}</a>}
        </nav>
        <span className="spacer" />
        <button className="linkbtn" onClick={() => setLang(lang === 'fr' ? 'en' : 'fr')}>{t.lang}</button>
        <span className="who">{user.full_name || user.username}</span>
        <button className="linkbtn" onClick={logout}>{t.logout}</button>
      </header>
      {page}
    </LangCtx.Provider>
  )
}

createRoot(document.getElementById('root')!).render(<App />)
