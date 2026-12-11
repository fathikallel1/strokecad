export type User = { id: number; username: string; full_name: string; role: 'admin' | 'medecin' | 'manipulateur'; lang: 'fr' | 'en'; must_change_password: boolean }

const store = {
  get(k: string) { try { return localStorage.getItem(k) } catch { return null } },
  set(k: string, v: string | null) { try { v === null ? localStorage.removeItem(k) : localStorage.setItem(k, v) } catch { /* ignore */ } },
}

let token: string | null = store.get('strokecad.token')
export const setToken = (t: string | null) => { token = t; store.set('strokecad.token', t) }
export const getToken = () => token
// interface language, sent to the server so that error messages come back in it (English by default)
let uiLang: 'fr' | 'en' = store.get('strokecad.lang') === 'fr' ? 'fr' : 'en'
export const getLang = () => uiLang
export const setUiLang = (l: 'fr' | 'en') => { uiLang = l; store.set('strokecad.lang', l) }

export class ApiError extends Error { status: number; constructor(s: number, m: string) { super(m); this.status = s } }

async function call(method: string, url: string, body?: unknown): Promise<any> {
  const headers: Record<string, string> = { 'X-Lang': uiLang }
  if (token) headers.Authorization = 'Bearer ' + token
  let payload: BodyInit | undefined
  if (body instanceof FormData) payload = body
  else if (body !== undefined) { headers['Content-Type'] = 'application/json'; payload = JSON.stringify(body) }
  const r = await fetch(url, { method, headers, body: payload })
  if (r.status === 401 && url !== '/api/auth/login') { setToken(null); window.dispatchEvent(new Event('strokecad:logout')) }
  const ct = r.headers.get('content-type') || ''
  const data = ct.includes('json') ? await r.json() : null
  if (!r.ok) throw new ApiError(r.status, (data && data.detail) || r.statusText)
  return data
}

export const api = {
  get: (u: string) => call('GET', u),
  post: (u: string, b?: unknown) => call('POST', u, b ?? {}),
  put: (u: string, b?: unknown) => call('PUT', u, b ?? {}),
  del: (u: string) => call('DELETE', u),
  async volume(aid: number, name: string) {
    const r = await fetch(`/api/analyses/${aid}/volume/${name}`, { headers: { Authorization: 'Bearer ' + token, 'X-Lang': uiLang } })
    if (!r.ok) throw new ApiError(r.status, 'volume ' + name)
    const shape = r.headers.get('X-Shape')!.split(',').map(Number) as [number, number, number]
    const spacing = r.headers.get('X-Spacing')!.split(',').map(Number)
    const buf = await r.arrayBuffer()
    const data = r.headers.get('X-Dtype') === 'uint16' ? new Uint16Array(buf) : new Uint8Array(buf)
    return { shape, spacing, data }
  },
  async download(url: string, filename: string) {
    const r = await fetch(url, { headers: { Authorization: 'Bearer ' + token, 'X-Lang': uiLang } })
    if (!r.ok) { const d = await r.json().catch(() => ({})); throw new ApiError(r.status, d.detail || r.statusText) }
    const blob = await r.blob()
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    const cd = r.headers.get('content-disposition') || ''
    const star = /filename\*=UTF-8''([^;]+)/i.exec(cd)
    const m = /filename="?([^";]+)"?/.exec(cd)
    a.download = star ? decodeURIComponent(star[1]) : m ? m[1] : filename
    a.click()
    setTimeout(() => URL.revokeObjectURL(a.href), 5000)
  },
}

export const fmtDate = (iso?: string | null) => {
  if (!iso) return ''
  const d = new Date(iso)
  const p = (n: number) => String(n).padStart(2, '0')
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`
}
