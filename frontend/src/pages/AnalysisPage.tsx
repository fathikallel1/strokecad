import { useEffect, useRef, useState } from 'react'
import { api, User } from '../api'
import { tx, useT } from '../i18n'
import { Viewer, Vol } from './Viewer'
import { QcViewer, QcMode, QcPair } from './QcViewer'

export function AnalysisPage({ id, user }: { id: number; user: User }) {
  const { t, lang } = useT()
  const [a, setA] = useState<any>(null)
  const [vols, setVols] = useState<Record<string, Vol> | null>(null)
  const [seq, setSeq] = useState('dwi')
  const [slice, setSlice] = useState(0)
  const [selected, setSelected] = useState<number | null>(null)
  const [opacity, setOpacity] = useState(0.45)
  const [contrast, setContrast] = useState(1.2)
  const [neuro, setNeuro] = useState(false)
  const [showMirror, setShowMirror] = useState(true)
  const [comment, setComment] = useState('')
  const [err, setErr] = useState('')
  const [pw, setPw] = useState('')
  const [tab, setTab] = useState<'read' | 'qc'>('read')
  const [pair, setPair] = useState<QcPair>('mirror')
  const [qmode, setQmode] = useState<QcMode>('checker')
  const [mix, setMix] = useState(0.5)
  const [tile, setTile] = useState(20)
  const [showMid, setShowMid] = useState(true)
  const [ack, setAck] = useState(false)
  const dlg = useRef<HTMLDialogElement>(null)
  const canDecide = user.role === 'medecin'

  useEffect(() => {
    api.get(`/api/analyses/${id}`).then(r => {
      setA(r); setComment(r.comment || '')
      const comps = r.result?.components || []
      const big = comps.filter((c: any) => c.kept).sort((x: any, y: any) => y.size_ml - x.size_ml)[0]
      if (big) { setSelected(big.comp); setSlice(Math.round((big.slice_range[0] + big.slice_range[1]) / 2)) }
    }).catch(x => setErr(x.message))
  }, [id])
  useEffect(() => {
    if (!a) return
    const names = ['dwi', 'adc', 'lab', 'lab_mirror', ...(a.result?.coregistration ? (a.result.coregistration.flair != null ? ['flair'] : []) : a.result?.steps?.some((s: any) => tx(s.msg, 'fr').startsWith('FLAIR')) ? ['flair'] : [])]
    Promise.all(names.map(n => api.volume(id, n).then(v => [n, v] as const)))
      .then(list => { const o: any = Object.fromEntries(list); setVols(o); if (!a.result?.components?.length) setSlice(Math.floor(o.dwi.shape[0] / 2)) })
      .catch(x => setErr(x.message))
  }, [a?.id])
  // control volumes are loaded when the control tab is first opened (absent for analyses older than v0.3)
  const [qcLoad, setQcLoad] = useState<'' | 'loading' | 'failed'>('')
  useEffect(() => {
    if (tab !== 'qc' || !vols || vols.brain || !a?.result?.qc || qcLoad) return
    let cancelled = false
    setQcLoad('loading')
    Promise.all(['dwi_mirror', 'brain'].map(n => api.volume(id, n).then(v => [n, v] as const)))
      .then(list => { if (!cancelled) { setVols(v => ({ ...v!, ...Object.fromEntries(list) })); setQcLoad('') } })
      .catch(x => { if (!cancelled) { setErr(x.message); setQcLoad('failed') } })
    return () => { cancelled = true; setQcLoad('') }
  }, [tab, vols, a?.result?.qc, id])

  if (err && !a) return <main className="page"><div className="error">{err}</div></main>
  if (!a || !vols) return <main className="page"><p className="muted">{t.loading}</p></main>

  const r = a.result
  const comps: any[] = [...r.components].sort((x, y) => Number(y.kept) - Number(x.kept) || y.size_ml - x.size_ml)
  const locked = a.state === 'valide'
  const Z = vols.dwi.shape[0]

  const decide = async (comp: number, kept: boolean) => {
    setErr('')
    try { const n = await api.put(`/api/analyses/${id}/decisions`, { comp, kept }); setA({ ...n, id }) } catch (x: any) { setErr(x.message) }
  }
  const save = async () => { setErr(''); try { setA(await api.post(`/api/analyses/${id}/save`, { comment })) } catch (x: any) { setErr(x.message) } }
  const validate = async () => {
    setErr('')
    try { setA(await api.post(`/api/analyses/${id}/validate`, { comment, password: pw, qc_ack: ack })); setPw(''); dlg.current?.close() } catch (x: any) { setErr(x.message) }
  }
  const go = (c: any) => { setSelected(c.comp); setSlice(Math.round((c.slice_range[0] + c.slice_range[1]) / 2)) }
  const p = a.patient, e = a.exam
  const s = r.summary
  const seqs = ['dwi', 'adc', ...(vols.flair ? ['flair'] : [])]
  const qc: any[] | null = r.qc || null
  const nWarn = qc ? qc.filter(i => i.status === 'attention').length : 0
  const pairs: QcPair[] = ['mirror', 'adc', ...(vols.flair ? ['flair' as QcPair] : []), 'brain']
  const pairLbl: Record<QcPair, string> = { adc: t.qcPairAdc, flair: t.qcPairFlair, mirror: t.qcPairMirror, brain: t.qcPairBrain }
  const stLbl: Record<string, string> = { ok: t.qcOk, attention: t.qcAtt, info: t.qcInfo }
  const stIcon: Record<string, string> = { ok: '✓', attention: '!', info: 'i' }
  const openQc = (p?: QcPair) => { setTab('qc'); if (p) setPair(p) }
  const qcReady = !!(vols.brain && vols.dwi_mirror)

  return (
    <div className="ws">
      <div className="ws-head">
        <a href={'#/patient/' + p.id} className="small">{t.back}</a>
        <div className="who grow"><strong>{p.last_name} {p.first_name}</strong> <span className="muted num small">&nbsp;{t.cin} {p.cin || '—'} · {e.exam_date || '—'} · {e.onset_unknown ? t.onsetUnknown : e.onset_hours != null ? `${e.onset_hours} h` : ''}</span></div>
        <div className="tabs" role="tablist">
          <button role="tab" aria-selected={tab === 'read'} onClick={() => setTab('read')}>{t.tabRead}</button>
          <button role="tab" aria-selected={tab === 'qc'} onClick={() => openQc()}>{t.tabQc}{nWarn > 0 && <span className="badge-warn" aria-label={t.qcBadge(nWarn)}>{nWarn}</span>}</button>
        </div>
        <span className={'chip ' + a.state}>{(t as any)[a.state]}{locked ? ` — ${a.validated_by}` : ''}</span>
        {!locked && canDecide && <button className="btn" onClick={save}>{t.saveDraft}</button>}
        {!locked && user.role === 'medecin' && <button className="btn valid" onClick={() => { setErr(''); dlg.current?.showModal() }}>{t.validate}</button>}
        <button className="btn" onClick={() => api.download(`/api/analyses/${id}/report.pdf?lang=${lang}`, lang === 'fr' ? 'rapport.pdf' : 'report.pdf').catch(x => setErr(x.message))}>{t.report}</button>
        <button className="btn" onClick={() => api.download(`/api/analyses/${id}/mask.nii.gz`, 'lesions.nii.gz').catch(x => setErr(x.message))}>{t.exportMask}</button>
      </div>

      {tab === 'qc' ? (
      <section className="viewer" aria-label={t.qcTitle}>
        <div className="viewer-tools">
          <div className="seg" role="group" aria-label={t.qcTitle}>
            {pairs.map(q => <button key={q} aria-pressed={pair === q} onClick={() => setPair(q)}>{pairLbl[q]}</button>)}
          </div>
          {pair !== 'brain' && <div className="seg" role="group" aria-label="mode">
            {(['checker', 'blend', 'color'] as QcMode[]).map(m => <button key={m} aria-pressed={qmode === m} onClick={() => setQmode(m)}>{m === 'checker' ? t.qcChecker : m === 'blend' ? t.qcBlend : t.qcColor}</button>)}
          </div>}
          {(pair === 'brain' || qmode === 'blend') && <label className="row" style={{ gap: 6 }}>{t.qcMix}<input type="range" min={0} max={1} step={0.05} value={mix} onChange={e => setMix(+e.target.value)} /></label>}
          {pair !== 'brain' && qmode === 'checker' && <label className="row" style={{ gap: 6 }}>{t.qcTile}<input type="range" min={6} max={60} step={2} value={tile} onChange={e => setTile(+e.target.value)} /><span className="num">{tile} mm</span></label>}
          <label className="row" style={{ gap: 6 }}>{t.contrast}<input type="range" min={0.6} max={3} step={0.1} value={contrast} onChange={e => setContrast(+e.target.value)} /></label>
          {r.case.midplane && <label className="check"><input type="checkbox" checked={showMid} onChange={e => setShowMid(e.target.checked)} />{t.qcMid}</label>}
          <label className="check"><input type="checkbox" checked={neuro} onChange={e => setNeuro(e.target.checked)} />{t.neuro}</label>
        </div>
        {qc && qcReady
          ? <QcViewer vols={vols} pair={pair} mode={qmode} mix={mix} tile={tile} slice={slice} setSlice={setSlice} contrast={contrast}
              neuro={neuro} midplane={r.case.midplane || null} showMid={showMid} />
          : <div className="viewer-canvas"><p className="muted" style={{ maxWidth: 420, textAlign: 'center' }}>{!qc ? t.qcLegacy : qcLoad === 'failed' ? err : t.loading}</p></div>}
        <div className="slicebar">
          <span className="num">{t.slice} {slice + 1}/{Z}</span>
          <input type="range" min={0} max={Z - 1} value={slice} onChange={e => setSlice(+e.target.value)} aria-label={t.slice} />
        </div>
        <div className="legend"><span>{pair === 'mirror' ? t.qcHelpMirror : pair === 'brain' ? t.qcHelpBrain : qmode === 'checker' ? t.qcHelpChecker : qmode === 'blend' ? t.qcHelpBlend : t.qcHelpColor}</span></div>
      </section>
      ) : (
      <section className="viewer" aria-label="visionneuse">
        <div className="viewer-tools">
          <div className="seg" role="group" aria-label="séquence">
            {seqs.map(q => <button key={q} aria-pressed={seq === q} onClick={() => setSeq(q)}>{(t as any)[q]}</button>)}
          </div>
          <label className="row" style={{ gap: 6 }}>{t.opacity}<input type="range" min={0} max={0.9} step={0.05} value={opacity} onChange={e => setOpacity(+e.target.value)} /></label>
          <label className="row" style={{ gap: 6 }}>{t.contrast}<input type="range" min={0.6} max={3} step={0.1} value={contrast} onChange={e => setContrast(+e.target.value)} /></label>
          <label className="check"><input type="checkbox" checked={showMirror} onChange={e => setShowMirror(e.target.checked)} />{t.mirror}</label>
          <label className="check"><input type="checkbox" checked={neuro} onChange={e => setNeuro(e.target.checked)} />{t.neuro}</label>
        </div>
        <Viewer vols={vols} seq={seq} comps={r.components} selected={selected} onSelect={setSelected} slice={slice} setSlice={setSlice}
          opacity={opacity} contrast={contrast} neuro={neuro} showMirror={showMirror} />
        <div className="slicebar">
          <span className="num">{t.slice} {slice + 1}/{Z}</span>
          <input type="range" min={0} max={Z - 1} value={slice} onChange={e => setSlice(+e.target.value)} aria-label={t.slice} />
        </div>
        <div className="legend">
          <span><i className="sw kept" />{t.lesions} {t.retained}</span>
          <span><i className="sw rej" />{t.byFilter} / {t.reject.toLowerCase()}</span>
          {showMirror && <span><i className="sw mir" />{t.mirrorHelp}</span>}
        </div>
      </section>
      )}

      <aside className="side">
        {err && <div className="error" role="alert" style={{ marginBottom: 12 }}>{err}</div>}
        {tab === 'qc' ? <>
          <h3>{t.qcTitle}</h3>
          {!qc && <p className="muted small">{t.qcLegacy}</p>}
          {qc && <p className="small muted">{t.qcIntro}</p>}
          {qc && <ol className="qc-list">
            {qc.map((it: any) => (
              <li key={it.id} className={'qc-item ' + it.status}>
                <div className="top">
                  <i className={'qc-ic ' + it.status} aria-hidden="true">{stIcon[it.status]}</i>
                  <strong className="grow">{tx(it.step, lang)}</strong>
                  <span className={'qc-st ' + it.status}>{stLbl[it.status]}</span>
                </div>
                <div className="meta num">{tx(it.value, lang)}</div>
                {tx(it.msg, lang) && <div className="qc-msg">{tx(it.msg, lang)}</div>}
                {it.compare && <button className="linkbtn small" aria-pressed={pair === it.compare} onClick={() => openQc(it.compare)}>{t.qcShow}{lang === 'fr' ? ' : ' : ': '}{pairLbl[it.compare as QcPair]}</button>}
              </li>))}
          </ol>}
          {r.qc_ack && <div className="note small">{t.qcAcked(r.qc_ack.by)}</div>}
          <details className="small" style={{ marginTop: 12 }}>
            <summary>{t.qcSeeSteps}</summary>
            <ol className="steps num">{r.steps.map((st: any, i: number) => <li key={i}><span className="muted">{st.t.toFixed(1)} s</span> {tx(st.msg, lang)}</li>)}</ol>
          </details>
        </> : <>
        {nWarn > 0 && !r.qc_ack && <button className="qc-banner" onClick={() => openQc()}><i className="qc-ic attention" aria-hidden="true">!</i>{t.qcBanner(nWarn)}</button>}
        <div className="figures">
          <div><div className="v num">{s.total_ml.toFixed(1)} <span className="small">mL</span></div><div className="l">{t.total}</div></div>
          <div><div className="v num">{s.n_lesions}</div><div className="l">{t.lesions} {t.retained}</div></div>
          <div><div className="v num">{s.largest_ml.toFixed(1)} <span className="small">mL</span></div><div className="l">{t.largest}</div></div>
          <div><div className="v">{s.hemispheres.length ? s.hemispheres.map((h: string) => (t as any)[h]).join(', ') : '—'}</div><div className="l">{t.side}</div></div>
        </div>
        <h3>{t.lesions}</h3>
        {comps.length === 0 && <p className="muted">{t.noLesion}</p>}
        {comps.map(c => (
          <div key={c.comp} className={'lesion' + (c.kept ? '' : ' rejected')} aria-selected={selected === c.comp} tabIndex={0}
            onClick={() => go(c)} onKeyDown={ev => { if (ev.key === 'Enter') go(c) }}>
            <div className="top">
              <i className={'dot ' + (c.kept ? 'kept' : 'rej')} />
              <span className="vol num">{c.size_ml < 0.1 ? c.size_ml.toFixed(3) : c.size_ml.toFixed(2)} mL</span>
              <span className="small">{(t as any)[c.hemisphere]}</span>
              <span className="grow" />
              {canDecide && !locked && (c.kept
                ? <button className="btn small" onClick={ev => { ev.stopPropagation(); decide(c.comp, false) }}>{t.reject}</button>
                : <button className="btn small" onClick={ev => { ev.stopPropagation(); decide(c.comp, true) }}>{t.keep}</button>)}
            </div>
            <div className="meta num">
              {t.slices} {c.slice_range[0] + 1}–{c.slice_range[1] + 1} · {t.rADC} {c.adc_ratio_mirror.toFixed(2)}{c.flair_ratio_mirror != null ? ` · ${t.rFLAIR} ${c.flair_ratio_mirror.toFixed(2)}` : ''}
              {c.score != null && ` · ${t.score} ${c.score.toFixed(2)}`}
            </div>
            {(c.decision !== 'auto' || c.protected) && <div className="meta">
              {c.decision === 'filtre' && t.byFilter}{c.decision.startsWith('medecin') && `${t.byDoctor} (${c.decided_by})`}{c.decision === 'auto' && c.protected && t.protectedLbl}
            </div>}
          </div>))}
        {r.filter && <p className="small muted">{t.filterNote}</p>}
        {r.filter && r.filter.validated_for_model === false && <div className="note small">{t.filterNotValidated}</div>}
        <label className="field" style={{ marginTop: 12 }}>{t.comment}<textarea rows={3} value={comment} disabled={locked || !canDecide} onChange={e => setComment(e.target.value)} /></label>
        <h3 style={{ marginTop: 16 }}>{t.method}</h3>
        <p className="small muted">
          {r.model ? `${r.model.name || t.modeAuto} — ${r.model.folds.length} fold(s)${r.model.mirroring ? ', TTA' : ''} · ${(r.inputs || []).join(', ')}` : t.modeMask}
          {r.filter ? ` · ${t.symFilter}` : ''} · {t.regMetric} {r.case.reg_metric.toFixed(3)} · {r.duration_s} s
        </p>
        <p className="small muted">{t.disclaimer}</p>
        </>}
      </aside>

      <dialog ref={dlg} aria-labelledby="sign-title">
        <form method="dialog" className="stack" onSubmit={ev => { ev.preventDefault(); validate() }}>
          <h2 id="sign-title">{t.signTitle}</h2>
          <p className="small">{t.signHelp}</p>
          <p className="num"><strong>{s.n_lesions}</strong> {t.lesions.toLowerCase()} · <strong>{s.total_ml.toFixed(1)} mL</strong></p>
          {nWarn > 0 && <div className="qc-ack">
            <p className="small"><i className="qc-ic attention" aria-hidden="true">!</i> {t.qcBanner(nWarn)}. <button type="button" className="linkbtn" onClick={() => { dlg.current?.close(); openQc() }}>{t.qcShow}</button></p>
            <label className="check small"><input type="checkbox" checked={ack} onChange={ev => setAck(ev.target.checked)} />{t.qcAck(nWarn)}</label>
          </div>}
          {err && <div className="error" role="alert">{err}</div>}
          <label className="field">{t.password}<input type="password" value={pw} onChange={ev => setPw(ev.target.value)} autoFocus autoComplete="current-password" /></label>
          <div className="row"><button className="btn valid" type="submit" disabled={nWarn > 0 && !ack}>{t.sign}</button><button className="btn" type="button" onClick={() => dlg.current?.close()}>{t.cancel}</button></div>
        </form>
      </dialog>
    </div>
  )
}
