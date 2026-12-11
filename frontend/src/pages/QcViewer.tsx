import { useEffect, useRef, useState } from 'react'
import { useT } from '../i18n'
import type { Vol } from './Viewer'

export type QcPair = 'adc' | 'flair' | 'mirror' | 'brain'
export type QcMode = 'blend' | 'checker' | 'color'
export type Midplane = { a: number; b: number; c: number }

const BRAIN = [64, 200, 220]
const MIDLINE = [242, 208, 107]

/** Preprocessing-control viewer. Shows the DWI against a second volume on the same grid (ADC or FLAIR after
 *  co-registration, the registered mirror image of the DWI, or the brain mask) in one of three modes:
 *  blend (cross-fade), checkerboard (alternating tiles: edges must continue across tile borders) or colour fusion
 *  (DWI in green, other volume in magenta: aligned structures look grey, misalignment shows coloured fringes).
 *  The fitted mid-sagittal plane is drawn as a dashed yellow line on every pair. */
export function QcViewer({ vols, pair, mode, mix, tile, slice, setSlice, contrast, neuro, midplane, showMid }: {
  vols: Record<string, Vol>; pair: QcPair; mode: QcMode; mix: number; tile: number; slice: number
  setSlice: (z: number) => void; contrast: number; neuro: boolean; midplane: Midplane | null; showMid: boolean
}) {
  const { t, lang } = useT()
  const canvas = useRef<HTMLCanvasElement>(null)
  const box = useRef<HTMLDivElement>(null)
  const A = vols.dwi
  const B = pair === 'brain' ? null : pair === 'mirror' ? vols.dwi_mirror : vols[pair]
  const mask = vols.brain
  const [Z, H, W] = A.shape
  const sx = A.spacing[0], sy = A.spacing[1]
  const [fit, setFit] = useState({ w: 400, h: 400 })

  useEffect(() => {
    const el = box.current!
    const ro = new ResizeObserver(() => {
      const r = el.getBoundingClientRect()
      const aspect = (W * sx) / (H * sy)
      let w = r.width - 24, h = w / aspect
      if (h > r.height - 24) { h = r.height - 24; w = h * aspect }
      setFit({ w: Math.max(100, Math.floor(w)), h: Math.max(100, Math.floor(h)) })
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, [W, H, sx, sy])

  useEffect(() => {
    const c = canvas.current!
    c.width = W; c.height = H
    const ctx = c.getContext('2d')!
    const out = ctx.createImageData(W, H)
    const o = out.data, off = slice * H * W
    const g = contrast
    const win = (v: number) => Math.min(255, Math.max(0, (v - 128) * g + 128))
    // tile size in voxels, from millimetres
    const tpx = Math.max(2, Math.round(tile / sx)), tpy = Math.max(2, Math.round(tile / sy))
    const M = mask?.data
    const inMask = (y: number, x: number) => (y >= 0 && y < H && x >= 0 && x < W && M ? M[off + y * W + x] : 0)
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const xs = neuro ? W - 1 - x : x
        const i = off + y * W + xs
        const a = win(A.data[i])
        let r = a, gg = a, b = a
        if (B) {
          const v = win(B.data[i])
          if (mode === 'blend') { r = gg = b = a * (1 - mix) + v * mix }
          else if (mode === 'checker') { if ((Math.floor(xs / tpx) + Math.floor(y / tpy)) % 2 === 1) { r = gg = b = v } }
          else { r = v; gg = a; b = v }
        } else if (M) {
          const m = M[i]
          if (m) {
            const edge = !inMask(y - 1, xs) || !inMask(y + 1, xs) || !inMask(y, xs - 1) || !inMask(y, xs + 1)
            const al = edge ? 0.95 : mix * 0.5
            r = r * (1 - al) + BRAIN[0] * al; gg = gg * (1 - al) + BRAIN[1] * al; b = b * (1 - al) + BRAIN[2] * al
          }
        }
        const k = (y * W + x) * 4
        o[k] = r; o[k + 1] = gg; o[k + 2] = b; o[k + 3] = 255
      }
    }
    if (showMid && midplane) {
      for (let y = 0; y < H; y++) {
        if (y % 6 >= 4) continue
        const col = Math.round(midplane.a * y + midplane.b * slice + midplane.c)
        const x = neuro ? W - 1 - col : col
        if (x < 0 || x >= W) continue
        const k = (y * W + x) * 4
        o[k] = MIDLINE[0]; o[k + 1] = MIDLINE[1]; o[k + 2] = MIDLINE[2]
      }
    }
    ctx.putImageData(out, 0, 0)
  }, [A, B, mask, pair, mode, mix, tile, slice, contrast, neuro, midplane, showMid, W, H, sx, sy])

  const onWheel = (e: React.WheelEvent) => { setSlice(Math.max(0, Math.min(Z - 1, slice + (e.deltaY > 0 ? -1 : 1)))) }
  const onKey = (e: React.KeyboardEvent) => {
    if (e.key === 'ArrowUp' || e.key === 'PageUp') { setSlice(Math.min(Z - 1, slice + 1)); e.preventDefault() }
    if (e.key === 'ArrowDown' || e.key === 'PageDown') { setSlice(Math.max(0, slice - 1)); e.preventDefault() }
  }
  const left = neuro ? 'G' : 'D', right = neuro ? 'D' : 'G'
  const letter = (s: string) => (lang === 'fr' ? s : s === 'D' ? 'R' : 'L')
  return (
    <div className="viewer-canvas" ref={box} onWheel={onWheel}>
      <canvas ref={canvas} style={{ width: fit.w, height: fit.h }} tabIndex={0} onKeyDown={onKey}
        aria-label={`${t.qcTitle} — ${t.slice} ${slice + 1} / ${Z}`} />
      <span className="orient" style={{ left: `calc(50% - ${fit.w / 2}px - 4px)`, top: '50%' }}>{letter(left)}</span>
      <span className="orient" style={{ left: `calc(50% + ${fit.w / 2}px - 8px)`, top: '50%' }}>{letter(right)}</span>
      <span className="orient" style={{ top: `calc(50% - ${fit.h / 2}px)`, left: '50%' }}>A</span>
    </div>
  )
}
