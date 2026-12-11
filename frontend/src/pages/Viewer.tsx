import { useEffect, useMemo, useRef, useState } from 'react'
import { useT } from '../i18n'

export type Vol = { shape: [number, number, number]; spacing: number[]; data: Uint8Array | Uint16Array }
type Comp = { comp: number; kept: boolean; slice_range: [number, number] }

const LESION = [255, 90, 54]
const REJECTED = [111, 159, 216]
const MIRROR = [242, 208, 107]

/** Axial viewer. Volumes arrive in radiological convention (rows anterior→posterior, columns patient right→left).
 *  Retained components are filled, rejected ones outlined with dashes; the contralateral region of the selected
 *  component is outlined in yellow dashes. Mouse wheel / arrow keys change the slice, a click selects a component. */
export function Viewer({ vols, seq, comps, selected, onSelect, slice, setSlice, opacity, contrast, neuro, showMirror }: {
  vols: Record<string, Vol>; seq: string; comps: Comp[]; selected: number | null; onSelect: (c: number | null) => void
  slice: number; setSlice: (z: number) => void; opacity: number; contrast: number; neuro: boolean; showMirror: boolean
}) {
  const { t, lang } = useT()
  const canvas = useRef<HTMLCanvasElement>(null)
  const box = useRef<HTMLDivElement>(null)
  const img = vols[seq], lab = vols.lab, mir = vols.lab_mirror
  const [Z, H, W] = img.shape
  const sx = img.spacing[0], sy = img.spacing[1]
  const [fit, setFit] = useState({ w: 400, h: 400 })
  const kept = useMemo(() => new Set(comps.filter(c => c.kept).map(c => c.comp)), [comps])
  const rejected = useMemo(() => new Set(comps.filter(c => !c.kept).map(c => c.comp)), [comps])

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
    const L = lab.data, M = mir?.data
    const col = (x: number) => (neuro ? W - 1 - x : x)
    const at = (arr: Uint8Array | Uint16Array, y: number, x: number) => (y < 0 || y >= H || x < 0 || x >= W ? 0 : arr[off + y * W + x])
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const sxp = col(x)
        const i = off + y * W + sxp
        let v = Math.min(255, Math.max(0, (img.data[i] - 128) * g + 128))
        let r = v, gg = v, b = v
        const l = L[i]
        if (l) {
          const edge = at(L, y - 1, sxp) !== l || at(L, y + 1, sxp) !== l || at(L, y, sxp - 1) !== l || at(L, y, sxp + 1) !== l
          if (kept.has(l)) {
            const a = edge ? Math.min(1, opacity + 0.35) : opacity
            r = r * (1 - a) + LESION[0] * a; gg = gg * (1 - a) + LESION[1] * a; b = b * (1 - a) + LESION[2] * a
            if (l === selected && edge) { r = 255; gg = 255; b = 255 }
          } else if (rejected.has(l) && edge && (x + y) % 2 === 0) {
            r = REJECTED[0]; gg = REJECTED[1]; b = REJECTED[2]
            if (l === selected) { r = 255; gg = 255; b = 255 }
          }
        }
        if (showMirror && selected && M && M[i] === selected) {
          const e2 = at(M, y - 1, sxp) !== selected || at(M, y + 1, sxp) !== selected || at(M, y, sxp - 1) !== selected || at(M, y, sxp + 1) !== selected
          if (e2 && (x + y) % 3 !== 0) { r = MIRROR[0]; gg = MIRROR[1]; b = MIRROR[2] }
        }
        const k = (y * W + x) * 4
        o[k] = r; o[k + 1] = gg; o[k + 2] = b; o[k + 3] = 255
      }
    }
    ctx.putImageData(out, 0, 0)
  }, [img, lab, mir, slice, kept, rejected, selected, opacity, contrast, neuro, showMirror, W, H])

  const onWheel = (e: React.WheelEvent) => { setSlice(Math.max(0, Math.min(Z - 1, slice + (e.deltaY > 0 ? -1 : 1)))) }
  const onKey = (e: React.KeyboardEvent) => {
    if (e.key === 'ArrowUp' || e.key === 'PageUp') { setSlice(Math.min(Z - 1, slice + 1)); e.preventDefault() }
    if (e.key === 'ArrowDown' || e.key === 'PageDown') { setSlice(Math.max(0, slice - 1)); e.preventDefault() }
  }
  const onClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect()
    const x = Math.floor(((e.clientX - r.left) / r.width) * W), y = Math.floor(((e.clientY - r.top) / r.height) * H)
    const v = lab.data[slice * H * W + y * W + (neuro ? W - 1 - x : x)]
    onSelect(v ? v : null)
  }
  const left = neuro ? 'G' : 'D', right = neuro ? 'D' : 'G'
  const letter = (s: string) => (lang === 'fr' ? s : s === 'D' ? 'R' : 'L')
  return (
    <div className="viewer-canvas" ref={box} onWheel={onWheel}>
      <canvas ref={canvas} style={{ width: fit.w, height: fit.h }} tabIndex={0} onKeyDown={onKey} onClick={onClick}
        aria-label={`${t.slice} ${slice + 1} / ${Z}`} />
      <span className="orient" style={{ left: `calc(50% - ${fit.w / 2}px - 4px)`, top: '50%' }} title={(t as any)[left]}>{letter(left)}</span>
      <span className="orient" style={{ left: `calc(50% + ${fit.w / 2}px - 8px)`, top: '50%' }} title={(t as any)[right]}>{letter(right)}</span>
      <span className="orient" style={{ top: `calc(50% - ${fit.h / 2}px)`, left: '50%' }}>A</span>
    </div>
  )
}
