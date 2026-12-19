import { useCallback, useEffect, useLayoutEffect, useRef } from 'react'
import type { Catalog, ImageInfo, ImageMarks, RawImage, Target, Vec2 } from '../lib/types'
import { FRACTURE_RED, type FractureOnImage, type FractureShape } from './fractures'

/** A request to centre the view on a spot (a fracture), zoomed so `r` image pixels sit well inside it. */
export interface FocusRequest {
  x: number
  y: number
  r: number
  token: number
}

export interface HoverInfo {
  x: number
  y: number
  value: number | null
  label: number | null
}

interface Props {
  image: RawImage
  info: ImageInfo
  marks: ImageMarks | undefined
  catalog: Catalog
  selected: Target | null
  windowRange: [number, number]
  dimUnusable: boolean
  fitToken: number
  /** Fractures drawn on this X-ray (in red), the selected one emphasised. */
  fractures: FractureOnImage[]
  showFractures: boolean
  selectedFractureId: string | null
  focus: FocusRequest | null
  onSelectMark: (id: string) => void
  onSelectFracture: (id: string) => void
  onHover: (h: HoverInfo | null) => void
  /**
   * Optional: paints over the X-ray, under the marks, in the current zoom and pan. Image pixel x spans
   * screen [tx + x*s, tx + (x+1)*s). Used by the Visual Verification tab; the Landmarks tab passes none.
   */
  underlay?: (ctx: CanvasRenderingContext2D, view: { s: number; tx: number; ty: number }) => void
}

interface View {
  s: number
  tx: number
  ty: number
}

/** A pointer press: pans once it moves, or selects the mark under it if released in place. */
interface Press {
  startX: number
  startY: number
  tx0: number
  ty0: number
  hitId: string | null
  fractureId: string | null
  moved: boolean
  touch: boolean
}

/** Two fingers down: zoom by their spread and pan by their midpoint. */
interface Pinch {
  d0: number
  mx0: number
  my0: number
  view0: View
}

// Fingers are less precise than a mouse, so touch gets a wider reach and more slack before a tap becomes a drag.
const HIT_RADIUS = { mouse: 9, touch: 22 }
const CLICK_SLOP = { mouse: 4, touch: 10 }
const DOUBLE_TAP_MS = 320
const DOUBLE_TAP_PX = 30
const MIN_SCALE = 0.03
const MAX_SCALE = 12
const clampScale = (s: number) => Math.min(MAX_SCALE, Math.max(MIN_SCALE, s))

// Fractures: red rings that stay findable when zoomed right out, with a dark casing so they read on
// both bone (white) and air (black).
const FRACTURE_FILL = 'rgba(255, 59, 48, 0.12)'
const CASING = 'rgba(0, 0, 0, 0.7)'
const MIN_RING = 14
const ringRadius = (sh: FractureShape, s: number) => Math.max(MIN_RING, sh.ring * s)
/** Zoomed out further than this, the break line is drawn as a line and its ring is tinted to stand out. */
const DETAIL_SCALE = 0.6

/** A polyline moved sideways by d screen pixels (to the left of its direction for d > 0). */
function offsetLine(pts: Vec2[], d: number): Vec2[] {
  return pts.map(([x, y], i) => {
    const [ax, ay] = pts[Math.max(0, i - 1)]
    const [bx, by] = pts[Math.min(pts.length - 1, i + 1)]
    const len = Math.hypot(bx - ax, by - ay) || 1
    return [x + ((by - ay) / len) * d, y - ((bx - ax) / len) * d]
  })
}

interface Box {
  id: string
  x: number
  y: number
  w: number
  h: number
}

/** Split text into lines no wider than maxW (at the context's current font). */
function wrap(ctx: CanvasRenderingContext2D, text: string, maxW: number): string[] {
  const lines: string[] = []
  let line = ''
  for (const word of text.split(' ')) {
    const next = line ? `${line} ${word}` : word
    if (line && ctx.measureText(next).width > maxW) {
      lines.push(line)
      line = word
    } else line = next
  }
  if (line) lines.push(line)
  return lines
}

/** Shows one X-ray with its landmarks. View only: zoom, pan and select, no editing. */
export function ImageCanvas(props: Props) {
  const { image, info, marks, catalog, selected, windowRange, dimUnusable, fitToken } = props
  const wrapRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const offRef = useRef<HTMLCanvasElement | null>(null)
  const pixelsRef = useRef<ImageData | null>(null)
  const viewRef = useRef<View>({ s: 1, tx: 0, ty: 0 })
  const pressRef = useRef<Press | null>(null)
  const pointersRef = useRef(new Map<number, Vec2>())
  const pinchRef = useRef<Pinch | null>(null)
  const lastTapRef = useRef<{ t: number; x: number; y: number } | null>(null)
  const animRef = useRef(0)
  const hoverIdRef = useRef<string | null>(null)
  const labelBoxesRef = useRef<Box[]>([])
  const sizedRef = useRef(false)
  const pendingFocusRef = useRef<FocusRequest | null>(null)
  const propsRef = useRef(props)
  propsRef.current = props

  const toImage = useCallback((sx: number, sy: number): Vec2 => {
    const { s, tx, ty } = viewRef.current
    return [(sx - tx) / s - 0.5, (sy - ty) / s - 0.5]
  }, [])
  const toScreen = useCallback((x: number, y: number): Vec2 => {
    const { s, tx, ty } = viewRef.current
    return [tx + (x + 0.5) * s, ty + (y + 0.5) * s]
  }, [])

  const draw = useCallback(() => {
    const canvas = canvasRef.current
    const off = offRef.current
    if (!canvas || !off) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    const p = propsRef.current
    const dpr = window.devicePixelRatio || 1
    const cw = canvas.width / dpr
    const ch = canvas.height / dpr
    const { s, tx, ty } = viewRef.current
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.fillStyle = '#0b0d10'
    ctx.fillRect(0, 0, cw, ch)
    ctx.imageSmoothingEnabled = s < 2
    ctx.imageSmoothingQuality = 'high'
    ctx.drawImage(off, tx, ty, p.image.width * s, p.image.height * s)
    if (p.underlay) {
      ctx.save()
      p.underlay(ctx, viewRef.current)
      ctx.restore()
    }

    const groups = p.catalog.rigid_groups
    const byId = new Map<string, { group: string; name: string }>()
    for (const t of [...p.catalog.points, ...p.catalog.lines]) byId.set(t.id, t)
    const sigmaPx = (c: keyof Catalog['confidence_levels']) => p.catalog.confidence_levels[c].sigma_mm / p.info.spacingMm
    const selId = p.selected?.id
    const hoverId = hoverIdRef.current
    const showNames = s >= 0.45

    const label = (text: string, x: number, y: number, color: string) => {
      ctx.font = '600 12px system-ui, sans-serif'
      ctx.lineWidth = 3
      ctx.strokeStyle = 'rgba(0,0,0,0.85)'
      ctx.strokeText(text, x, y)
      ctx.fillStyle = color
      ctx.fillText(text, x, y)
    }

    // Fractures go on top of the landmarks, with their labels last of all.
    const drawFractures = () => {
      const boxes: Box[] = []
      labelBoxesRef.current = boxes
      if (!p.showFractures) return
      const stroke = (width: number, dash: number[]) => {
        ctx.setLineDash(dash)
        ctx.lineWidth = width + 2.5
        ctx.strokeStyle = CASING
        ctx.stroke()
        ctx.lineWidth = width
        ctx.strokeStyle = FRACTURE_RED
        ctx.stroke()
        ctx.setLineDash([])
      }
      const placed: { f: FractureOnImage; cx: number; cy: number; r: number; sel: boolean }[] = []
      for (const f of p.fractures) {
        const sh = f.shape
        const [cx, cy] = toScreen(sh.centre[0], sh.centre[1])
        const r = ringRadius(sh, s)
        const sel = f.id === p.selectedFractureId
        const w = sel ? 3 : 2
        const predicted = sh.state === 'predicted'
        // The ring: the break very probably lies inside it. Dashed when it can't be seen on this X-ray.
        ctx.beginPath()
        ctx.arc(cx, cy, r, 0, Math.PI * 2)
        if (!predicted && s < DETAIL_SCALE) {
          ctx.fillStyle = FRACTURE_FILL
          ctx.fill()
        }
        stroke(w, predicted ? [8, 6] : [])
        if (predicted) {
          ctx.beginPath()
          ctx.arc(cx, cy, 3, 0, Math.PI * 2)
          stroke(1.5, [])
        }
        // The break itself. Zoomed in, a line on top would hide the dark line on the X-ray, so it is
        // drawn as two rails either side of it, its uncertainty apart.
        if (sh.lines) {
          ctx.lineCap = 'round'
          ctx.lineJoin = 'round'
          for (const line of sh.lines) {
            const pts = line.map(([x, y]) => toScreen(x, y))
            const paths = s < DETAIL_SCALE ? [pts] : [-1, 1].map((k) => offsetLine(pts, k * ((sh.lineUncertainty ?? 0) * s + 3)))
            for (const path of paths) {
              ctx.beginPath()
              path.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)))
              stroke(w + 0.5, [])
            }
          }
          ctx.lineCap = 'butt'
          ctx.lineJoin = 'miter'
        } else if (sh.extent) {
          // A small break: the outline of the area that shows it.
          ctx.beginPath()
          ctx.ellipse(cx, cy, Math.max(4, sh.extent.rx * s), Math.max(4, sh.extent.ry * s), 0, 0, Math.PI * 2)
          stroke(w, sh.state === 'possible' ? [5, 4] : [])
        }
        placed.push({ f, cx, cy, r, sel })
      }
      // Labels: beside the ring, kept inside the canvas.
      for (const { f, cx, cy, r, sel } of placed) {
        if (cx + r < 0 || cy + r < 0 || cx - r > cw || cy - r > ch) continue
        const maxW = Math.min(260, cw - 28)
        ctx.font = '600 12px system-ui, sans-serif'
        const title = wrap(ctx, f.title, maxW)
        ctx.font = '11px system-ui, sans-serif'
        const note = wrap(ctx, f.note, maxW)
        let tw = 0
        ctx.font = '600 12px system-ui, sans-serif'
        for (const t of title) tw = Math.max(tw, ctx.measureText(t).width)
        ctx.font = '11px system-ui, sans-serif'
        for (const t of note) tw = Math.max(tw, ctx.measureText(t).width)
        const bw = Math.ceil(tw) + 14
        const bh = title.length * 15 + note.length * 14 + 9
        let bx = cx + r + 8
        let by = cy - bh / 2
        if (bx + bw > cw - 6) bx = cx - r - 8 - bw
        if (bx < 6) {
          bx = cx - bw / 2
          by = cy + r + 8
          if (by + bh > ch - 6) by = cy - r - 8 - bh
        }
        bx = Math.min(Math.max(6, bx), cw - bw - 6)
        by = Math.min(Math.max(6, by), ch - bh - 6)
        ctx.beginPath()
        ctx.roundRect(bx, by, bw, bh, 6)
        ctx.fillStyle = 'rgba(28, 10, 10, 0.9)'
        ctx.fill()
        ctx.lineWidth = sel ? 2 : 1
        ctx.strokeStyle = FRACTURE_RED
        ctx.stroke()
        ctx.textBaseline = 'alphabetic'
        let ty = by + 16
        ctx.font = '600 12px system-ui, sans-serif'
        ctx.fillStyle = '#ff9a93'
        for (const t of title) {
          ctx.fillText(t, bx + 7, ty)
          ty += 15
        }
        ctx.font = '11px system-ui, sans-serif'
        ctx.fillStyle = '#e8d6d4'
        for (const t of note) {
          ctx.fillText(t, bx + 7, ty - 1)
          ty += 14
        }
        boxes.push({ id: f.id, x: bx, y: by, w: bw, h: bh })
      }
    }

    const m = p.marks
    if (!m) return drawFractures()
    for (const [id, pt] of Object.entries(m.points)) {
      const def = byId.get(id)
      const color = def ? groups[def.group]?.color ?? '#fff' : '#fff'
      const [sx, sy] = toScreen(pt.x, pt.y)
      const r = Math.max(5, sigmaPx(pt.confidence) * s)
      const isSel = id === selId
      ctx.strokeStyle = color
      ctx.lineWidth = isSel ? 3 : 1.5
      // Ten dashes whatever the ring's size: a small ring with four, around the cross, reads as a swastika.
      const dash = (Math.PI * 2 * r) / 10
      ctx.setLineDash(pt.confidence === 'sure' ? [] : pt.confidence === 'approx' ? [dash * 0.6, dash * 0.4] : [dash * 0.35, dash * 0.65])
      ctx.beginPath()
      ctx.arc(sx, sy, r, 0, Math.PI * 2)
      ctx.stroke()
      ctx.setLineDash([])
      ctx.beginPath()
      ctx.moveTo(sx - 4, sy)
      ctx.lineTo(sx + 4, sy)
      ctx.moveTo(sx, sy - 4)
      ctx.lineTo(sx, sy + 4)
      ctx.stroke()
      if (showNames || isSel || id === hoverId) label(def?.name ?? id, sx + r + 4, sy + 4, color)
    }
    for (const [id, ln] of Object.entries(m.lines)) {
      const def = byId.get(id)
      const color = def ? groups[def.group]?.color ?? '#fff' : '#fff'
      const [ax, ay] = toScreen(ln.p0[0], ln.p0[1])
      const [bx, by] = toScreen(ln.p1[0], ln.p1[1])
      const isSel = id === selId
      ctx.strokeStyle = color
      ctx.lineWidth = isSel ? 3 : 1.5
      ctx.setLineDash(ln.confidence === 'sure' ? [] : [6, 4])
      ctx.beginPath()
      ctx.moveTo(ax, ay)
      ctx.lineTo(bx, by)
      ctx.stroke()
      ctx.setLineDash([])
      for (const [hx, hy] of [
        [ax, ay],
        [bx, by],
      ]) {
        ctx.strokeRect(hx - 4, hy - 4, 8, 8)
      }
      if (showNames || isSel || id === hoverId) label(def?.name ?? id, (ax + bx) / 2 + 8, (ay + by) / 2, color)
    }
    drawFractures()
  }, [toScreen])

  // Render the image through the window into an offscreen canvas.
  useEffect(() => {
    const { width: w, height: h, pixels, labels } = image
    const off = offRef.current ?? document.createElement('canvas')
    off.width = w
    off.height = h
    const ctx = off.getContext('2d')
    if (!ctx) return
    const [lo, hi] = windowRange
    const span = Math.max(1, hi - lo)
    const lut = new Uint8Array(4096)
    for (let v = 0; v < 4096; v++) {
      // MONOCHROME1: low values are bone, shown white.
      const t = Math.min(1, Math.max(0, (hi - v) / span))
      lut[v] = Math.round(t * 255)
    }
    // Reuse the pixel buffer while the contrast sliders move: these images are up to ~27 MB each as RGBA.
    let data = pixelsRef.current
    if (!data || data.width !== w || data.height !== h) {
      data = ctx.createImageData(w, h)
      pixelsRef.current = data
    }
    const out = new Uint32Array(data.data.buffer)
    for (let i = 0; i < pixels.length; i++) {
      const g = lut[pixels[i] & 4095]
      if (dimUnusable && labels[i] === 0) {
        const d = (g * 0.25) | 0
        out[i] = 0xff000000 | ((d + 45) << 16) | ((d + 10) << 8) | d
      } else {
        out[i] = 0xff000000 | (g << 16) | (g << 8) | g
      }
    }
    ctx.putImageData(data, 0, 0)
    offRef.current = off
    draw()
  }, [image, windowRange, dimUnusable, draw])

  /** The view that fits the whole image in the canvas, with a small margin. */
  const fitView = useCallback((): View | null => {
    const canvas = canvasRef.current
    if (!canvas) return null
    const dpr = window.devicePixelRatio || 1
    const cw = canvas.width / dpr
    const ch = canvas.height / dpr
    const s = Math.min(cw / image.width, ch / image.height) * 0.96
    return { s, tx: (cw - image.width * s) / 2, ty: (ch - image.height * s) / 2 }
  }, [image])

  const fit = useCallback(() => {
    const v = fitView()
    if (!v) return
    cancelAnimationFrame(animRef.current)
    viewRef.current = v
    draw()
  }, [fitView, draw])

  /** The view centred on a focus request, zoomed in enough to see the spot but keep its surroundings. */
  const focusView = useCallback(
    (f: FocusRequest): View | null => {
      const home = fitView()
      const canvas = canvasRef.current
      if (!home || !canvas) return null
      const dpr = window.devicePixelRatio || 1
      const cw = canvas.width / dpr
      const ch = canvas.height / dpr
      const s = clampScale(Math.max(home.s, Math.min(1.5, Math.min(cw, ch) / Math.max(f.r * 10, 520))))
      return { s, tx: cw / 2 - (f.x + 0.5) * s, ty: ch / 2 - (f.y + 0.5) * s }
    },
    [fitView],
  )

  /** Glide to a view (used by double-tap), so it's clear where the zoom went. */
  const animateTo = useCallback(
    (to: View) => {
      cancelAnimationFrame(animRef.current)
      const from = { ...viewRef.current }
      const t0 = performance.now()
      const step = (now: number) => {
        const k = Math.min(1, (now - t0) / 220)
        const e = 1 - (1 - k) ** 3
        viewRef.current = { s: from.s + (to.s - from.s) * e, tx: from.tx + (to.tx - from.tx) * e, ty: from.ty + (to.ty - from.ty) * e }
        draw()
        if (k < 1) animRef.current = requestAnimationFrame(step)
      }
      animRef.current = requestAnimationFrame(step)
    },
    [draw],
  )

  // Keep the canvas sized to its container, holding the middle of the view still when it changes size
  // (for example when a phone turns).
  useLayoutEffect(() => {
    const wrap = wrapRef.current
    const canvas = canvasRef.current
    if (!wrap || !canvas) return
    let last: { width: number; height: number } | null = null
    const ro = new ResizeObserver(() => {
      const dpr = window.devicePixelRatio || 1
      const { width, height } = wrap.getBoundingClientRect()
      canvas.width = Math.max(1, Math.round(width * dpr))
      canvas.height = Math.max(1, Math.round(height * dpr))
      canvas.style.width = `${width}px`
      canvas.style.height = `${height}px`
      if (!last) {
        // First size: show the whole X-ray, or the spot a fracture's button asked for.
        const f = pendingFocusRef.current
        pendingFocusRef.current = null
        const v = f && focusView(f)
        if (v) {
          viewRef.current = v
          draw()
        } else fit()
        sizedRef.current = true
      } else {
        const v = viewRef.current
        viewRef.current = { ...v, tx: v.tx + (width - last.width) / 2, ty: v.ty + (height - last.height) / 2 }
        draw()
      }
      last = { width, height }
    })
    ro.observe(wrap)
    return () => ro.disconnect()
  }, [fit, focusView, draw])

  useEffect(() => fit(), [fit, fitToken, info.name])
  const { focus, fractures, showFractures, selectedFractureId } = props
  useEffect(() => {
    if (!focus) return
    if (!sizedRef.current) {
      pendingFocusRef.current = focus
      return
    }
    const v = focusView(focus)
    if (v) animateTo(v)
  }, [focus, focusView, animateTo])
  useEffect(() => draw(), [draw, marks, selected, catalog, fractures, showFractures, selectedFractureId])
  useEffect(() => draw(), [draw, props.underlay])

  // Let go of the big canvases as soon as this image is closed. iOS Safari caps total canvas memory
  // and frees it lazily otherwise.
  useEffect(
    () => () => {
      cancelAnimationFrame(animRef.current)
      for (const c of [offRef.current, canvasRef.current]) {
        if (c) {
          c.width = 0
          c.height = 0
        }
      }
      offRef.current = null
      pixelsRef.current = null
    },
    [],
  )

  // Wheel zoom around the cursor (non-passive so the page doesn't scroll). On touch screens, stop the
  // browser from zooming or scrolling the page while fingers are on the image: the canvas handles them.
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const onWheel = (e: WheelEvent) => {
      e.preventDefault()
      cancelAnimationFrame(animRef.current)
      const rect = canvas.getBoundingClientRect()
      const sx = e.clientX - rect.left
      const sy = e.clientY - rect.top
      const v = viewRef.current
      const factor = Math.exp(-e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.0015))
      const s = clampScale(v.s * factor)
      const k = s / v.s
      viewRef.current = { s, tx: sx - (sx - v.tx) * k, ty: sy - (sy - v.ty) * k }
      draw()
    }
    const block = (e: Event) => e.preventDefault()
    canvas.addEventListener('wheel', onWheel, { passive: false })
    canvas.addEventListener('touchmove', block, { passive: false })
    // Safari-only pinch events; cancelling them keeps the page itself from zooming.
    canvas.addEventListener('gesturestart', block)
    canvas.addEventListener('gesturechange', block)
    return () => {
      canvas.removeEventListener('wheel', onWheel)
      canvas.removeEventListener('touchmove', block)
      canvas.removeEventListener('gesturestart', block)
      canvas.removeEventListener('gesturechange', block)
    }
  }, [draw])

  /** The mark (a point, or either end of a line) nearest the screen position, if within reach. */
  const hitTest = (sx: number, sy: number, radius: number): string | null => {
    const m = propsRef.current.marks
    if (!m) return null
    let best: { id: string; d: number } | null = null
    const consider = (id: string, x: number, y: number) => {
      const [px, py] = toScreen(x, y)
      const d = Math.hypot(px - sx, py - sy)
      if (d <= radius && (!best || d < best.d)) best = { id, d }
    }
    for (const [id, pt] of Object.entries(m.points)) consider(id, pt.x, pt.y)
    for (const [id, ln] of Object.entries(m.lines)) {
      consider(id, ln.p0[0], ln.p0[1])
      consider(id, ln.p1[0], ln.p1[1])
    }
    return (best as { id: string; d: number } | null)?.id ?? null
  }

  /** The fracture whose label or ring is under the screen position, if any. */
  const hitFracture = (sx: number, sy: number, radius: number): string | null => {
    const p = propsRef.current
    if (!p.showFractures) return null
    const box = labelBoxesRef.current.find((b) => sx >= b.x && sx <= b.x + b.w && sy >= b.y && sy <= b.y + b.h)
    if (box) return box.id
    let best: { id: string; d: number } | null = null
    for (const f of p.fractures) {
      const [cx, cy] = toScreen(f.shape.centre[0], f.shape.centre[1])
      const d = Math.hypot(sx - cx, sy - cy)
      if (d <= Math.max(radius, ringRadius(f.shape, viewRef.current.s)) && (!best || d < best.d)) best = { id: f.id, d }
    }
    return best?.id ?? null
  }

  const local = (e: React.PointerEvent): Vec2 => {
    const rect = canvasRef.current!.getBoundingClientRect()
    return [e.clientX - rect.left, e.clientY - rect.top]
  }

  const startPinch = () => {
    const [[ax, ay], [bx, by]] = [...pointersRef.current.values()]
    pinchRef.current = {
      d0: Math.max(1, Math.hypot(bx - ax, by - ay)),
      mx0: (ax + bx) / 2,
      my0: (ay + by) / 2,
      view0: { ...viewRef.current },
    }
  }

  /** Double-tap: zoom in on that spot, or back out to the whole image if already zoomed in. */
  const onDoubleTap = (sx: number, sy: number) => {
    const home = fitView()
    if (!home) return
    const v = viewRef.current
    if (v.s > home.s * 1.15) animateTo(home)
    else {
      const s = clampScale(home.s * 3)
      const k = s / v.s
      animateTo({ s, tx: sx - (sx - v.tx) * k, ty: sy - (sy - v.ty) * k })
    }
  }

  const onPointerDown = (e: React.PointerEvent) => {
    const touch = e.pointerType !== 'mouse'
    if (!touch && e.button !== 0 && e.button !== 1) return
    cancelAnimationFrame(animRef.current)
    const [sx, sy] = local(e)
    canvasRef.current!.setPointerCapture(e.pointerId)
    const pointers = pointersRef.current
    pointers.set(e.pointerId, [sx, sy])
    if (pointers.size === 2) {
      // A second finger turns the gesture into a pinch; the first finger's tap no longer counts.
      pressRef.current = null
      lastTapRef.current = null
      startPinch()
      return
    }
    if (pointers.size > 2) return
    const v = viewRef.current
    const reach = touch ? HIT_RADIUS.touch : HIT_RADIUS.mouse
    const hitId = e.button === 0 ? hitTest(sx, sy, reach) : null
    const fractureId = e.button === 0 && !hitId ? hitFracture(sx, sy, reach) : null
    pressRef.current = { startX: sx, startY: sy, tx0: v.tx, ty0: v.ty, hitId, fractureId, moved: false, touch }
  }

  const onPointerMove = (e: React.PointerEvent) => {
    const [sx, sy] = local(e)
    const pointers = pointersRef.current
    if (pointers.has(e.pointerId)) pointers.set(e.pointerId, [sx, sy])
    const canvas = canvasRef.current!

    const pinch = pinchRef.current
    if (pinch && pointers.size >= 2) {
      const [[ax, ay], [bx, by]] = [...pointers.values()]
      const mx = (ax + bx) / 2
      const my = (ay + by) / 2
      const v0 = pinch.view0
      const s = clampScale((v0.s * Math.hypot(bx - ax, by - ay)) / pinch.d0)
      // Keep the image point that was under the fingers' midpoint under it now.
      viewRef.current = { s, tx: mx - ((pinch.mx0 - v0.tx) * s) / v0.s, ty: my - ((pinch.my0 - v0.ty) * s) / v0.s }
      draw()
      return
    }

    const press = pressRef.current
    if (press) {
      const slop = press.touch ? CLICK_SLOP.touch : CLICK_SLOP.mouse
      if (Math.hypot(sx - press.startX, sy - press.startY) > slop) press.moved = true
      if (press.moved) {
        viewRef.current = { ...viewRef.current, tx: press.tx0 + sx - press.startX, ty: press.ty0 + sy - press.startY }
        canvas.style.cursor = 'grabbing'
        draw()
      }
    } else if (e.pointerType === 'mouse') {
      const hid = hitTest(sx, sy, HIT_RADIUS.mouse)
      if (hid !== hoverIdRef.current) {
        hoverIdRef.current = hid
        draw()
      }
      canvas.style.cursor = hid || hitFracture(sx, sy, HIT_RADIUS.mouse) ? 'pointer' : 'grab'
    }
    // The pixel readout follows the mouse; there's no hover on a touch screen.
    if (e.pointerType !== 'mouse') return
    const [ix, iy] = toImage(sx, sy)
    const xi = Math.round(ix)
    const yi = Math.round(iy)
    if (xi >= 0 && yi >= 0 && xi < image.width && yi < image.height) {
      const k = yi * image.width + xi
      props.onHover({ x: ix, y: iy, value: image.pixels[k], label: image.labels[k] })
    } else props.onHover({ x: ix, y: iy, value: null, label: null })
  }

  const onPointerUp = (e: React.PointerEvent) => {
    const pointers = pointersRef.current
    pointers.delete(e.pointerId)
    if (pinchRef.current) {
      if (pointers.size < 2) {
        pinchRef.current = null
        // One finger still down: carry on panning with it rather than jumping.
        const rest = [...pointers.values()][0]
        if (rest) {
          const v = viewRef.current
          pressRef.current = {
            startX: rest[0],
            startY: rest[1],
            tx0: v.tx,
            ty0: v.ty,
            hitId: null,
            fractureId: null,
            moved: true,
            touch: true,
          }
        }
      }
      return
    }
    const press = pressRef.current
    pressRef.current = null
    if (!press) return
    if (!press.moved) {
      if (press.hitId) props.onSelectMark(press.hitId)
      else if (press.fractureId) props.onSelectFracture(press.fractureId)
      if (press.touch) {
        const last = lastTapRef.current
        const now = e.timeStamp
        if (last && now - last.t < DOUBLE_TAP_MS && Math.hypot(press.startX - last.x, press.startY - last.y) < DOUBLE_TAP_PX) {
          lastTapRef.current = null
          onDoubleTap(press.startX, press.startY)
        } else lastTapRef.current = { t: now, x: press.startX, y: press.startY }
      }
    } else lastTapRef.current = null
    canvasRef.current!.style.cursor = press.hitId || press.fractureId ? 'pointer' : 'grab'
  }

  const onPointerCancel = (e: React.PointerEvent) => {
    pointersRef.current.delete(e.pointerId)
    pressRef.current = null
    if (pointersRef.current.size < 2) pinchRef.current = null
  }

  return (
    <div ref={wrapRef} className="canvas-wrap">
      <canvas
        ref={canvasRef}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerCancel}
        onPointerLeave={() => props.onHover(null)}
        onContextMenu={(e) => e.preventDefault()}
      />
    </div>
  )
}
