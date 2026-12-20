/**
 * The fracture sites the Landmarks tab draws on the X-rays, taken from data/findings/fractures.json.
 *
 * Privacy rule: that file can hold free-text notes, so it is never served or exported whole.
 * trimFractureFindings() rebuilds each record field by field, so only the fields typed here leave it.
 */
import type { Side, Vec2 } from './types'

type FractureConfidence = 'clear' | 'probable' | 'uncertain' | 'not visible'

/** One fracture on one X-ray. Pixels are canonical stage 1 pixels; mm are real anatomy. */
export interface FractureSiteView {
  /** true: seen on this view; 'uncertain': a possible sign; false: not visible here. */
  visible: boolean | 'uncertain'
  confidence?: FractureConfidence
  /** The break as a line across the bone. */
  polyline_px?: Vec2[]
  /** A second break line, where the findings trace one (it may meet the first). */
  second_polyline_px?: Vec2[]
  center_px?: Vec2
  /** The area of a small break, as an ellipse around center_px. */
  extent_px?: { rx: number; ry: number }
  /** Radius within which the marked spot very probably lies. */
  uncertainty_mm?: number
  /** Not visible here: where the 3D placement says it should be. */
  predicted_center_px?: Vec2
  prediction_uncertainty_px?: number
  /** When the findings give no radius for a prediction: the fracture's 3D location uncertainty. */
  prediction_uncertainty_mm?: number
}

export interface FractureSite {
  id: string
  side: Side
  bone: string
  label: string
  confidence: FractureConfidence
  /** Keyed by image name, as in the stage 1 manifest. */
  views: Record<string, FractureSiteView>
}

export interface FractureSites {
  fractures: FractureSite[]
}

const CONFIDENCES: readonly string[] = ['clear', 'probable', 'uncertain', 'not visible']
const ID_RE = /^[A-Za-z0-9._-]{1,80}$/

type Obj = Record<string, unknown>
const obj = (v: unknown): Obj | undefined => (v && typeof v === 'object' && !Array.isArray(v) ? (v as Obj) : undefined)
const num = (v: unknown): number | undefined => (typeof v === 'number' && Number.isFinite(v) ? v : undefined)
const pos = (v: unknown): number | undefined => {
  const n = num(v)
  return n !== undefined && n > 0 ? n : undefined
}
const vec2 = (v: unknown): Vec2 | undefined => {
  if (!Array.isArray(v) || v.length !== 2) return undefined
  const [x, y] = [num(v[0]), num(v[1])]
  return x === undefined || y === undefined ? undefined : [x, y]
}
const confidence = (v: unknown): FractureConfidence | undefined =>
  typeof v === 'string' && CONFIDENCES.includes(v) ? (v as FractureConfidence) : undefined
/** Short plain text, such as a label; anything else is dropped. */
const text = (v: unknown, max = 120): string | undefined =>
  typeof v === 'string' && v.length > 0 && v.length <= max && !/[\n\r<>]/.test(v) ? v : undefined

function trimView(v: Obj, fractureUncertaintyMm: number | undefined): FractureSiteView | null {
  const visible = v.visible === true || v.visible === false || v.visible === 'uncertain' ? v.visible : undefined
  if (visible === undefined) return null
  const out: FractureSiteView = { visible }
  const c = confidence(v.confidence)
  if (c) out.confidence = c
  if (visible !== false) {
    const polyline = (raw: unknown): Vec2[] | undefined => {
      const line = Array.isArray(raw) ? raw.map(vec2) : []
      return line.length >= 2 && line.every((p) => p) ? (line as Vec2[]) : undefined
    }
    const first = polyline(v.polyline_px)
    if (first) out.polyline_px = first
    const second = polyline(v.second_polyline_px)
    if (second) out.second_polyline_px = second
    const center = vec2(v.center_px)
    if (center) out.center_px = center
    const ext = obj(v.extent_px)
    const rx = pos(ext?.rx)
    const ry = pos(ext?.ry)
    if (rx !== undefined && ry !== undefined) out.extent_px = { rx, ry }
    const u = pos(v.uncertainty_mm)
    if (u !== undefined) out.uncertainty_mm = u
  } else {
    const p = vec2(v.predicted_center_px)
    if (p) {
      out.predicted_center_px = p
      const r = pos(v.prediction_uncertainty_px)
      if (r !== undefined) out.prediction_uncertainty_px = r
      else if (fractureUncertaintyMm !== undefined) out.prediction_uncertainty_mm = fractureUncertaintyMm
    }
  }
  return out
}

/** `fitDocs` are the parsed data/fit/<side>_fractures.json files, for labels the findings don't give. */
export function trimFractureFindings(findings: unknown, fitDocs: unknown[] = []): FractureSites {
  const fitLabels = new Map<string, string | undefined>()
  for (const doc of fitDocs) {
    const list = obj(doc)?.fractures
    if (!Array.isArray(list)) continue
    for (const f of list.map(obj)) {
      if (f && typeof f.id === 'string') fitLabels.set(f.id, text(f.label))
    }
  }

  const fractures: FractureSite[] = []
  const list = obj(findings)?.fractures
  for (const f of Array.isArray(list) ? list.map(obj) : []) {
    if (!f) continue
    const id = typeof f.id === 'string' && ID_RE.test(f.id) ? f.id : undefined
    const side = f.side === 'left' || f.side === 'right' ? f.side : undefined
    const bone = text(f.bone, 40)
    if (!id || !side || !bone) continue
    const views: Record<string, FractureSiteView> = {}
    const uncertaintyMm = pos(obj(obj(f.location_3d))?.uncertainty_mm)
    for (const [name, v] of Object.entries(obj(f.views) ?? {})) {
      const o = obj(v)
      const view = ID_RE.test(name) && o ? trimView(o, uncertaintyMm) : null
      if (view) views[name] = view
    }
    fractures.push({
      id,
      side,
      bone,
      label: text(f.label) ?? fitLabels.get(id) ?? `${bone.charAt(0).toUpperCase()}${bone.slice(1)} fracture`,
      confidence: confidence(f.confidence) ?? 'uncertain',
      views,
    })
  }
  return { fractures }
}
