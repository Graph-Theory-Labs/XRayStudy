/**
 * The fracture sites the Landmarks tab draws on the X-rays: a whitelisted subset of
 * data/findings/fractures.json.
 *
 * That file is personal health data and can hold free-text notes, so it is never served or
 * exported whole. The dev route
 * (GET /api/fracture-sites in dev-server/bonesData.ts) sends trimFractureFindings() of it, and the
 * static export (scripts/export-static.mjs) writes exactly what that route sends. So the dev
 * server and the public copy hold the same fields, and only these:
 *
 *   per fracture  id, side, bone, label, confidence, kind
 *   per view      visible, confidence, and the 2D drawing fields, in canonical stage 1 pixels
 *                 (the frame the Landmarks canvas draws in, left sides mirrored):
 *                 polyline_px, second_polyline_px, centre_px, extent_px, uncertainty_mm,
 *                 predicted_centre_px, prediction_uncertainty_px (or prediction_uncertainty_mm)
 *
 * Every value is rebuilt field by field and type-checked; no object from the file is passed
 * through. So a field added to the findings later can't reach the app until it is added here.
 *
 * `label` and `kind` aren't in the findings file: they come from the 3D placement
 * (data/fit/<side>_fractures.json, written by src/bones/fit/fractures.py), whose files the app
 * already serves for the 3D tab.
 *
 * Plain TypeScript with no imports. The app imports only its types.
 */

export type Vec2 = [number, number]
export type FractureConfidence = 'clear' | 'probable' | 'uncertain' | 'not visible'

/** One fracture on one X-ray. Pixels are canonical stage 1 pixels; mm are real anatomy. */
export interface FractureSiteView {
  /** true: seen on this view; 'uncertain': a possible sign; false: not visible here. */
  visible: boolean | 'uncertain'
  confidence?: FractureConfidence
  /** The break as a line across the bone. */
  polyline_px?: Vec2[]
  /** A second break line, where the findings trace one (it may meet the first). */
  second_polyline_px?: Vec2[]
  centre_px?: Vec2
  /** The area of a small break, as an ellipse around centre_px. */
  extent_px?: { rx: number; ry: number }
  /** Radius within which the marked spot very probably lies. */
  uncertainty_mm?: number
  /** Not visible here: where the 3D placement says it should be. */
  predicted_centre_px?: Vec2
  prediction_uncertainty_px?: number
  /** When the findings give no radius for a prediction: the fracture's 3D location uncertainty. */
  prediction_uncertainty_mm?: number
}

export interface FractureSite {
  id: string
  side: 'left' | 'right'
  bone: string
  label: string
  confidence: FractureConfidence
  kind?: string
  /** Keyed by image name, as in the stage 1 manifest. */
  views: Record<string, FractureSiteView>
}

export interface FractureSites {
  about: string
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
    const centre = vec2(v.centre_px)
    if (centre) out.centre_px = centre
    const ext = obj(v.extent_px)
    const rx = pos(ext?.rx)
    const ry = pos(ext?.ry)
    if (rx !== undefined && ry !== undefined) out.extent_px = { rx, ry }
    const u = pos(v.uncertainty_mm)
    if (u !== undefined) out.uncertainty_mm = u
  } else {
    const p = vec2(v.predicted_centre_px)
    if (p) {
      out.predicted_centre_px = p
      const r = pos(v.prediction_uncertainty_px)
      if (r !== undefined) out.prediction_uncertainty_px = r
      else if (fractureUncertaintyMm !== undefined) out.prediction_uncertainty_mm = fractureUncertaintyMm
    }
  }
  return out
}

/**
 * The public subset of data/findings/fractures.json. `fitDocs` are the parsed
 * data/fit/<side>_fractures.json files (any that exist), for each fracture's label and kind.
 */
export function trimFractureFindings(findings: unknown, fitDocs: unknown[] = []): FractureSites {
  const fromFit = new Map<string, { label?: string; kind?: string }>()
  for (const doc of fitDocs) {
    const list = obj(doc)?.fractures
    if (!Array.isArray(list)) continue
    for (const f of list.map(obj)) {
      if (f && typeof f.id === 'string') fromFit.set(f.id, { label: text(f.label), kind: text(f.kind, 20) })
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
    const fit = fromFit.get(id)
    const views: Record<string, FractureSiteView> = {}
    const uncertaintyMm = pos(obj(obj(f.location_3d))?.uncertainty_mm)
    for (const [name, v] of Object.entries(obj(f.views) ?? {})) {
      const o = obj(v)
      const view = ID_RE.test(name) && o ? trimView(o, uncertaintyMm) : null
      if (view) views[name] = view
    }
    const site: FractureSite = {
      id,
      side,
      bone,
      label: text(f.label) ?? fit?.label ?? `${bone.charAt(0).toUpperCase()}${bone.slice(1)} fracture`,
      confidence: confidence(f.confidence) ?? 'uncertain',
      views,
    }
    const kind = text(f.kind, 20) ?? fit?.kind
    if (kind) site.kind = kind
    fractures.push(site)
  }

  return {
    about:
      'Fracture sites drawn on the X-rays. Image annotation, not a diagnosis. ' +
      'Pixels are canonical stage 1 pixels; left-side images are mirrored to look like a right foot.',
    fractures,
  }
}
