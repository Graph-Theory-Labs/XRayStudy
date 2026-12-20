import type { FractureSite, FractureSiteView, Vec2 } from '../lib/fractureSites'
import type { ImageInfo } from '../lib/types'

/** The 3D tab's fracture markers (COLORS.fracture in src/model/viewer.ts). */
export const FRACTURE_RED = '#ff3b30'

/**
 * How a fracture shows on one X-ray:
 * - seen: visible there;
 * - possible: a sign that could easily be normal anatomy;
 * - predicted: not visible, only where the 3D placement says it should be;
 * - hidden: not visible, and no position to show.
 */
export type FractureState = 'seen' | 'possible' | 'predicted' | 'hidden'

export function stateOf(v: FractureSiteView | undefined): FractureState | null {
  if (!v) return null
  if (v.visible === true) return 'seen'
  if (v.visible === 'uncertain') return 'possible'
  return v.predicted_center_px ? 'predicted' : 'hidden'
}

/** What to draw for a fracture on one X-ray, in image pixels. */
export interface FractureShape {
  state: 'seen' | 'possible' | 'predicted'
  center: Vec2
  /** The break very probably lies inside this radius: the drawn site plus its uncertainty. */
  ring: number
  /** The break lines across the bone: one, or two where a second break leaves the first. */
  lines?: Vec2[][]
  /** How far either side of a line the break could be (its uncertainty), in image pixels. */
  lineUncertainty?: number
  extent?: { rx: number; ry: number }
}

export function shapeOf(v: FractureSiteView | undefined, spacingMm: number): FractureShape | null {
  const state = stateOf(v)
  if (!v || !state || state === 'hidden') return null
  if (state === 'predicted') {
    const ring = v.prediction_uncertainty_px ?? (v.prediction_uncertainty_mm ?? 5) / spacingMm
    return { state, center: v.predicted_center_px!, ring }
  }
  const lines = [v.polyline_px, v.second_polyline_px].filter((l): l is Vec2[] => !!l)
  const line = lines[0]
  const center: Vec2 | undefined =
    v.center_px ?? (line ? [line.reduce((a, p) => a + p[0], 0) / line.length, line.reduce((a, p) => a + p[1], 0) / line.length] : undefined)
  if (!center) return null
  let reach = 0
  for (const [x, y] of lines.flat()) reach = Math.max(reach, Math.hypot(x - center[0], y - center[1]))
  if (v.extent_px) reach = Math.max(reach, v.extent_px.rx, v.extent_px.ry)
  const u = (v.uncertainty_mm ?? 3) / spacingMm
  return { state, center, ring: reach + u, lines: lines.length ? lines : undefined, lineUncertainty: lines.length ? u : undefined, extent: v.extent_px }
}

/** A fracture as the canvas draws it on the current X-ray. */
export interface FractureOnImage {
  id: string
  title: string
  note: string
  shape: FractureShape
}

export const fractureTitle = (f: FractureSite) => (f.confidence === 'probable' ? `${f.label} (probable)` : f.label)

/** The short note under the label on the X-ray. */
function canvasNote(v: FractureSiteView, shape: FractureShape): string {
  if (shape.state === 'predicted') return 'Not visible on this X-ray: it should be inside the dashed ring'
  if (shape.state === 'possible') return 'Possible sign here (uncertain)'
  return v.confidence === 'clear' ? 'Seen clearly here' : 'Seen here (probable)'
}

export function fracturesOnImage(sites: FractureSite[], info: ImageInfo): FractureOnImage[] {
  const out: FractureOnImage[] = []
  for (const f of sites) {
    const v = f.views[info.name]
    const shape = shapeOf(v, info.spacingMm)
    if (v && shape) out.push({ id: f.id, title: fractureTitle(f), note: canvasNote(v, shape), shape })
  }
  return out
}

/** One line on how the fracture shows on the current X-ray, for the list. */
export function statusOnImage(f: FractureSite, info: ImageInfo): string {
  if (f.side !== info.side) return `On the ${f.side} foot X-rays.`
  const v = f.views[info.name]
  switch (stateOf(v)) {
    case 'seen':
      return v?.confidence === 'clear' ? 'Seen clearly on this X-ray.' : 'Seen on this X-ray (probable).'
    case 'possible':
      return 'Possible sign on this X-ray (uncertain).'
    case 'predicted':
      return 'Not visible on this X-ray. The dashed ring shows where it should be.'
    case 'hidden':
      return 'Not visible on this X-ray.'
    default:
      return 'Not looked for on this X-ray.'
  }
}

const RANK: Record<string, number> = { clear: 0, probable: 1 }

/** The X-ray that shows a fracture best: seen clearly, then seen, then possible, then predicted. */
export function bestImage(f: FractureSite, images: ImageInfo[]): number {
  let best = -1
  let bestRank = Infinity
  images.forEach((im, i) => {
    const v = f.views[im.name]
    const st = stateOf(v)
    const rank =
      st === 'seen' ? (RANK[v?.confidence ?? ''] ?? 2) : st === 'possible' ? 3 : st === 'predicted' ? 4 : Infinity
    if (rank < bestRank && shapeOf(v, im.spacingMm)) {
      best = i
      bestRank = rank
    }
  })
  return best
}

/** Whether an X-ray shows any fracture (seen, or a possible sign), for marking it in the image list. */
export function imageShowsFracture(sites: FractureSite[], name: string): 'seen' | 'possible' | null {
  let flag: 'seen' | 'possible' | null = null
  for (const f of sites) {
    const st = stateOf(f.views[name])
    if (st === 'seen') return 'seen'
    if (st === 'possible') flag = 'possible'
  }
  return flag
}

/** The X-rays a fracture is seen on, as short names, for the list. */
export function seenOn(f: FractureSite, images: ImageInfo[], viewName: (im: ImageInfo) => string) {
  const seen: string[] = []
  const possible: string[] = []
  for (const im of images) {
    const st = stateOf(f.views[im.name])
    if (st === 'seen') seen.push(viewName(im))
    else if (st === 'possible') possible.push(viewName(im))
  }
  return { seen, possible }
}
