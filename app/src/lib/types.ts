export type Confidence = 'sure' | 'approx' | 'guess'
export type Side = 'left' | 'right'
export type Vec2 = [number, number]
export type Vec3 = [number, number, number]

export interface LandmarkDef {
  id: string
  group: string
  name: string
  description: string
  views: string[]
}

export interface Catalog {
  confidence_levels: Record<Confidence, { sigma_mm: number; label: string }>
  rigid_groups: Record<string, { label: string; color: string }>
  points: LandmarkDef[]
  lines: LandmarkDef[]
}

export interface ImageInfo {
  name: string
  examKey: string
  side: Side
  part: 'foot' | 'ankle'
  view: 'ap' | 'oblique' | 'lateral'
  viewKey: string
  width: number
  height: number
  spacingMm: number
  mirrored: boolean
}

export interface ImageMarks {
  points: Record<string, { x: number; y: number; confidence: Confidence }>
  lines: Record<string, { p0: Vec2; p1: Vec2; confidence: Confidence }>
  notVisible: string[]
}

export interface AnnotationsDoc {
  images: Record<string, ImageMarks>
}

/** A landmark from the catalog, tagged with its kind. */
export type Target = LandmarkDef & { kind: 'point' | 'line' }

export interface RawImage {
  width: number
  height: number
  pixels: Uint16Array
  labels: Uint8Array
}
