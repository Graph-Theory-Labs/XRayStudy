export type Confidence = 'sure' | 'approx' | 'guess'

export interface ConfidenceLevel {
  key: string
  sigma_mm: number
  label: string
  hint: string
}

export interface LandmarkDef {
  id: string
  group: string
  name: string
  description: string
  views: string[]
}

export interface Catalog {
  version: number
  confidence_levels: Record<Confidence, ConfidenceLevel>
  views: string[]
  rigid_groups: Record<string, { label: string; color: string }>
  points: LandmarkDef[]
  lines: LandmarkDef[]
}

export interface ImageInfo {
  name: string
  id: string
  examKey: string
  side: 'left' | 'right'
  part: 'foot' | 'ankle'
  view: 'ap' | 'oblique' | 'lateral'
  viewKey: string
  label: string
  width: number
  height: number
  spacingMm: number
  mirrored: boolean
}

export type Vec2 = [number, number]

export interface PointMark {
  x: number
  y: number
  confidence: Confidence
  updated: string
}

export interface LineMark {
  p0: Vec2
  p1: Vec2
  confidence: Confidence
  updated: string
}

export interface ImageMarks {
  points: Record<string, PointMark>
  lines: Record<string, LineMark>
  notVisible: string[]
}

export interface AnnotationsDoc {
  version: 1
  catalogVersion: number
  updated: string | null
  images: Record<string, ImageMarks>
}

/** A landmark from the catalog, tagged with its kind. */
export type Target = (LandmarkDef & { kind: 'point' }) | (LandmarkDef & { kind: 'line' })

export interface RawImage {
  width: number
  height: number
  pixels: Uint16Array
  labels: Uint8Array
}
