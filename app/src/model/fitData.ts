// The fit outputs in data/fit (written by src/bones/fit/cli.py), with the fields the app reads.
import { getJson } from '../lib/api'
import type { Side, Vec3 } from '../lib/types'

export interface FitReport {
  mode: string
  views: { name: string; correlation_before: number; correlation_after: number }[]
}

export interface Validation {
  folds: unknown[]
  improved: number
}

export interface Fracture {
  id: string
  bone: string
  label: string
  views_used: string[]
  confidence?: string
  part_of_bone?: string
  /** A sentence to show with the fracture. */
  note?: string
  /** 'ct': the bone and its breaks come from a CT. */
  source?: string
  /** Two breaks with a wedge of bone between them: the wedge's width. */
  wedge_width_mm?: number
  center_gltf: Vec3
  radius_m: number
  axis_gltf?: Vec3
  view_dir_gltf?: Vec3
  /** Camera distance for "Zoom to it" (meters); the default depends on the bone. */
  zoom_distance_m?: number
}

export const loadFractures = async (side: Side) =>
  (await getJson<{ fractures: Fracture[] }>(`fit/${side}_fractures.json`)).fractures
