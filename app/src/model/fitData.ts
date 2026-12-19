// Shapes of the fit outputs served from data/fit and data/atlas, shared by the 3D and How it works tabs.
import type { Vec3 } from './viewer'
import { apiUrl } from '../lib/api'

export type Side = 'left' | 'right'
export const SIDES: Side[] = ['left', 'right']

export interface BoneStats {
  instances: number
  mean_volume_ml: number
  icp_rms_mm_median?: number
  variance_explained_by_mode: number[]
}
export interface Summary {
  bones: Record<string, BoneStats>
  feet: string[]
}
export interface FitReport {
  side: string
  mode?: string
  created?: string
  scale_vs_atlas: number
  views: { name: string; correlation_before: number; correlation_after: number }[]
  shape_sd: Record<string, number[]>
  fitted_bones: string[]
  notes?: string
}
export interface Validation {
  mode?: string
  folds: { held_out: string; landmark_model: number; image_fitted_model: number }[]
  improved: number
  mean_landmark_model?: number
  mean_image_fitted_model?: number
}
export interface Carved {
  gap_mm: number
  measured_gap_mm?: number
  distance_from_tuberosity_tip_mm?: number
  base_lengthened_by_mm?: number
  plane_tilt_from_across_bone_deg?: number
  length_mm?: number
  depth_mm?: number
  measured_length_mm?: string
  orientation_measured?: boolean
  method?: string
  /** 2 where a second break leaves the first (5th metatarsal). */
  breaks?: number
  structure?: string
  structure_confidence?: string
  second_break?: { angle_to_first_break_deg: number; wedge_width_at_inner_end_mm: number; gap_mm: number }
}
export interface Fracture {
  id: string
  kind: string
  /** 'ct': the bone and its breaks are the real ones, segmented from a CT (talus). */
  source?: string
  carved?: Carved
  label: string
  bone: string
  confidence: string
  part_of_bone: string
  views_used: string[]
  ray_miss_mm: number[]
  uncertainty_mm: number
  centre_gltf: Vec3
  axis_gltf?: Vec3
  view_dir_gltf?: Vec3
  /** Camera distance for "Zoom to it" (metres); defaults depend on the bone. */
  zoom_distance_m?: number
  radius_m: number
  note: string
  distance_from_tuberosity_tip_mm?: number
  tuberosity_mark_beyond_model_end_mm?: number
  distance_to_bone_surface_mm?: number
}

const VIEW_NAMES: Record<string, string> = { ap: 'front', oblique: 'angled', lateral: 'side' }

export function viewLabel(name: string): string {
  const m = name.match(/^(left|right)-(foot|ankle)-\d-(ap|oblique|lateral)/)
  return m ? `${m[2][0].toUpperCase()}${m[2].slice(1)}, ${VIEW_NAMES[m[3]]}` : name
}

export async function getJson<T>(url: string): Promise<T | null> {
  const r = await fetch(url)
  return r.ok ? ((await r.json()) as T) : null
}

export async function loadFractures(side: Side): Promise<Fracture[]> {
  const f = await getJson<{ fractures: Fracture[] }>(apiUrl(`fit/${side}_fractures.json`))
  return f?.fractures ?? []
}
