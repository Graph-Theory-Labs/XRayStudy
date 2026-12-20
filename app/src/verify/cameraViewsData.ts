/**
 * Where each X-ray was taken from: the subset of data/stage3/geometry.json the "camera views"
 * 3D section draws, already turned into the fitted model's glTF frame.
 *
 * Served at /api/camera-views (dev-server/bonesData.ts) and exported as data/camera-views.json
 * (scripts/export-static.mjs). Plain TypeScript with no imports, so the dev server can load it.
 *
 * Frames:
 * - Stage 3 cameras: camera = R @ leg + t, origin at the X-ray source, z toward the detector,
 *   x and y along the image's columns and rows as seen from the source. Foot views first move
 *   the foot by that shot's foot rotation (flexion, eversion, adduction, a rotation vector in
 *   degrees) about the ankle center; its small shift (+-3 mm) isn't stored, so it is left out.
 * - Body frame: x lateral, y anterior, z up, mm, origin at the top of the talar dome. Left sides
 *   are solved mirrored (as right feet), so x is flipped back here.
 * - glTF, as the fitted <side>_foot.glb: (x, z, -y) / 1000, meters; toes toward -z.
 *
 * Each view's beam is relative to its own body (leg for the ankle views, foot for the foot
 * views), as stage 3 reports its angles; the model shows the two bodies with the ankle at 90
 * degrees, where their frames coincide.
 */

export type Vec3 = [number, number, number]
export type Side = 'left' | 'right'

export interface Angle {
  /** Degrees. */
  value: number
  /** One standard deviation, degrees. */
  sigma: number
  /** The textbook value for this view, degrees. */
  standard: number
}

export interface CameraView {
  name: string
  /** foot-ap, foot-oblique, foot-lateral, ankle-ap, ankle-oblique or ankle-lateral. */
  viewKey: string
  body: 'leg' | 'foot'
  /** Foot views: turn about the foot's long axis (0 = straight down onto the top of the foot,
   * + = outer border raised, -90 = from the inner side). Ankle views: leg turned inward
   * (0 = from the front, -90 = from the inner side). */
  angle: Angle
  /** Foot views: beam angled toward the heel. Ankle views: toward the head. */
  tilt: Angle
  /** Unit vectors, glTF: the image's right and down as seen from the source (the X-ray the
   * way it was taken, not mirrored), and the beam (source toward the detector). */
  right: Vec3
  down: Vec3
  beam: Vec3
  /** Which way the beam swings for a larger angle, and for a larger tilt (unit, glTF). */
  angleSwing: Vec3
  tiltSwing: Vec3
  /** The X-ray source, glTF meters. The beam's center line runs from here along `beam`. */
  source: Vec3
  /** Image width / height. */
  aspect: number
}

export interface CameraViews {
  about: string
  sides: Partial<Record<Side, CameraView[]>>
}

// ----- the trim ---------------------------------------------------------------------------

type M3 = number[][]
interface GeomValue {
  value: number
  sigma: number
  standard?: number
}
interface GeomView {
  view_key: string
  body: string
  beam: { angle_deg: GeomValue; tilt_deg: GeomValue }
  foot_relative_to_leg_deg: { flexion: GeomValue; eversion: GeomValue; adduction: GeomValue }
  camera: { R_cam_from_leg: M3; t_mm: number[] }
}
interface Geometry {
  sides: Record<string, { mirrored: boolean; views: Record<string, GeomView> }>
}

const DEG = Math.PI / 180

/** R^T v: a camera-frame vector in body coordinates. */
const mulT = (r: M3, v: number[]): Vec3 => [0, 1, 2].map((j) => r[0][j] * v[0] + r[1][j] * v[1] + r[2][j] * v[2]) as Vec3
const matmul = (a: M3, b: M3): M3 => a.map((row) => [0, 1, 2].map((j) => row[0] * b[0][j] + row[1] * b[1][j] + row[2] * b[2][j]))
const sub = (a: number[], b: number[]): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
const add = (a: number[], b: number[]): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
const neg = (a: number[]): Vec3 => [-a[0], -a[1], -a[2]]

/** Rotation matrix from a rotation vector (radians), as scipy's Rotation.from_rotvec. */
function rotvec(w: number[]): M3 {
  const th = Math.hypot(w[0], w[1], w[2])
  if (th < 1e-12) return [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
  const [x, y, z] = w.map((c) => c / th)
  const c = Math.cos(th)
  const s = Math.sin(th)
  const C = 1 - c
  return [
    [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
    [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
    [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
  ]
}

/** The beam direction in the body frame for a foot or ankle view's angle and tilt (bones/stage3/geometry.py). */
export function bodyBeam(body: string, angleDeg: number, tiltDeg: number): Vec3 {
  const a = angleDeg * DEG
  const t = tiltDeg * DEG
  return body === 'foot'
    ? [-Math.sin(a) * Math.cos(t), -Math.sin(t), -Math.cos(a) * Math.cos(t)]
    : [-Math.sin(a) * Math.cos(t), -Math.cos(a) * Math.cos(t), Math.sin(t)]
}

/** How far the beam was from the textbook direction for its view, degrees. */
export function offTextbookDeg(v: CameraView): number {
  const d = bodyBeam(v.body, v.angle.value, v.tilt.value)
  const s = bodyBeam(v.body, v.angle.standard, v.tilt.standard)
  return Math.acos(Math.min(1, d[0] * s[0] + d[1] * s[1] + d[2] * s[2])) / DEG
}

/** d(beam)/d(angle) and d(beam)/d(tilt) in the body frame. */
function swings(body: string, angleDeg: number, tiltDeg: number): [Vec3, Vec3] {
  const a = angleDeg * DEG
  const t = tiltDeg * DEG
  if (body === 'foot') {
    // foot_direction: (-sin a cos t, -sin t, -cos a cos t)
    return [
      [-Math.cos(a) * Math.cos(t), 0, Math.sin(a) * Math.cos(t)],
      [Math.sin(a) * Math.sin(t), -Math.cos(t), Math.cos(a) * Math.sin(t)],
    ]
  }
  // leg_direction: (-sin a cos t, -cos a cos t, sin t)
  return [
    [-Math.cos(a) * Math.cos(t), Math.sin(a) * Math.cos(t), 0],
    [Math.sin(a) * Math.sin(t), Math.cos(a) * Math.sin(t), Math.cos(t)],
  ]
}

const unit = (v: number[]): Vec3 => {
  const n = Math.hypot(v[0], v[1], v[2]) || 1
  return [v[0] / n, v[1] / n, v[2] / n]
}
const round = (v: number[], k: number): Vec3 => v.map((x) => Math.round(x * 10 ** k) / 10 ** k) as Vec3
const r2 = (x: number) => Math.round(x * 100) / 100

/**
 * The camera views of each side, in the model's frame.
 *
 * @param geometry  data/stage3/geometry.json
 * @param ankleCenter  ankle_center of catalog/foot_template.json (the template stage 3 used), mm
 * @param aspects  image width / height by image name (from the stage 1 manifest)
 */
export function trimCameraViews(geometry: unknown, ankleCenter: number[], aspects: Record<string, number>): CameraViews {
  const g = geometry as Geometry
  const out: CameraViews = {
    about:
      'Each X-ray’s solved viewing direction (stage 3, from the landmarks), in the fitted model’s glTF frame. ' +
      'Angles are relative to the leg (ankle views) or the foot (foot views); sigma is one standard deviation.',
    sides: {},
  }
  for (const side of ['left', 'right'] as const) {
    const s = g.sides?.[side]
    if (!s) continue
    // Body frame (mirrored as a right foot for the left side) -> glTF.
    const m = s.mirrored ? -1 : 1
    const toGltf = (v: number[]): Vec3 => [m * v[0], v[2], -v[1]]
    const views: CameraView[] = []
    for (const [name, v] of Object.entries(s.views)) {
      const R = v.camera.R_cam_from_leg
      const t = v.camera.t_mm
      let rel = R
      let source = neg(mulT(R, t))
      if (v.body === 'foot') {
        // camera = R (Rphi (x - a) + a) + t  ->  camera axes in foot coordinates: R @ Rphi.
        const f = v.foot_relative_to_leg_deg
        const rphi = rotvec([f.flexion.value * DEG, f.eversion.value * DEG, f.adduction.value * DEG])
        rel = matmul(R, rphi)
        source = add(mulT(rphi, sub(source, ankleCenter)), ankleCenter)
      }
      // Rows of rel: the camera's x (image right), y (image down) and z (beam) in body coordinates.
      // Mirroring the left side back makes that frame left-handed; flipping the image right-left
      // (the X-ray as taken, not the mirrored canonical copy) makes it right-handed again.
      const right = toGltf(rel[0]).map((c) => c * m)
      const [da, dt] = swings(v.body, v.beam.angle_deg.value, v.beam.tilt_deg.value)
      const angle = (x: GeomValue): Angle => ({ value: r2(x.value), sigma: r2(x.sigma), standard: x.standard ?? 0 })
      views.push({
        name,
        viewKey: v.view_key,
        body: v.body === 'foot' ? 'foot' : 'leg',
        angle: angle(v.beam.angle_deg),
        tilt: angle(v.beam.tilt_deg),
        right: round(unit(right), 5),
        down: round(unit(toGltf(rel[1])), 5),
        beam: round(unit(toGltf(rel[2])), 5),
        angleSwing: round(unit(toGltf(da)), 5),
        tiltSwing: round(unit(toGltf(dt)), 5),
        source: round(toGltf(source).map((c) => c / 1000), 5),
        aspect: r2(aspects[name] ?? 0.75),
      })
    }
    // Ankle views first, then foot, each front, angled, side (the file names sort that way).
    views.sort((a, b) => a.name.localeCompare(b.name))
    out.sides[side] = views
  }
  return out
}
