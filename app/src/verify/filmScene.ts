/**
 * The X-ray "films" around the 3D foot in the Where each X-ray was taken from view
 * (CameraViews.tsx), added to a FootViewer's scene.
 *
 * Each film sits on its shot's central ray, on the X-ray source's side of the foot, facing the
 * source, and shows the X-ray the way it was taken (right and down as seen from the source). An
 * arrow runs from the film along the beam to where it first meets bone. The selected film also
 * gets a cone around its beam: the direction's uncertainty, one standard deviation each way.
 */
import * as THREE from 'three/webgpu'
import { type CameraView } from './cameraViewsData'
import { viewLabel } from '../model/fitData'

/** Films of ankle X-rays are blue, foot X-rays amber. */
export const FILM_COLOURS = { leg: '#4da3ff', foot: '#f0a840' } as const

const FILM_LONG_SIDE = 0.075 // metres
const MIN_DISTANCE = 0.15 // film centre from the beam's closest approach to the model's centre
const CLEARANCE = 0.045 // beyond the model's bounding box
const DEG = Math.PI / 180

interface Film {
  view: CameraView
  colour: THREE.Color
  /** Everything belonging to this film, for picking and fading. */
  parts: THREE.Mesh[]
  image: THREE.Mesh
  frame: THREE.Mesh
  label: THREE.Sprite
  labelCanvas: HTMLCanvasElement
  labelTexture: THREE.CanvasTexture
  texture: THREE.Texture | null
  /** Where the arrow meets the bone, the film centre, and the beam direction. */
  tip: THREE.Vector3
  centre: THREE.Vector3
  beam: THREE.Vector3
}

const v3 = (a: number[]) => new THREE.Vector3(a[0], a[1], a[2])

export class FilmScene {
  readonly group = new THREE.Group()
  private films: Film[] = []
  private cone: THREE.Group | null = null
  private selected: string | null = null
  private hovered: string | null = null
  private disposed = false

  /**
   * @param model  the loaded foot (the FootViewer's root): the films are placed around its bounding
   *               box and the arrows stop at its surface
   * @param textureUrl  the X-ray thumbnail for a view
   */
  constructor(views: CameraView[], model: THREE.Object3D, textureUrl: (name: string) => string) {
    model.updateMatrixWorld(true)
    const box = new THREE.Box3().setFromObject(model)
    const centre = box.getCenter(new THREE.Vector3())
    const meshes: THREE.Object3D[] = []
    model.traverse((o) => (o as THREE.Mesh).isMesh && meshes.push(o))
    const ray = new THREE.Raycaster()
    const loader = new THREE.TextureLoader()

    for (const view of views) {
      const colour = new THREE.Color(FILM_COLOURS[view.body])
      const beam = v3(view.beam).normalize()
      const source = v3(view.source)
      // The central ray's closest approach to the model's centre.
      const aim = source.clone().addScaledVector(beam, centre.clone().sub(source).dot(beam))
      // Back toward the source until clear of the model.
      const d = Math.max(MIN_DISTANCE, exitDistance(box, aim, beam.clone().negate()) + CLEARANCE)
      const filmCentre = aim.clone().addScaledVector(beam, -d)

      // Film plane: local +x = image right, +y = image up, +z toward the source.
      const right = v3(view.right).normalize()
      const up = v3(view.down).normalize().negate()
      const g = new THREE.Group()
      g.position.copy(filmCentre)
      g.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(right, up, beam.clone().negate()))
      const w = view.aspect >= 1 ? FILM_LONG_SIDE : FILM_LONG_SIDE * view.aspect
      const h = view.aspect >= 1 ? FILM_LONG_SIDE / view.aspect : FILM_LONG_SIDE
      const image = new THREE.Mesh(
        new THREE.PlaneGeometry(w, h),
        new THREE.MeshBasicMaterial({ color: 0x9aa3ad, transparent: true, opacity: 0.85, side: THREE.DoubleSide, depthWrite: false }),
      )
      const b = 0.0022
      const outline = new THREE.Shape()
      outline.moveTo(-w / 2 - b, -h / 2 - b).lineTo(w / 2 + b, -h / 2 - b).lineTo(w / 2 + b, h / 2 + b).lineTo(-w / 2 - b, h / 2 + b)
      const hole = new THREE.Path()
      hole.moveTo(-w / 2, -h / 2).lineTo(-w / 2, h / 2).lineTo(w / 2, h / 2).lineTo(w / 2, -h / 2)
      outline.holes.push(hole)
      const frame = new THREE.Mesh(
        new THREE.ShapeGeometry(outline),
        new THREE.MeshBasicMaterial({ color: colour, transparent: true, opacity: 0.95, side: THREE.DoubleSide, depthWrite: false }),
      )
      g.add(image, frame)

      // The arrow: from the film along the beam to the first bone it meets.
      ray.set(filmCentre, beam)
      const hit = ray.intersectObjects(meshes, false)[0]
      const reach = hit ? hit.distance - 0.002 : d
      const tip = filmCentre.clone().addScaledVector(beam, reach)
      const headLen = 0.013
      const shaft = new THREE.Mesh(
        new THREE.CylinderGeometry(0.0011, 0.0011, Math.max(0.001, reach - headLen), 10),
        new THREE.MeshBasicMaterial({ color: colour, transparent: true, opacity: 0.9 }),
      )
      const along = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), beam)
      shaft.quaternion.copy(along)
      shaft.position.copy(filmCentre).addScaledVector(beam, (reach - headLen) / 2)
      const head = new THREE.Mesh(
        new THREE.ConeGeometry(0.0042, headLen, 18),
        new THREE.MeshBasicMaterial({ color: colour, transparent: true, opacity: 0.9 }),
      )
      head.quaternion.copy(along)
      head.position.copy(tip).addScaledVector(beam, -headLen / 2)

      // Name tag above the film.
      const labelCanvas = document.createElement('canvas')
      labelCanvas.width = 320
      labelCanvas.height = 72
      const labelTexture = new THREE.CanvasTexture(labelCanvas)
      labelTexture.colorSpace = THREE.SRGBColorSpace
      const label = new THREE.Sprite(new THREE.SpriteMaterial({ map: labelTexture, transparent: true, depthWrite: false }))
      label.scale.set(0.07, 0.07 * (72 / 320), 1)
      // Over the image's top edge.
      label.position.copy(filmCentre).addScaledVector(up, h / 2 + 0.013)
      label.renderOrder = 5

      const tag = { kind: 'film', name: view.name }
      for (const m of [image, frame, shaft, head, label]) m.userData = tag
      this.group.add(g, shaft, head, label)
      const film: Film = {
        view, colour, parts: [image, frame, shaft, head], image, frame, label, labelCanvas, labelTexture,
        texture: null, tip, centre: filmCentre, beam,
      }
      this.films.push(film)
      loader.load(textureUrl(view.name), (tex) => {
        if (this.disposed) return tex.dispose()
        tex.colorSpace = THREE.SRGBColorSpace
        tex.anisotropy = 4
        film.texture = tex
        const mat = image.material as THREE.MeshBasicMaterial
        mat.map = tex
        mat.color.set(0xffffff)
        mat.needsUpdate = true
      })
    }
    this.restyle()
  }

  /** Points that should be in view when framing the camera: each film's corners and name tag. */
  points(): THREE.Vector3[] {
    this.group.updateMatrixWorld(true)
    const out: THREE.Vector3[] = []
    for (const f of this.films) {
      const pos = f.frame.geometry.getAttribute('position')
      for (let i = 0; i < pos.count; i++) out.push(new THREE.Vector3().fromBufferAttribute(pos, i).applyMatrix4(f.frame.matrixWorld))
      // The tag faces the camera, so allow its half-width every way.
      const half = f.label.scale.x / 2
      for (const d of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]] as const) {
        out.push(f.label.position.clone().add(new THREE.Vector3(...d).multiplyScalar(half)))
      }
    }
    return out
  }

  /** The film under a ray, by image name. */
  pick(raycaster: THREE.Raycaster): string | null {
    const hits = raycaster.intersectObjects(this.films.flatMap((f) => [...f.parts, f.label]), false)
    return hits.length ? (hits[0].object.userData.name as string) : null
  }

  setSelected(name: string | null): void {
    if (name === this.selected) return
    this.selected = name
    this.restyle()
    this.drawCone()
  }

  setHovered(name: string | null): void {
    if (name === this.hovered) return
    this.hovered = name
    this.restyle()
  }

  dispose(): void {
    this.disposed = true
    this.clearCone()
    for (const f of this.films) {
      f.texture?.dispose()
      f.labelTexture.dispose()
      f.labelCanvas.width = f.labelCanvas.height = 0
    }
    this.group.traverse((o) => {
      const m = o as THREE.Mesh
      if (m.isMesh || (o as THREE.Sprite).isSprite) {
        m.geometry?.dispose()
        ;(m.material as THREE.Material).dispose()
      }
    })
    this.group.removeFromParent()
    this.films = []
  }

  private restyle(): void {
    for (const f of this.films) {
      const sel = f.view.name === this.selected
      const hov = f.view.name === this.hovered
      // With one film picked, the others fade back.
      const dim = this.selected !== null && !sel && !hov
      ;(f.image.material as THREE.MeshBasicMaterial).opacity = sel ? 1 : dim ? 0.3 : 0.85
      for (const p of f.parts) {
        if (p === f.image) continue
        ;(p.material as THREE.MeshBasicMaterial).opacity = dim ? 0.3 : 0.95
      }
      ;(f.label.material as THREE.SpriteMaterial).opacity = dim ? 0.45 : 1
      drawLabel(f, sel || hov)
    }
  }

  private clearCone(): void {
    if (!this.cone) return
    this.cone.traverse((o) => {
      const m = o as THREE.Mesh
      if (m.isMesh || (o as THREE.Line).isLine) {
        m.geometry.dispose()
        ;(m.material as THREE.Material).dispose()
      }
    })
    this.cone.removeFromParent()
    this.cone = null
  }

  /** The selected beam's uncertainty: a cone from where the arrow meets the bone back to the film. */
  private drawCone(): void {
    this.clearCone()
    const f = this.films.find((x) => x.view.name === this.selected)
    if (!f) return
    const len = f.centre.distanceTo(f.tip)
    const ea = v3(f.view.angleSwing).multiplyScalar(Math.tan(f.view.angle.sigma * DEG))
    const et = v3(f.view.tiltSwing).multiplyScalar(Math.tan(f.view.tilt.sigma * DEG))
    const n = 48
    const ring: THREE.Vector3[] = []
    for (let i = 0; i < n; i++) {
      const th = (i / n) * Math.PI * 2
      const dir = f.beam.clone().addScaledVector(ea, Math.cos(th)).addScaledVector(et, Math.sin(th)).normalize()
      ring.push(f.tip.clone().addScaledVector(dir, -len))
    }
    const pos: number[] = []
    for (let i = 0; i < n; i++) {
      const a = ring[i]
      const b = ring[(i + 1) % n]
      pos.push(f.tip.x, f.tip.y, f.tip.z, a.x, a.y, a.z, b.x, b.y, b.z)
    }
    const geom = new THREE.BufferGeometry()
    geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3))
    const g = new THREE.Group()
    g.add(
      new THREE.Mesh(geom, new THREE.MeshBasicMaterial({ color: f.colour, transparent: true, opacity: 0.16, side: THREE.DoubleSide, depthWrite: false })),
      // WebGPU has no LineLoop: close the ring by hand.
      new THREE.Line(new THREE.BufferGeometry().setFromPoints([...ring, ring[0]]), new THREE.LineBasicMaterial({ color: f.colour, transparent: true, opacity: 0.8 })),
    )
    this.cone = g
    this.group.add(g)
  }
}

/** Distance from p along unit direction d to where it leaves the box (0 if already outside). */
function exitDistance(box: THREE.Box3, p: THREE.Vector3, d: THREE.Vector3): number {
  let t = Infinity
  for (const k of ['x', 'y', 'z'] as const) {
    if (Math.abs(d[k]) < 1e-9) continue
    const bound = d[k] > 0 ? box.max[k] : box.min[k]
    t = Math.min(t, (bound - p[k]) / d[k])
  }
  return Number.isFinite(t) ? Math.max(0, t) : 0
}

function drawLabel(f: Film, strong: boolean): void {
  const c = f.labelCanvas
  const ctx = c.getContext('2d')
  if (!ctx) return
  ctx.clearRect(0, 0, c.width, c.height)
  const text = viewLabel(f.view.name)
  ctx.font = `${strong ? 700 : 600} 34px system-ui, -apple-system, 'Segoe UI', sans-serif`
  const tw = Math.min(c.width - 8, ctx.measureText(text).width + 28)
  const x = (c.width - tw) / 2
  ctx.fillStyle = strong ? `#${f.colour.getHexString()}` : 'rgba(15, 18, 22, 0.82)'
  ctx.strokeStyle = `#${f.colour.getHexString()}`
  ctx.lineWidth = 3
  ctx.beginPath()
  ctx.roundRect(x, 8, tw, c.height - 16, 12)
  ctx.fill()
  ctx.stroke()
  ctx.fillStyle = strong ? '#06101c' : '#e6e9ee'
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText(text, c.width / 2, c.height / 2 + 1)
  f.labelTexture.needsUpdate = true
}
