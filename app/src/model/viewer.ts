/**
 * Imperative three.js viewer for the foot model, rendered with WebGPU (WebGL 2 fallback).
 *
 * Model space is glTF: x lateral, y up, -z toward the toes, metres. Landmarks from the
 * pipeline (x lateral, y anterior, z up, mm) are converted with toGltf().
 */
import * as THREE from 'three/webgpu'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'

export type Vec3 = [number, number, number]

export interface ViewerEvents {
  onHover: (hit: { kind: 'bone' | 'landmark' | 'fracture'; name: string } | null) => void
  /** A bone key, "fracture:<id>", or null. */
  onSelect: (target: string | null) => void
}

export interface FractureMarker {
  id: string
  kind: 'ring' | 'spot'
  label: string
  centre: Vec3 // glTF metres
  axis?: Vec3
  radius: number // metres
}

const COLORS = {
  background: 0x0b0d10,
  bone: 0xe2dbc8,
  leg: 0xd6ba96,
  hover: 0x8fc4ff,
  selected: 0x4da3ff,
  landmark: 0xff5a50,
  fracture: 0xff3b30,
}
const LEG = new Set(['tibia', 'fibula'])
/** Opacity of bones in see-through mode. */
const SEE_THROUGH = 0.35

/**
 * Turn a bone's vertex colours into RGBA: break surfaces (red: low green) opaque, the rest at
 * SEE_THROUGH. Alpha only counts while the material is transparent, so normal view is unchanged.
 * Returns false for bones without vertex colours.
 */
function withBreakAlpha(geometry: THREE.BufferGeometry): boolean {
  const col = geometry.getAttribute('color')
  if (!col) return false
  const rgba = new Float32Array(col.count * 4)
  for (let i = 0; i < col.count; i++) {
    const g = col.getY(i)
    rgba.set([col.getX(i), g, col.getZ(i), g < 0.8 ? 1 : SEE_THROUGH], i * 4)
  }
  geometry.setAttribute('color', new THREE.BufferAttribute(rgba, 4))
  return true
}

export function toGltf([x, y, z]: Vec3): THREE.Vector3 {
  return new THREE.Vector3(x, z, -y).multiplyScalar(0.001)
}

export class FootViewer {
  readonly renderer: THREE.WebGPURenderer
  readonly scene = new THREE.Scene()
  readonly camera = new THREE.PerspectiveCamera(32, 1, 0.005, 5)
  readonly root = new THREE.Group()
  readonly bones = new Map<string, THREE.Mesh>()
  private landmarkGroup = new THREE.Group()
  private fractureGroup = new THREE.Group()
  private controls: OrbitControls
  private raycaster = new THREE.Raycaster()
  private pointer = new THREE.Vector2()
  private hovered: THREE.Object3D | null = null
  private xray = false
  private selected: string | null = null
  private home: { position: THREE.Vector3; target: THREE.Vector3 } | null = null
  private resize: ResizeObserver
  private downAt: { x: number; y: number; hit?: THREE.Intersection | null } | null = null
  /** The last tap on a touch screen, to spot a double-tap. */
  private lastTap: { t: number; x: number; y: number } | null = null
  /** A glide of the turning point (and the camera with it) by `delta`, started at `t0`. */
  private glide: { delta: THREE.Vector3; done: THREE.Vector3; t0: number } | null = null
  private canvas: HTMLCanvasElement
  private events: ViewerEvents

  constructor(canvas: HTMLCanvasElement, events: ViewerEvents) {
    this.canvas = canvas
    this.events = events
    this.renderer = new THREE.WebGPURenderer({ canvas, antialias: true })
    this.scene.background = new THREE.Color(COLORS.background)
    this.scene.add(new THREE.HemisphereLight(0xf2f4ff, 0x30281e, 1.6))
    const key = new THREE.DirectionalLight(0xffffff, 2.2)
    key.position.set(0.4, 0.8, 0.5)
    const rim = new THREE.DirectionalLight(0xb8c8ff, 0.9)
    rim.position.set(-0.6, 0.2, -0.7)
    this.scene.add(key, rim)
    this.root.add(this.landmarkGroup, this.fractureGroup)
    this.scene.add(this.root)
    // Drag turns the view; right-drag, shift-drag or two fingers pan; scroll or pinch zooms toward the
    // pointer, so zooming in on a spot also moves the turning point toward it. Double-click (or
    // double-tap) a spot to make it the turning point, so it stays in view as the foot turns.
    this.controls = new OrbitControls(this.camera, canvas)
    this.controls.enableDamping = true
    this.controls.dampingFactor = 0.08
    this.controls.zoomToCursor = true
    this.resize = new ResizeObserver(() => this.fitCanvas())
  }

  get backend(): string {
    const b = this.renderer.backend as unknown as { isWebGPUBackend?: boolean }
    return b.isWebGPUBackend ? 'WebGPU' : 'WebGL 2 (WebGPU unavailable)'
  }

  async init(): Promise<void> {
    await this.renderer.init()
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    this.resize.observe(this.canvas.parentElement ?? this.canvas)
    this.fitCanvas()
    this.canvas.addEventListener('pointermove', this.onMove)
    this.canvas.addEventListener('pointerdown', this.onDown)
    this.canvas.addEventListener('pointerup', this.onUp)
    this.canvas.addEventListener('pointerleave', this.onLeave)
    this.canvas.addEventListener('dblclick', this.onDoubleClick)
    this.renderer.setAnimationLoop(() => {
      this.stepGlide()
      this.controls.update()
      this.renderer.render(this.scene, this.camera)
    })
  }

  /** Remove the current model (keeps the camera where it is). */
  clear(): void {
    for (const mesh of this.bones.values()) {
      mesh.geometry.dispose()
      ;(mesh.material as THREE.Material).dispose()
    }
    this.bones.clear()
    for (const child of [...this.root.children]) {
      if (child !== this.landmarkGroup && child !== this.fractureGroup) this.root.remove(child)
    }
    this.hovered = null
  }

  async load(url: string, keepView = false): Promise<string[]> {
    const gltf = await new GLTFLoader().loadAsync(url)
    this.clear()
    gltf.scene.traverse((obj) => {
      const mesh = obj as THREE.Mesh
      if (!mesh.isMesh) return
      const name = mesh.name || mesh.parent?.name || `bone_${this.bones.size}`
      // Fractured bones carry per-vertex colours: the break surfaces are red. Give them an alpha
      // too, so in see-through mode the breaks stay solid while the rest of the bone fades, and
      // you can see how deep they go.
      const breaks = withBreakAlpha(mesh.geometry)
      mesh.material = new THREE.MeshStandardMaterial({
        color: LEG.has(name) ? COLORS.leg : COLORS.bone,
        roughness: 0.62,
        metalness: 0.0,
        vertexColors: breaks,
      })
      mesh.userData = { kind: 'bone', name, breaks }
      this.bones.set(name, mesh)
    })
    this.root.add(gltf.scene)
    if (!keepView || !this.home) this.frame()
    this.recolor()
    return [...this.bones.keys()]
  }

  /** Place the camera to see the whole model from the front-outer side, and remember it. */
  frame(): void {
    const box = new THREE.Box3().setFromObject(this.root)
    const centre = box.getCenter(new THREE.Vector3())
    const size = box.getSize(new THREE.Vector3()).length()
    const dir = new THREE.Vector3(0.75, 0.42, -0.6).normalize()
    this.home = { position: centre.clone().addScaledVector(dir, size * 1.45), target: centre }
    this.resetView()
  }

  /** Turn the camera toward a point and move in to ``distance`` metres from it. */
  focusOn(centre: Vec3, distance = 0.11, sideOnTo?: Vec3, viewFrom?: Vec3): void {
    const target = new THREE.Vector3(...centre).applyMatrix4(this.root.matrixWorld)
    // Look from outside the foot: from the model's centre out through the point, tilted up a little.
    const mid = new THREE.Box3().setFromObject(this.root).getCenter(new THREE.Vector3())
    const out = target.clone().sub(mid)
    out.y = 0
    // Slightly from the front (toes are toward -z) and above, which keeps the ankle bones out of the way.
    const dir = out.normalize().add(new THREE.Vector3(0, 0.2, -0.45)).normalize()
    if (viewFrom) {
      // An explicit direction from the point toward the camera (e.g. a surface's outward normal).
      dir.set(...viewFrom).applyQuaternion(this.root.quaternion).normalize()
    } else if (sideOnTo) {
      // Look across a break rather than along it, so its gap shows.
      const n = new THREE.Vector3(...sideOnTo).applyQuaternion(this.root.quaternion).normalize()
      dir.addScaledVector(n, -dir.dot(n)).normalize()
    }
    this.glide = null
    this.controls.target.copy(target)
    this.camera.position.copy(target).addScaledVector(dir, distance)
    this.controls.update()
  }

  /**
   * Make a point (world space) the turning point: slide the view across, without turning or zooming,
   * until the point is in the middle, so the camera then turns around it.
   */
  turnAround(point: THREE.Vector3): void {
    this.glide = { delta: point.clone().sub(this.controls.target), done: new THREE.Vector3(), t0: performance.now() }
  }

  resetView(): void {
    this.glide = null
    if (!this.home) return
    this.camera.position.copy(this.home.position)
    this.controls.target.copy(this.home.target)
    this.camera.lookAt(this.home.target)
    this.controls.update()
  }

  /** See-through bones, so markers inside or behind them show. */
  setSeeThrough(on: boolean): void {
    this.xray = on
    this.recolor()
  }

  setVisible(name: string, visible: boolean): void {
    const m = this.bones.get(name)
    if (m) m.visible = visible
  }

  /** Mirror left-right so the model shows a left foot. */
  setMirrored(left: boolean): void {
    this.root.scale.x = left ? -1 : 1
  }

  setLandmarks(points: Record<string, Vec3> | null, labels: Record<string, string> = {}): void {
    for (const child of [...this.landmarkGroup.children]) {
      this.landmarkGroup.remove(child)
      const m = child as THREE.Mesh
      m.geometry.dispose()
      ;(m.material as THREE.Material).dispose()
    }
    if (!points) return
    const geom = new THREE.SphereGeometry(0.0022, 16, 12)
    for (const [id, p] of Object.entries(points)) {
      const mat = new THREE.MeshBasicMaterial({ color: COLORS.landmark, depthTest: false, transparent: true, opacity: 0.9 })
      const s = new THREE.Mesh(geom, mat)
      s.position.copy(toGltf(p))
      s.renderOrder = 10
      s.userData = { kind: 'landmark', name: labels[id] ?? id }
      this.landmarkGroup.add(s)
    }
  }

  setFractures(markers: FractureMarker[] | null): void {
    for (const child of [...this.fractureGroup.children]) {
      this.fractureGroup.remove(child)
      child.traverse((o) => {
        const m = o as THREE.Mesh
        if (m.isMesh) {
          m.geometry.dispose()
          ;(m.material as THREE.Material).dispose()
        }
      })
    }
    for (const f of markers ?? []) {
      const g = new THREE.Group()
      g.position.set(...f.centre)
      const tag = { kind: 'fracture', name: f.label, id: f.id }
      const solid = new THREE.MeshStandardMaterial({ color: COLORS.fracture, emissive: COLORS.fracture, emissiveIntensity: 0.45, roughness: 0.5 })
      if (f.kind === 'ring' && f.axis) {
        g.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), new THREE.Vector3(...f.axis).normalize())
        const ring = new THREE.Mesh(new THREE.TorusGeometry(f.radius, Math.max(0.0007, f.radius * 0.11), 12, 64), solid)
        const plane = new THREE.Mesh(
          new THREE.CircleGeometry(f.radius, 48),
          new THREE.MeshBasicMaterial({ color: COLORS.fracture, transparent: true, opacity: 0.35, side: THREE.DoubleSide, depthWrite: false }),
        )
        ring.userData = plane.userData = tag
        g.add(ring, plane)
      } else {
        const dot = new THREE.Mesh(new THREE.SphereGeometry(0.0016, 20, 14), solid)
        const halo = new THREE.Mesh(
          new THREE.SphereGeometry(f.radius, 32, 20),
          new THREE.MeshBasicMaterial({ color: COLORS.fracture, transparent: true, opacity: 0.28, depthWrite: false }),
        )
        dot.userData = halo.userData = tag
        g.add(dot, halo)
      }
      this.fractureGroup.add(g)
    }
  }

  select(name: string | null): void {
    this.selected = name
    this.recolor()
  }

  dispose(): void {
    this.renderer.setAnimationLoop(null)
    this.resize.disconnect()
    this.canvas.removeEventListener('pointermove', this.onMove)
    this.canvas.removeEventListener('pointerdown', this.onDown)
    this.canvas.removeEventListener('pointerup', this.onUp)
    this.canvas.removeEventListener('pointerleave', this.onLeave)
    this.canvas.removeEventListener('dblclick', this.onDoubleClick)
    this.controls.dispose()
    this.root.traverse((o) => {
      const m = o as THREE.Mesh
      if (m.isMesh) {
        m.geometry.dispose()
        ;(m.material as THREE.Material).dispose()
      }
    })
    this.renderer.dispose()
  }

  private fitCanvas(): void {
    const el = this.canvas.parentElement ?? this.canvas
    const { width, height } = el.getBoundingClientRect()
    if (width < 2 || height < 2) return
    this.renderer.setSize(width, height, false)
    this.canvas.style.width = `${width}px`
    this.canvas.style.height = `${height}px`
    this.camera.aspect = width / height
    this.camera.updateProjectionMatrix()
  }

  private pick(e: { clientX: number; clientY: number }): THREE.Object3D | null {
    return this.pickHit(e)?.object ?? null
  }

  /** What's under the pointer, and where: a fracture marker first, then a landmark, then a bone. */
  private pickHit(e: { clientX: number; clientY: number }): THREE.Intersection | null {
    const rect = this.canvas.getBoundingClientRect()
    this.pointer.set(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1)
    this.raycaster.setFromCamera(this.pointer, this.camera)
    const fractures = this.raycaster.intersectObjects(this.fractureGroup.children, true)
    if (fractures.length) return fractures[0]
    const marks = this.raycaster.intersectObjects(this.landmarkGroup.children.filter((c) => c.visible), false)
    if (marks.length) return marks[0]
    const visible = [...this.bones.values()].filter((m) => m.visible)
    const hits = this.raycaster.intersectObjects(visible, false)
    return hits.length ? hits[0] : null
  }

  /** Move the turning point a step along its glide (0.3 s, easing out). */
  private stepGlide(): void {
    const g = this.glide
    if (!g) return
    const k = Math.min(1, (performance.now() - g.t0) / 300)
    const step = g.delta.clone().multiplyScalar(1 - (1 - k) ** 3).sub(g.done)
    this.controls.target.add(step)
    this.camera.position.add(step)
    g.done.add(step)
    if (k >= 1) this.glide = null
  }

  private onDoubleClick = (e: MouseEvent): void => {
    const hit = this.pickHit(e)
    if (hit) this.turnAround(hit.point)
  }

  private recolor(): void {
    for (const [name, mesh] of this.bones) {
      const mat = mesh.material as THREE.MeshStandardMaterial
      const base = LEG.has(name) ? COLORS.leg : COLORS.bone
      const c = name === this.selected ? COLORS.selected : mesh === this.hovered ? COLORS.hover : base
      if (mat.transparent !== this.xray) {
        mat.transparent = this.xray
        // Blending is baked into the render pipeline, so it must be rebuilt (the WebGL 2 fallback
        // otherwise keeps drawing the bone opaque).
        mat.needsUpdate = true
      }
      // A fractured bone's own vertex alpha already fades all but its breaks (withBreakAlpha).
      mat.opacity = this.xray && !mesh.userData.breaks ? SEE_THROUGH : 1
      mat.depthWrite = !this.xray
      mat.color.setHex(c)
    }
  }

  private onMove = (e: PointerEvent): void => {
    if (e.buttons) return
    const hit = this.pick(e)
    if (hit !== this.hovered) {
      this.hovered = hit
      this.recolor()
      this.events.onHover(hit ? { kind: hit.userData.kind, name: hit.userData.name } : null)
    }
    this.canvas.style.cursor = hit ? 'pointer' : 'grab'
  }

  private onDown = (e: PointerEvent): void => {
    // On touch, note what's under the finger as it lands: any drift before it lifts also turns the view,
    // which can slide a neighbouring bone under it.
    this.downAt = { x: e.clientX, y: e.clientY, hit: e.pointerType === 'touch' ? this.pickHit(e) : undefined }
    // Taking hold of the view stops a glide in progress.
    this.glide = null
  }

  private onUp = (e: PointerEvent): void => {
    const down = this.downAt
    if (!down) return
    const moved = Math.hypot(e.clientX - down.x, e.clientY - down.y)
    this.downAt = null
    // A finger drifts a little even on a deliberate tap; the mouse keeps the tighter limit.
    if (moved > (e.pointerType === 'touch' ? 10 : 4)) {
      this.lastTap = null
      return
    }
    if (e.pointerType === 'touch') {
      // A second tap close by and soon after: turn around that spot (the mouse has dblclick for this).
      const last = this.lastTap
      if (last && e.timeStamp - last.t < 320 && Math.hypot(down.x - last.x, down.y - last.y) < 30) {
        this.lastTap = null
        if (down.hit) this.turnAround(down.hit.point)
      } else this.lastTap = { t: e.timeStamp, x: down.x, y: down.y }
    }
    const hit = down.hit !== undefined ? down.hit?.object ?? null : this.pick(e)
    if (hit && hit.userData.kind === 'fracture') {
      this.select(null)
      this.events.onSelect(`fracture:${hit.userData.id as string}`)
      return
    }
    const name = hit && hit.userData.kind === 'bone' ? (hit.userData.name as string) : null
    this.select(name)
    this.events.onSelect(name)
  }

  private onLeave = (): void => {
    this.hovered = null
    this.recolor()
    this.events.onHover(null)
  }
}
