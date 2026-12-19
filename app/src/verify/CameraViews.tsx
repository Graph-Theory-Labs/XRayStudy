/**
 * Visual Verification, "Where each X-ray was taken from": the fitted foot in 3D with each of its
 * six X-rays placed around it as a small film, at the viewing angle stage 3 solved for it from
 * the landmarks, with an arrow for the beam. Tap a film for its angles and their uncertainty.
 *
 * Data: /api/camera-views (cameraViewsData.ts) and a thumbnail per X-ray; the foot is the same
 * fitted GLB and viewer as the 3D model tab.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import * as THREE from 'three/webgpu'
import { FootViewer } from '../model/viewer'
import { type Side, viewLabel } from '../model/fitData'
import { apiUrl } from '../lib/api'
import { useCompact, useMediaQuery } from '../lib/useCompact'
import { type CameraView, type CameraViews as CameraViewsDoc, offTextbookDeg } from './cameraViewsData'
import { FILM_COLOURS, FilmScene } from './filmScene'

const TEXTBOOK: Record<string, string> = {
  'foot-ap': 'from above, straight down onto the top of the foot',
  'foot-oblique': 'from above, turned toward the outer side of the foot',
  'foot-lateral': 'from the inner side of the foot',
  'ankle-ap': 'from the front of the ankle',
  'ankle-oblique': 'from the front, turned toward the outer side of the ankle',
  'ankle-lateral': 'from the inner side of the ankle',
}
const VIEW_WORD: Record<string, string> = { ap: 'front', oblique: 'angled', lateral: 'side' }

/** #/verify/<image name> → that name. */
function hashImage(): string | null {
  const m = window.location.hash.match(/^#\/verify\/(.+)$/)
  return m ? decodeURIComponent(m[1]) : null
}

const deg = (x: number) => `${Math.abs(x) < 0.05 ? '0' : x.toFixed(Math.abs(x) < 10 ? 1 : 0).replace('-', '−')}°`
const pm = (s: number) => `± ${s.toFixed(s < 10 ? 1 : 0)}°`

export function CameraViews() {
  const wrapRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const viewerRef = useRef<FootViewer | null>(null)
  const filmsRef = useRef<FilmScene | null>(null)
  const [near, setNear] = useState(false)
  const [ready, setReady] = useState(false)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [doc, setDoc] = useState<CameraViewsDoc | null>(null)
  const [side, setSide] = useState<Side>(() => (hashImage()?.startsWith('right-') ? 'right' : 'left'))
  const [selected, setSelected] = useState<string | null>(null)
  const [hovered, setHovered] = useState<string | null>(null)
  const [built, setBuilt] = useState(0)
  const compact = useCompact()
  const touch = useMediaQuery('(pointer: coarse)')

  const views: CameraView[] = doc?.sides[side] ?? []
  const current = views.find((v) => v.name === selected) ?? null

  // Start the 3D view (and its downloads) only when the section comes near the screen.
  useEffect(() => {
    const el = wrapRef.current
    if (!el || near) return
    const io = new IntersectionObserver((e) => e.some((x) => x.isIntersecting) && setNear(true), { rootMargin: '300px' })
    io.observe(el)
    return () => io.disconnect()
  }, [near])

  useEffect(() => {
    if (!near) return
    fetch(apiUrl('camera-views'))
      .then((r) => (r.ok ? (r.json() as Promise<CameraViewsDoc>) : Promise.reject(new Error(String(r.status)))))
      .then(setDoc)
      .catch(() => setError('The viewing angles aren’t available yet (stage 3 hasn’t been solved).'))
  }, [near])

  // An X-ray named in the address (#/verify/<name>) is picked here too.
  useEffect(() => {
    const onHash = () => {
      const name = hashImage()
      if (!name) return
      if (name.startsWith('left-') || name.startsWith('right-')) setSide(name.startsWith('right-') ? 'right' : 'left')
      setSelected(name)
    }
    onHash()
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!near || !canvas) return
    let disposed = false
    const viewer = new FootViewer(canvas, {
      onHover: () => undefined,
      // Bones aren't picked here; a tap is for the films (below).
      onSelect: () => viewer.select(null),
    })
    viewerRef.current = viewer
    viewer
      .init()
      .then(() => !disposed && setReady(true))
      .catch((e: unknown) => setError(String(e)))
    return () => {
      disposed = true
      filmsRef.current?.dispose()
      filmsRef.current = null
      viewer.dispose()
      viewerRef.current = null
    }
  }, [near])

  // Load the side's foot, then place its films.
  useEffect(() => {
    const v = viewerRef.current
    if (!v || !ready || !doc) return
    let alive = true
    setLoading(true)
    filmsRef.current?.dispose()
    filmsRef.current = null
    v.load(apiUrl(`fit/${side}_foot.glb`))
      .then(() => {
        if (!alive) return
        const films = new FilmScene(doc.sides[side] ?? [], v.root, (name) => apiUrl(`camera-views/${encodeURIComponent(name)}.png`))
        v.scene.add(films.group)
        filmsRef.current = films
        setLoading(false)
        setBuilt((n) => n + 1)
      })
      .catch(() => {
        if (!alive) return
        setError('No fitted model for this foot yet.')
        setLoading(false)
      })
    return () => {
      alive = false
    }
  }, [side, ready, doc])

  /** Look from the front, inner side and above, far enough back to see every film. */
  const frame = useCallback(() => {
    const v = viewerRef.current
    const films = filmsRef.current
    if (!v || !films) return
    const model = new THREE.Box3().setFromObject(v.root)
    const pts = [...films.points()]
    for (const x of [model.min.x, model.max.x])
      for (const y of [model.min.y, model.max.y]) for (const z of [model.min.z, model.max.z]) pts.push(new THREE.Vector3(x, y, z))
    // The inner side is -x on a right foot and +x on a left one (glTF, the model as exported).
    // From here both the side films (inner side) and the angled ankle film (front-outer) show.
    const back = new THREE.Vector3(side === 'right' ? -0.32 : 0.32, 0.6, -0.72).normalize()
    const right = new THREE.Vector3(0, 1, 0).cross(back).normalize()
    const up = back.clone().cross(right)
    // Centre what's in view across the screen; keep the model's depth so turning pivots near it.
    let [x0, x1, y0, y1] = [Infinity, -Infinity, Infinity, -Infinity]
    for (const p of pts) {
      ;[x0, x1] = [Math.min(x0, p.dot(right)), Math.max(x1, p.dot(right))]
      ;[y0, y1] = [Math.min(y0, p.dot(up)), Math.max(y1, p.dot(up))]
    }
    const target = right.clone().multiplyScalar((x0 + x1) / 2).addScaledVector(up, (y0 + y1) / 2)
    target.addScaledVector(back, model.getCenter(new THREE.Vector3()).dot(back))
    // Far enough back that every point is inside the field of view, both ways.
    const tv = Math.tan((v.camera.fov * Math.PI) / 360)
    const th = tv * v.camera.aspect
    let dist = 0
    for (const p of pts) {
      const r = p.clone().sub(target)
      dist = Math.max(dist, r.dot(back) + Math.abs(r.dot(right)) / th, r.dot(back) + Math.abs(r.dot(up)) / tv)
    }
    v.focusOn(target.toArray() as [number, number, number], dist * 1.08, undefined, back.toArray() as [number, number, number])
  }, [side])

  useEffect(() => {
    if (built) frame()
  }, [built, frame])

  useEffect(() => {
    filmsRef.current?.setSelected(selected)
  }, [selected, built])
  useEffect(() => {
    filmsRef.current?.setHovered(hovered)
  }, [hovered, built])

  // Taps and hovers on the films (the viewer itself only knows about bones).
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || !ready) return
    const ray = new THREE.Raycaster()
    const pick = (e: PointerEvent) => {
      const v = viewerRef.current
      const films = filmsRef.current
      if (!v || !films) return null
      const r = canvas.getBoundingClientRect()
      ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1), v.camera)
      return films.pick(ray)
    }
    let down: { x: number; y: number; hit: string | null } | null = null
    const onDown = (e: PointerEvent) => {
      down = { x: e.clientX, y: e.clientY, hit: pick(e) }
    }
    const onUp = (e: PointerEvent) => {
      if (!down) return
      const moved = Math.hypot(e.clientX - down.x, e.clientY - down.y)
      // On touch, what was under the finger as it landed counts; drift before lifting also turns the view.
      const hit = e.pointerType === 'touch' ? down.hit : pick(e)
      down = null
      if (moved > (e.pointerType === 'touch' ? 10 : 4)) return
      setSelected(hit)
    }
    const onMove = (e: PointerEvent) => {
      if (e.buttons || e.pointerType === 'touch') return
      const hit = pick(e)
      setHovered(hit)
      if (hit) canvas.style.cursor = 'pointer'
    }
    const onLeave = () => setHovered(null)
    canvas.addEventListener('pointerdown', onDown)
    canvas.addEventListener('pointerup', onUp)
    canvas.addEventListener('pointermove', onMove)
    canvas.addEventListener('pointerleave', onLeave)
    return () => {
      canvas.removeEventListener('pointerdown', onDown)
      canvas.removeEventListener('pointerup', onUp)
      canvas.removeEventListener('pointermove', onMove)
      canvas.removeEventListener('pointerleave', onLeave)
    }
  }, [ready])

  const pickSide = (s: Side) => {
    if (s === side) return
    setSelected(null)
    setHovered(null)
    setSide(s)
  }

  const openOverlay = () => {
    // The hash change opens this X-ray in the model-on-each-X-ray section above.
    requestAnimationFrame(() => document.getElementById('verify-overlays')?.scrollIntoView({ behavior: 'smooth', block: 'start' }))
  }

  const hoverView = views.find((v) => v.name === hovered)

  return (
    <div className={`camviews ${compact ? 'compact' : ''}`}>
      <p className="camviews-caption">
        Each film shows the angle that X-ray was taken from, worked out from the landmarks.{' '}
        {touch ? 'Tap a film for details.' : 'Click a film for details.'}
      </p>
      <div className="camviews-body">
        <div className="camviews-stage">
          <div className="toolbar">
            <div className="segmented">
              <button className={side === 'left' ? 'on' : ''} onClick={() => pickSide('left')}>
                Left foot
              </button>
              <button className={side === 'right' ? 'on' : ''} onClick={() => pickSide('right')}>
                Right foot
              </button>
            </div>
            <span className="spacer" />
            <span className="camviews-key">
              <span className="swatch" style={{ background: FILM_COLOURS.leg }} /> ankle
              <span className="swatch" style={{ background: FILM_COLOURS.foot }} /> foot
            </span>
            <button onClick={frame} disabled={loading}>
              Reset view
            </button>
          </div>
          <div className="canvas-wrap three camviews-canvas" ref={wrapRef}>
            <canvas ref={canvasRef} />
            {(loading || !near) && !error && <div className="overlay">Loading the X-ray angles…</div>}
            {error && <div className="overlay error">{error}</div>}
            {hoverView && !touch && <div className="hover-tag">{viewLabel(hoverView.name)}</div>}
          </div>
          <div className="statusbar">
            <span>
              {touch
                ? 'Drag to turn · two fingers to pan and zoom · double-tap a spot to turn around it · tap a film'
                : 'Drag to rotate · right- or shift-drag to pan · scroll to zoom · double-click a spot to turn around it · click a film'}
            </span>
          </div>
        </div>

        <aside className="panel camviews-info">
          {current ? (
            <Details view={current} onBack={() => setSelected(null)} onOpen={openOverlay} />
          ) : (
            <>
              <h3>The {side} foot’s six X-rays</h3>
              <div className="camviews-list">
                {views.map((v) => (
                  <button key={v.name} className="camviews-item" onClick={() => setSelected(v.name)}>
                    <span className="swatch" style={{ background: FILM_COLOURS[v.body] }} />
                    <span className="camviews-item-name">{viewLabel(v.name)}</span>
                    <span className="camviews-item-off">{deg(offTextbookDeg(v))} from textbook</span>
                  </button>
                ))}
              </div>
              <p className="muted small">
                The arrow is the centre of the beam; the film sits on the side the X-ray came from, facing it, and shows that X-ray
                the way it was taken.
              </p>
            </>
          )}
        </aside>
      </div>
    </div>
  )
}

function Details({ view, onBack, onOpen }: { view: CameraView; onBack: () => void; onOpen: () => void }) {
  const code = view.viewKey.split('-')[1]
  const foot = view.body === 'foot'
  const off = offTextbookDeg(view)
  return (
    <div className="camviews-details">
      <h3>
        <span className="swatch" style={{ background: FILM_COLOURS[view.body] }} /> {viewLabel(view.name)}
      </h3>
      <p>
        {foot ? 'A foot' : 'An ankle'} {VIEW_WORD[code] ?? code} view is taken {TEXTBOOK[view.viewKey] ?? 'at a standard angle'}. This one was
        about <b>{deg(off)}</b> away from that.
      </p>
      <dl>
        <dt>{foot ? 'Turn about the foot’s long axis' : 'Turn of the leg'}</dt>
        <dd>
          <b>{deg(view.angle.value)}</b> {pm(view.angle.sigma)}{' '}
          <span className="muted">
            (textbook {deg(view.angle.standard)}; 0° is {foot ? 'straight down onto the top of the foot' : 'from straight in front'}, −90°
            from the inner side)
          </span>
        </dd>
        <dt>{foot ? 'Tilt toward the heel' : 'Tilt toward the head'}</dt>
        <dd>
          <b>{deg(view.tilt.value)}</b> {pm(view.tilt.sigma)} <span className="muted">(textbook {deg(view.tilt.standard)})</span>
        </dd>
      </dl>
      <p className="muted small">
        ± is one standard deviation, from how precisely the landmarks pin the angle down: the true angle is within it about two times
        in three. The shaded cone around the arrow shows that range.
      </p>
      <div className="camviews-actions">
        <a className="camviews-open" href={`#/verify/${encodeURIComponent(view.name)}`} onClick={onOpen}>
          See the model on this X-ray
        </a>
        <button onClick={onBack}>All six X-rays</button>
      </div>
      <p className="muted small camviews-file">{view.name}</p>
    </div>
  )
}
