import { useEffect, useMemo, useState } from 'react'
import { fetchAnnotations, fetchCatalog, fetchFractureSites, fetchImages, loadImage } from '../lib/api'
import type { FractureSite } from '../lib/fractureSites'
import type { AnnotationsDoc, Catalog, ImageInfo, RawImage, Target } from '../lib/types'
import { useCompact } from '../lib/useCompact'
import { FracturePanel } from './FracturePanel'
import { bestImage, FRACTURE_RED, fracturesOnImage, imageShowsFracture, shapeOf } from './fractures'
import { type FocusRequest, type HoverInfo, ImageCanvas } from './ImageCanvas'
import { LandmarkPanel } from './LandmarkPanel'
import { statusOf } from './marks'

const VIEW_NAMES: Record<string, string> = { ap: 'Front (AP)', oblique: 'Angled (oblique)', lateral: 'Side (lateral)' }
const LABEL_NAMES = ['unusable', 'air', 'anatomy', 'side marker']
const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1)

function autoWindow(img: RawImage): [number, number] {
  const hist = new Uint32Array(4096)
  let n = 0
  for (let i = 0; i < img.pixels.length; i += 3) {
    if (img.labels[i] === 0) continue
    hist[img.pixels[i] & 4095]++
    n++
  }
  const pick = (q: number) => {
    let acc = 0
    for (let v = 0; v < 4096; v++) {
      acc += hist[v]
      if (acc >= q * n) return v
    }
    return 4095
  }
  return [pick(0.005), pick(0.995)]
}

/** Read-only record of the stage 2 landmarks placed on each X-ray. */
export function AnnotatePage() {
  const [catalog, setCatalog] = useState<Catalog | null>(null)
  const [images, setImages] = useState<ImageInfo[]>([])
  const [doc, setDoc] = useState<AnnotationsDoc | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [current, setCurrent] = useState(0)
  const [raw, setRaw] = useState<{ name: string; img: RawImage } | null>(null)
  const [windows, setWindows] = useState<Record<string, [number, number]>>({})
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [showAll, setShowAll] = useState(false)
  const [dimUnusable, setDimUnusable] = useState(true)
  const [fitToken, setFitToken] = useState(0)
  const [hover, setHover] = useState<HoverInfo | null>(null)
  const [fractures, setFractures] = useState<FractureSite[]>([])
  const [showFractures, setShowFractures] = useState(true)
  const [selectedFractureId, setSelectedFractureId] = useState<string | null>(null)
  const [focus, setFocus] = useState<(FocusRequest & { name: string }) | null>(null)
  const compact = useCompact()

  useEffect(() => {
    Promise.all([fetchCatalog(), fetchImages(), fetchAnnotations()])
      .then(([c, imgs, d]) => {
        setCatalog(c)
        setImages(imgs)
        setDoc(d)
      })
      .catch((e: unknown) => setLoadError(String(e)))
    // Optional: without the findings the X-rays simply show no fractures.
    fetchFractureSites()
      .then((d) => setFractures(d.fractures))
      .catch(() => setFractures([]))
  }, [])

  const info = images[current] as ImageInfo | undefined
  const fracturesHere = useMemo(() => (info ? fracturesOnImage(fractures, info) : []), [fractures, info])

  useEffect(() => {
    if (!info) return
    let alive = true
    setRaw(null)
    loadImage(info.name)
      .then((img) => {
        if (!alive) return
        setRaw({ name: info.name, img })
        setWindows((w) => (w[info.name] ? w : { ...w, [info.name]: autoWindow(img) }))
      })
      .catch((e: unknown) => setLoadError(String(e)))
    // Preload the next image in the background.
    const next = images[current + 1]
    if (next) loadImage(next.name).catch(() => undefined)
    return () => {
      alive = false
    }
  }, [info, images, current])

  const targets: Target[] = useMemo(() => {
    if (!catalog || !info) return []
    const all: Target[] = [
      ...catalog.points.map((t) => ({ ...t, kind: 'point' as const })),
      ...catalog.lines.map((t) => ({ ...t, kind: 'line' as const })),
    ]
    return showAll ? all : all.filter((t) => t.views.includes(info.viewKey))
  }, [catalog, info, showAll])

  const marks = info && doc ? doc.images[info.name] : undefined
  const selected = targets.find((t) => t.id === selectedId) ?? null

  // Keep the selected landmark when switching images if it's listed there; otherwise select the first.
  useEffect(() => {
    if (!targets.length) return
    setSelectedId((id) => (id && targets.some((t) => t.id === id) ? id : targets[0].id))
  }, [targets])

  const stepLandmark = (dir: 1 | -1) => {
    if (!targets.length) return
    const i = targets.findIndex((t) => t.id === selectedId)
    setSelectedId(targets[(i + dir + targets.length) % targets.length].id)
  }
  const goImage = (i: number) => {
    if (i < 0 || i >= images.length) return
    setCurrent(i)
    setFocus(null)
  }
  /** Select a fracture and centre it: on this X-ray if it's drawn here, else on the X-ray that shows it best. */
  const showFracture = (id: string) => {
    const f = fractures.find((x) => x.id === id)
    if (!f || !info) return
    setShowFractures(true)
    setSelectedFractureId(id)
    const i = shapeOf(f.views[info.name], info.spacingMm) ? current : bestImage(f, images)
    const im = images[i]
    const shape = im && shapeOf(f.views[im.name], im.spacingMm)
    if (!shape) return
    setCurrent(i)
    setFocus({ name: im.name, x: shape.centre[0], y: shape.centre[1], r: shape.ring, token: performance.now() })
  }
  const shortName = (im: ImageInfo) => `${cap(im.side)} ${im.part} · ${VIEW_NAMES[im.view]}`

  // Keyboard shortcuts (viewing only).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return
      if (e.ctrlKey || e.metaKey || e.altKey) return
      if (e.key === 'n' || e.key === 'Tab') {
        e.preventDefault()
        stepLandmark(e.shiftKey ? -1 : 1)
      } else if (e.key === 'N') stepLandmark(-1)
      else if (e.key === ']') goImage(current + 1)
      else if (e.key === '[') goImage(current - 1)
      else if (e.key === 'f' || e.key === 'F') setFitToken((t) => t + 1)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  if (loadError) return <div className="error">Couldn't load data: {loadError}. Has stage 1 been run?</div>
  if (!catalog || !doc || !info) return <div className="loading">Loading…</div>

  const win = windows[info.name]
  const exams = [...new Set(images.map((i) => i.examKey))]

  const contrastControls = win && (
    <>
      <label title="Raw value shown as white (bone)">
        White
        <input
          type="range"
          min={0}
          max={4095}
          value={win[0]}
          onChange={(e) => setWindows((w) => ({ ...w, [info.name]: [Math.min(+e.target.value, win[1] - 1), win[1]] }))}
        />
      </label>
      <label title="Raw value shown as black (air)">
        Black
        <input
          type="range"
          min={0}
          max={4095}
          value={win[1]}
          onChange={(e) => setWindows((w) => ({ ...w, [info.name]: [win[0], Math.max(+e.target.value, win[0] + 1)] }))}
        />
      </label>
      <button onClick={() => raw && setWindows((w) => ({ ...w, [info.name]: autoWindow(raw.img) }))}>Auto contrast</button>
    </>
  )
  const dimControl = (
    <label className="check">
      <input type="checkbox" checked={dimUnusable} onChange={(e) => setDimUnusable(e.target.checked)} />
      Dim unusable area
    </label>
  )
  const fractureToggle = fractures.length > 0 && (
    <label className="check frac-toggle">
      <input type="checkbox" checked={showFractures} onChange={(e) => setShowFractures(e.target.checked)} />
      {/* On phones it sits beside the Fractures heading. */}
      {compact ? 'Show' : 'Fractures'}
    </label>
  )
  const fracturePanel = (
    <FracturePanel
      sites={fractures}
      images={images}
      info={info}
      selectedId={selectedFractureId}
      viewName={shortName}
      toggle={compact ? fractureToggle : undefined}
      onShow={showFracture}
    />
  )
  const fractureFlag = (im: ImageInfo) => imageShowsFracture(fractures, im.name)
  const fractureKey = (
    <>
      <b style={{ color: FRACTURE_RED }}>Red</b> marks a fracture. A solid ring: it shows on that X-ray. A dashed ring:
      it can't be seen there, only where it should be.
    </>
  )
  const canvas =
    raw && raw.name === info.name && win ? (
      <ImageCanvas
        image={raw.img}
        info={info}
        marks={marks}
        catalog={catalog}
        selected={selected}
        windowRange={win}
        dimUnusable={dimUnusable}
        fitToken={fitToken}
        fractures={fracturesHere}
        showFractures={showFractures}
        selectedFractureId={selectedFractureId}
        focus={focus && focus.name === info.name ? focus : null}
        onSelectMark={setSelectedId}
        onSelectFracture={setSelectedFractureId}
        onHover={setHover}
      />
    ) : (
      <div className="canvas-wrap loading">Loading image…</div>
    )
  const landmarkPanel = (
    <LandmarkPanel
      catalog={catalog}
      info={info}
      marks={marks}
      targets={targets}
      selectedId={selectedId}
      showAll={showAll}
      onShowAll={setShowAll}
      onSelect={setSelectedId}
    />
  )

  // Phones: the X-ray on top (or on the left, sideways) with a picker above it, and everything else in
  // one scrolling pane. No hover readout or keyboard shortcuts here: those need a mouse and keyboard.
  if (compact) {
    return (
      <div className="annotate-m">
        <main className="viewer">
          <div className="imagebar">
            <button className="step" aria-label="Previous X-ray" disabled={current === 0} onClick={() => goImage(current - 1)}>
              ‹
            </button>
            <select aria-label="X-ray" value={current} onChange={(e) => goImage(+e.target.value)}>
              {images.map((im, i) => {
                const flag = fractureFlag(im)
                return (
                  <option key={im.name} value={i}>
                    {shortName(im)}
                    {flag === 'seen' ? ' · fracture' : flag === 'possible' ? ' · fracture?' : ''}
                  </option>
                )
              })}
            </select>
            <button
              className="step"
              aria-label="Next X-ray"
              disabled={current === images.length - 1}
              onClick={() => goImage(current + 1)}
            >
              ›
            </button>
          </div>
          {canvas}
          <button className="fit-fab" onClick={() => setFitToken((t) => t + 1)}>
            Fit
          </button>
        </main>
        <div className="m-details">
          {info.mirrored && <p className="note">Mirrored to look like a right foot. Inner and outer still mean the anatomy.</p>}
          {fractures.length > 0 && <div className="m-section m-fractures">{fracturePanel}</div>}
          {landmarkPanel}
          <section className="m-section">
            <h3>Contrast</h3>
            <div className="m-contrast">
              {contrastControls}
              {dimControl}
            </div>
          </section>
          <section className="m-section">
            <h3>Viewing</h3>
            <ul>
              <li>Pinch to zoom and drag to move around. Double-tap to zoom in on a spot, and again to see the whole X-ray.</li>
              <li>Tap a mark, or a landmark in the list, to highlight it and read what it is.</li>
              <li>The circle shows how sure each mark was.</li>
              {fractures.length > 0 && <li>{fractureKey}</li>}
            </ul>
          </section>
        </div>
      </div>
    )
  }

  return (
    <div className="annotate">
      <aside className="panel images">
        <h2>Images</h2>
        {exams.map((exam) => (
          <section key={exam}>
            <h3>{cap(exam.replace('-', ' '))}</h3>
            {images.map((im, i) =>
              im.examKey !== exam ? null : (
                <button key={im.name} className={`image-item ${i === current ? 'on' : ''}`} onClick={() => goImage(i)}>
                  <span>
                    {VIEW_NAMES[im.view]}
                    {fractureFlag(im) === 'seen' && <span className="frac-dot" title="A fracture shows on this X-ray" />}
                    {fractureFlag(im) === 'possible' && (
                      <span className="frac-dot hollow" title="A possible sign of a fracture on this X-ray" />
                    )}
                  </span>
                  <span className="muted">
                    {
                      [...catalog.points, ...catalog.lines].filter(
                        (t) => t.views.includes(im.viewKey) && statusOf(doc.images[im.name], t.id).state !== 'missing',
                      ).length
                    }
                    /{[...catalog.points, ...catalog.lines].filter((t) => t.views.includes(im.viewKey)).length}
                  </span>
                </button>
              ),
            )}
          </section>
        ))}
        {fracturePanel}
        <div className="help">
          <h3>Viewing</h3>
          <ul>
            <li>Scroll to zoom; drag to pan.</li>
            <li>Click a mark, or a landmark on the right, to highlight it.</li>
            <li>
              <b>[ ]</b> images, <b>N</b> next landmark, <b>F</b> fit.
            </li>
            <li>The circle shows how sure each mark was.</li>
            {fractures.length > 0 && <li>{fractureKey}</li>}
          </ul>
        </div>
      </aside>

      <main className="viewer">
        <div className="toolbar">
          <strong>
            {cap(info.side)} {info.part} · {VIEW_NAMES[info.view]}
          </strong>
          {info.mirrored && <span className="note">Mirrored to look like a right foot. Inner and outer still mean the anatomy.</span>}
          <span className="spacer" />
          {contrastControls}
          {dimControl}
          {fractureToggle}
          <button onClick={() => setFitToken((t) => t + 1)}>Fit</button>
        </div>
        {canvas}
        <div className="statusbar">
          {hover ? (
            <span>
              x {hover.x.toFixed(1)}, y {hover.y.toFixed(1)} px · {(hover.x * info.spacingMm).toFixed(1)},{' '}
              {(hover.y * info.spacingMm).toFixed(1)} mm
              {hover.value !== null && ` · value ${hover.value} · ${LABEL_NAMES[hover.label ?? 0]}`}
            </span>
          ) : (
            <span>&nbsp;</span>
          )}
        </div>
      </main>

      {landmarkPanel}
    </div>
  )
}
