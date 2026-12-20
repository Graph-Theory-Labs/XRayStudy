import { useEffect, useRef, useState } from 'react'
import { BONE_GROUPS, boneLabel, shortLabel } from './bones'
import { type Fracture, loadFractures } from './fitData'
import { FootViewer, type FractureMarker } from './viewer'
import { apiUrl, loadMessage } from '../lib/api'
import type { Side } from '../lib/types'
import { useMediaQuery } from '../lib/useCompact'
import { viewLabel } from '../lib/xrays'

export default function ModelPage() {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const viewerRef = useRef<FootViewer | null>(null)
  const [ready, setReady] = useState(false)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [backend, setBackend] = useState('')
  const [side, setSide] = useState<Side>('left')
  const [hover, setHover] = useState<{ kind: string; name: string } | null>(null)
  const [selected, setSelected] = useState<string | null>(null)
  const [hidden, setHidden] = useState<Set<string>>(new Set())
  const [showFractures, setShowFractures] = useState(false)
  const [seeThrough, setSeeThrough] = useState(false)
  const [fractures, setFractures] = useState<Partial<Record<Side, Fracture[]>>>({})
  const touch = useMediaQuery('(pointer: coarse)')

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    let disposed = false
    const viewer = new FootViewer(canvas, {
      onHover: (h) => setHover(h ? { kind: h.kind, name: h.kind === 'bone' ? boneLabel(h.name) : h.name } : null),
      onSelect: setSelected,
    })
    viewerRef.current = viewer
    viewer
      .init()
      .then(() => {
        if (disposed) return
        setBackend(viewer.backend)
        setReady(true)
      })
      .catch((e: unknown) => setError(String(e)))
    // Optional: without them the model shows no fractures.
    for (const s of ['right', 'left'] as const) {
      loadFractures(s)
        .then((f) => setFractures((x) => ({ ...x, [s]: f })))
        .catch(() => setFractures((x) => ({ ...x, [s]: [] })))
    }
    return () => {
      disposed = true
      viewer.dispose()
      viewerRef.current = null
    }
  }, [])

  useEffect(() => {
    const v = viewerRef.current
    if (!v || !ready) return
    let alive = true
    setLoading(true)
    setError(null)
    setSelected(null)
    v.load(apiUrl(`fit/${side}_foot.glb`))
      .then(() => alive && setLoading(false))
      .catch((e: unknown) => {
        if (!alive) return
        setError(loadMessage(e, 'No fitted model for this foot yet. Run: uv run bones-fit run'))
        setLoading(false)
      })
    return () => {
      alive = false
    }
  }, [side, ready])

  const sideFractures = fractures[side] ?? []

  useEffect(() => {
    const v = viewerRef.current
    if (!v || loading) return
    for (const g of BONE_GROUPS) for (const b of g.bones) v.setVisible(b, !hidden.has(b))
    v.setSeeThrough(seeThrough)
    v.setFractures(
      showFractures
        ? sideFractures.map<FractureMarker>((f) => ({
            id: f.id,
            kind: f.bone === 'mt5' ? 'ring' : 'spot',
            label: `Fracture: ${f.label}`,
            center: f.center_gltf,
            axis: f.axis_gltf,
            radius: f.radius_m,
          }))
        : null,
    )
    v.select(selected && !selected.startsWith('fracture:') ? selected : null)
  }, [hidden, seeThrough, showFractures, sideFractures, loading, selected])

  const toggle = (bones: string[], on: boolean) =>
    setHidden((h) => {
      const next = new Set(h)
      for (const b of bones) {
        if (on) next.delete(b)
        else next.add(b)
      }
      return next
    })

  const focusFracture = (f: Fracture) => {
    setSelected(`fracture:${f.id}`)
    viewerRef.current?.focusOn(f.center_gltf, f.zoom_distance_m ?? (f.bone === 'mt5' ? 0.075 : 0.05), f.axis_gltf, f.view_dir_gltf)
  }

  const fracture = selected?.startsWith('fracture:') ? sideFractures.find((f) => `fracture:${f.id}` === selected) : undefined
  const bone = selected && !fracture ? selected : null
  const wedge = fracture?.wedge_width_mm
    ? `Two breaks with a wedge of bone between them, about ${fracture.wedge_width_mm.toFixed(1)} mm wide.`
    : ''

  return (
    <div className="model">
      <aside className="panel bones-panel">
        <h2>Bones</h2>
        <div className="buttons">
          <button onClick={() => setHidden(new Set())}>Show all</button>
          <button onClick={() => setHidden(new Set(BONE_GROUPS.flatMap((g) => g.bones)))}>Hide all</button>
        </div>
        {BONE_GROUPS.map((g) => (
          <section key={g.label}>
            <h3>
              <label className="check inline">
                <input type="checkbox" checked={g.bones.every((b) => !hidden.has(b))} onChange={(e) => toggle(g.bones, e.target.checked)} />
                {g.label}
              </label>
            </h3>
            <div className={g.label === 'Toes' ? 'bone-grid' : ''}>
              {g.bones.map((b) => (
                <div key={b} className={`bone-row ${bone === b ? 'on' : ''}`}>
                  <input type="checkbox" checked={!hidden.has(b)} onChange={(e) => toggle([b], e.target.checked)} />
                  <button className="link" onClick={() => setSelected(bone === b ? null : b)} title={boneLabel(b)}>
                    {g.label === 'Toes' ? shortLabel(b).replace('Big toe', 'Big') : boneLabel(b)}
                    {sideFractures.some((f) => f.bone === b) && <span className="frac-dot" title="Fracture marked on this bone" />}
                  </button>
                </div>
              ))}
            </div>
          </section>
        ))}
      </aside>

      <main className="viewer">
        <div className="toolbar">
          <div className="segmented">
            <button className={side === 'left' ? 'on' : ''} onClick={() => setSide('left')}>
              Left foot
            </button>
            <button className={side === 'right' ? 'on' : ''} onClick={() => setSide('right')}>
              Right foot
            </button>
          </div>
          <span className="spacer" />
          <label className="check">
            <input type="checkbox" checked={showFractures} onChange={(e) => setShowFractures(e.target.checked)} />
            Fracture markers
          </label>
          <label className="check" title="Make bones see-through so markers behind them show">
            <input type="checkbox" checked={seeThrough} onChange={(e) => setSeeThrough(e.target.checked)} />
            See-through
          </label>
          <button onClick={() => viewerRef.current?.resetView()}>Reset view</button>
        </div>
        <div className="canvas-wrap">
          <canvas ref={canvasRef} />
          {loading && !error && <div className="overlay">Loading the model…</div>}
          {error && <div className="overlay error">{error}</div>}
          {hover && <div className="hover-tag">{hover.name}</div>}
        </div>
        <div className="statusbar">
          <span>
            {touch
              ? 'Drag to turn · two fingers to pan and zoom · double-tap a spot to turn around it'
              : 'Drag to rotate · right- or shift-drag to pan · scroll to zoom · double-click a spot to turn around it'}
          </span>
          <span className="spacer" />
          <span title="Graphics backend">{backend}</span>
        </div>
      </main>

      <aside className="panel info-panel">
        {fracture ? (
          <>
            <h2 className="frac-title">{fracture.label}</h2>
            <dl>
              {fracture.part_of_bone && (
                <>
                  <dt>Where</dt>
                  <dd>{fracture.part_of_bone}</dd>
                </>
              )}
              {(wedge || fracture.note) && (
                <>
                  <dt>{wedge ? 'Shape' : 'Note'}</dt>
                  <dd>
                    {wedge} {fracture.note}
                  </dd>
                </>
              )}
              <dt>Seen on</dt>
              <dd>
                {fracture.views_used.map(viewLabel).join('; ')}
                {fracture.confidence && ` (${fracture.confidence})`}
              </dd>
            </dl>
            <button className="zoom-button" onClick={() => focusFracture(fracture)}>
              Zoom to it
            </button>
            <p className="muted small">
              {fracture.source === 'ct'
                ? 'The real talus and its breaks, from a CT, set into the fitted foot; not a diagnosis. '
                : 'Drawn larger than it is so it can be seen; not a diagnosis. '}
              <a href="#/notes/fractures">How it was placed</a>
            </p>
          </>
        ) : bone ? (
          <>
            <h2>{boneLabel(bone)}</h2>
            {sideFractures
              .filter((f) => f.bone === bone)
              .map((f) => (
                <button key={f.id} className="frac-button" onClick={() => focusFracture(f)}>
                  Show the fracture on this bone
                </button>
              ))}
            <p className="muted small">
              <a href="#/notes/bones">How this bone was fitted</a>
            </p>
          </>
        ) : (
          <>
            <h2>{side === 'left' ? 'Left' : 'Right'} foot</h2>
            {sideFractures.length > 0 && (
              <div className="frac-list">
                {sideFractures.map((f) => (
                  <button key={f.id} className="frac-button" onClick={() => focusFracture(f)}>
                    <span className="frac-dot" /> {f.label}
                  </button>
                ))}
              </div>
            )}
            <p className="muted">Click a bone or a fracture for details.</p>
          </>
        )}
        <p className="attribution">
          Bone shapes: BoneHub/vsd-feet-seg, CC BY-NC-SA 4.0. <a href="#/notes">How it works</a>
        </p>
      </aside>
    </div>
  )
}
