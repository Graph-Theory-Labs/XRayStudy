import { useCallback, useEffect, useState } from 'react'
import { ImageCanvas } from '../annotate/ImageCanvas'
import { fetchImages, getJson, loadImage, loadMessage } from '../lib/api'
import { autoWindow } from '../lib/autoWindow'
import type { ImageInfo, RawImage } from '../lib/types'
import { useCompact } from '../lib/useCompact'
import { cap, imageFromHash, shortName, VIEW_NAMES } from '../lib/xrays'
import type { FitReport } from '../model/fitData'
import { type FitStage, loadOverlay, MODEL_GREEN, type OverlayLayer } from './overlays'

/**
 * The model on each X-ray: the fit's simulated X-ray of the model, from each shot's solved camera,
 * drawn in green over the real X-ray. Before fitting (the average atlas foot placed by the landmarks)
 * or after (the fitted model), or off.
 */

type Stage = 'off' | FitStage

const STAGES: { key: Stage; label: string }[] = [
  { key: 'off', label: 'X-ray only' },
  { key: 'before', label: 'Before fit' },
  { key: 'after', label: 'After fit' },
]
type Scores = Record<string, { before: number; after: number }>

export function FitOverlays() {
  const [images, setImages] = useState<ImageInfo[]>([])
  const [scores, setScores] = useState<Scores>({})
  const [loadError, setLoadError] = useState<string | null>(null)
  const [current, setCurrent] = useState(0)
  const [stage, setStage] = useState<Stage>('after')
  const [raw, setRaw] = useState<{ name: string; img: RawImage } | null>(null)
  const [windows, setWindows] = useState<Record<string, [number, number]>>({})
  const [layers, setLayers] = useState<{ name: string; before?: OverlayLayer; after?: OverlayLayer; error?: string } | null>(
    null,
  )
  const [fitToken, setFitToken] = useState(0)
  const compact = useCompact()

  useEffect(() => {
    fetchImages()
      .then((imgs) => {
        setImages(imgs)
        const want = imageFromHash()
        const i = imgs.findIndex((im) => im.name === want)
        if (i >= 0) setCurrent(i)
      })
      .catch((e: unknown) => setLoadError(loadMessage(e, 'No X-rays yet. Run: uv run bones-stage1')))
    // Optional: the edge-match numbers from each side's fit report.
    Promise.all(['left', 'right'].map((side) => getJson<FitReport>(`fit/${side}.json`).catch(() => null))).then(
      (reports) => {
        const out: Scores = {}
        for (const r of reports) for (const v of r?.views ?? []) out[v.name] = { before: v.correlation_before, after: v.correlation_after }
        setScores(out)
      },
    )
  }, [])

  // A link to #/verify/<image name> opened while this tab is showing.
  useEffect(() => {
    const onHash = () => {
      const i = images.findIndex((im) => im.name === imageFromHash())
      if (i >= 0) setCurrent(i)
    }
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [images])

  const info = images[current] as ImageInfo | undefined

  useEffect(() => {
    if (!info) return
    let alive = true
    setRaw(null)
    loadImage(info.name)
      .then((img) => {
        if (!alive) return
        setRaw({ name: info.name, img })
        setWindows((w) => (w[info.name] ? w : { ...w, [info.name]: autoWindow(img.pixels, img.labels) }))
      })
      .catch((e: unknown) => setLoadError(loadMessage(e, `The X-ray ${info.name} is missing.`)))
    setLayers(null)
    Promise.allSettled([loadOverlay(info, 'before'), loadOverlay(info, 'after')]).then(([b, a]) => {
      if (!alive) return
      const failed = [b, a].find((r) => r.status === 'rejected')
      setLayers({
        name: info.name,
        before: b.status === 'fulfilled' ? b.value : undefined,
        after: a.status === 'fulfilled' ? a.value : undefined,
        error: failed ? loadMessage(failed.reason, 'No fitted model for this X-ray yet. Run: uv run bones-fit run') : undefined,
      })
    })
    // Fetch the next X-ray in the background.
    const next = images[current + 1]
    if (next) {
      loadImage(next.name).catch(() => undefined)
      loadOverlay(next, 'before').catch(() => undefined)
      loadOverlay(next, 'after').catch(() => undefined)
    }
    return () => {
      alive = false
    }
  }, [info, images, current])

  const goImage = (i: number) => {
    if (i < 0 || i >= images.length) return
    setCurrent(i)
    // Keep the address pointing at this X-ray, so it can be shared, without a new history entry.
    history.replaceState(null, '', `#/verify/${encodeURIComponent(images[i].name)}`)
  }

  const layer = stage !== 'off' && layers && info && layers.name === info.name ? layers[stage] : undefined
  /** The model, drawn in the X-ray's zoom and pan: fit pixel (i, j) covers X-ray pixels [j*k, (j+1)*k). */
  const underlay = useCallback(
    (ctx: CanvasRenderingContext2D, v: { s: number; tx: number; ty: number }) => {
      if (!layer) return
      const { canvas, k } = layer
      ctx.imageSmoothingEnabled = true
      ctx.imageSmoothingQuality = 'high'
      ctx.drawImage(canvas, v.tx, v.ty, canvas.width * k * v.s, canvas.height * k * v.s)
    },
    [layer],
  )

  // Keyboard shortcuts on computers.
  useEffect(() => {
    if (compact) return
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLSelectElement) return
      if (e.ctrlKey || e.metaKey || e.altKey) return
      if (e.key === ']') goImage(current + 1)
      else if (e.key === '[') goImage(current - 1)
      else if (e.key === '1') setStage('off')
      else if (e.key === '2') setStage('before')
      else if (e.key === '3') setStage('after')
      else if (e.key === 'f' || e.key === 'F') setFitToken((t) => t + 1)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  if (loadError) return <div className="error vo-msg">{loadError}</div>
  if (!info) return <div className="loading vo-msg">Loading…</div>

  const win = windows[info.name]
  const exams = [...new Set(images.map((i) => i.examKey))]
  const score = scores[info.name]
  const fmt = (x: number) => x.toFixed(2).replace('-', '−')

  const canvas =
    raw && raw.name === info.name && win ? (
      <ImageCanvas
        image={raw.img}
        info={info}
        windowRange={win}
        fitToken={fitToken}
        underlay={underlay}
      />
    ) : (
      <div className="canvas-wrap loading">Loading X-ray…</div>
    )

  const stageSwitch = (
    <div className="segmented vo-switch" role="group" aria-label="Model on the X-ray">
      {STAGES.map((s) => (
        <button key={s.key} className={stage === s.key ? 'on' : ''} aria-pressed={stage === s.key} onClick={() => setStage(s.key)}>
          {s.label}
        </button>
      ))}
    </div>
  )

  const caption = (
    <p className="vo-caption">
      <b style={{ color: MODEL_GREEN }}>Green</b> is the model as this X-ray would show it. <b>Before</b>: the average foot from
      a CT bone atlas, placed by the landmarks. <b>After</b>: fitted to this foot's six X-rays. Look for the green to land on
      the bone edges after fitting.
    </p>
  )
  const status = (
    <p className="vo-status">
      {layers?.error ? (
        <span className="error-text">{layers.error}</span>
      ) : stage !== 'off' && !layer ? (
        <span className="muted">Loading the model…</span>
      ) : score ? (
        <>
          Edge match on this X-ray: <b>{fmt(score.before)}</b> before, <b>{fmt(score.after)}</b> after{' '}
          <span className="muted">(correlation of bone edges, where 1 is a perfect match)</span>
        </>
      ) : (
        <span>&nbsp;</span>
      )}
    </p>
  )
  const notes = (
    <ul className="vo-notes">
      <li>
        The toes aren't drawn, because the fit leaves them out, and the shin bones end where the CT atlas stops. Fainter green is
        outside the area the fit compares.
      </li>
      {compact ? (
        <li>Pinch to zoom and drag to move around. Double-tap to zoom in on a spot, and again to see the whole X-ray.</li>
      ) : (
        <li>
          Scroll to zoom; drag to pan. <b>[ ]</b> X-rays, <b>1 2 3</b> X-ray only, before, after, <b>F</b> fit.
        </li>
      )}
    </ul>
  )
  const mirrored = info.mirrored && <p className="note vo-mirror">Mirrored to look like a right foot, as on the Landmarks tab.</p>

  if (compact) {
    return (
      <div className="vo vo-m">
        <div className="imagebar">
          <button className="step" aria-label="Previous X-ray" disabled={current === 0} onClick={() => goImage(current - 1)}>
            ‹
          </button>
          <select aria-label="X-ray" value={current} onChange={(e) => goImage(+e.target.value)}>
            {images.map((im, i) => (
              <option key={im.name} value={i}>
                {shortName(im)}
              </option>
            ))}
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
        <div className="vo-stage">
          {canvas}
          <button className="fit-fab" onClick={() => setFitToken((t) => t + 1)}>
            Fit
          </button>
        </div>
        <div className="vo-controls">
          {stageSwitch}
          {caption}
          {status}
          {mirrored}
          {notes}
        </div>
      </div>
    )
  }

  return (
    <div className="vo">
      <aside className="vo-picker">
        {exams.map((exam) => (
          <section key={exam}>
            <h3>{cap(exam.replace('-', ' '))}</h3>
            {images.map((im, i) =>
              im.examKey !== exam ? null : (
                <button key={im.name} className={`image-item ${i === current ? 'on' : ''}`} onClick={() => goImage(i)}>
                  <span>{VIEW_NAMES[im.view]}</span>
                  {scores[im.name] && (
                    <span className="muted" title="Edge match before → after fitting (1 is a perfect match)">
                      {fmt(scores[im.name].before)} → {fmt(scores[im.name].after)}
                    </span>
                  )}
                </button>
              ),
            )}
          </section>
        ))}
      </aside>
      <div className="vo-main">
        <div className="toolbar">
          <strong>{shortName(info)}</strong>
          <span className="spacer" />
          {stageSwitch}
          <button onClick={() => setFitToken((t) => t + 1)}>Fit</button>
        </div>
        <div className="vo-stage">{canvas}</div>
        <div className="vo-below">
          {caption}
          {status}
          {mirrored}
          {notes}
        </div>
      </div>
    </div>
  )
}
