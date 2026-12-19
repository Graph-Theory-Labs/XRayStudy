import { useEffect, useRef } from 'react'
import type { Catalog, ImageInfo, ImageMarks, Target } from '../lib/types'
import { type MarkStatus, statusOf } from './marks'

interface Props {
  catalog: Catalog
  info: ImageInfo
  marks: ImageMarks | undefined
  targets: Target[]
  selectedId: string | null
  showAll: boolean
  onShowAll: (v: boolean) => void
  onSelect: (id: string) => void
}

function statusLine(st: MarkStatus, catalog: Catalog): string {
  if (st.state === 'hidden') return 'Not visible on this X-ray.'
  if (st.state === 'missing') return 'Not marked on this X-ray.'
  const level = catalog.confidence_levels[st.confidence]
  return `Marked as ${level.label.toLowerCase()}, to within about ±${level.sigma_mm} mm.`
}

export function LandmarkPanel(p: Props) {
  const groups = p.catalog.rigid_groups
  const byGroup = new Map<string, Target[]>()
  for (const t of p.targets) {
    const list = byGroup.get(t.group) ?? []
    list.push(t)
    byGroup.set(t.group, list)
  }
  const done = p.targets.filter((t) => statusOf(p.marks, t.id).state !== 'missing').length

  // Bring the highlighted landmark into view, e.g. after tapping its mark on the X-ray. Not for the
  // first landmark picked on load, so the list opens at its top.
  const selectedRef = useRef<HTMLDivElement>(null)
  const prevSelected = useRef(p.selectedId)
  useEffect(() => {
    if (prevSelected.current !== null) selectedRef.current?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
    prevSelected.current = p.selectedId
  }, [p.selectedId])

  return (
    <aside className="panel landmarks">
      <div className="panel-head">
        <h2>Landmarks</h2>
        <span className="muted">
          {done} / {p.targets.length} marked
        </span>
      </div>
      <label className="check">
        <input type="checkbox" checked={p.showAll} onChange={(e) => p.onShowAll(e.target.checked)} />
        Show landmarks not usually visible in this view
      </label>
      <div className="landmark-list">
        {[...byGroup.entries()].map(([group, list]) => (
          <section key={group}>
            <h3>
              <span className="swatch" style={{ background: groups[group]?.color }} />
              {groups[group]?.label ?? group}
            </h3>
            {list.map((t) => {
              const st = statusOf(p.marks, t.id)
              const sel = t.id === p.selectedId
              const expected = t.views.includes(p.info.viewKey)
              return (
                <div key={t.id} ref={sel ? selectedRef : undefined} className={`lm ${sel ? 'selected' : ''} ${st.state}`}>
                  <button className="lm-row" onClick={() => p.onSelect(t.id)} title={t.description}>
                    <span className="lm-name">
                      {t.name}
                      {t.kind === 'line' && <span className="tag">line</span>}
                      {!expected && <span className="tag">unusual</span>}
                    </span>
                    <span className={`badge ${st.state}`}>
                      {st.state === 'placed'
                        ? p.catalog.confidence_levels[st.confidence].label
                        : st.state === 'hidden'
                          ? 'Not visible'
                          : '—'}
                    </span>
                  </button>
                  {sel && (
                    <div className="lm-detail">
                      <p>{t.description}</p>
                      <p className={`status ${st.state}`}>{statusLine(st, p.catalog)}</p>
                    </div>
                  )}
                </div>
              )
            })}
          </section>
        ))}
      </div>
    </aside>
  )
}
