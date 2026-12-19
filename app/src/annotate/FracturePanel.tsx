import type { ReactNode } from 'react'
import type { FractureSite } from '../lib/fractureSites'
import type { ImageInfo } from '../lib/types'
import { seenOn, shapeOf, statusOnImage } from './fractures'

interface Props {
  sites: FractureSite[]
  images: ImageInfo[]
  info: ImageInfo
  selectedId: string | null
  /** Short name of an X-ray, as in the image list. */
  viewName: (im: ImageInfo) => string
  /** The show/hide switch, where the layout puts it here (phones). */
  toggle?: ReactNode
  onShow: (id: string) => void
}

/** The fractures, each a button that centres it on this X-ray or opens the X-ray that shows it best. */
export function FracturePanel(p: Props) {
  if (!p.sites.length) return null
  return (
    <section className="frac-panel">
      <div className="panel-head">
        <h2>Fractures</h2>
        {p.toggle}
      </div>
      {p.sites.map((f) => {
        const sel = f.id === p.selectedId
        const here = !!shapeOf(f.views[p.info.name], p.info.spacingMm)
        const { seen, possible } = seenOn(f, p.images, p.viewName)
        return (
          <div key={f.id} className={`frac-item ${sel ? 'selected' : ''}`}>
            <button className="frac-row" onClick={() => p.onShow(f.id)}>
              <span className="frac-head">
                <span className="frac-dot" />
                <span className="frac-label">{f.label}</span>
                <span className={`tag frac-conf ${f.confidence.replace(' ', '-')}`}>{f.confidence}</span>
              </span>
              <span className="frac-status">{statusOnImage(f, p.info)}</span>
              <span className="frac-action">{here ? 'Centre it on this X-ray ›' : 'Open the X-ray that shows it best ›'}</span>
            </button>
            {sel && (seen.length > 0 || possible.length > 0) && (
              <div className="frac-more">
                {seen.length > 0 && (
                  <p>
                    Seen on: {seen.join('; ')}.
                  </p>
                )}
                {possible.length > 0 && <p>Possible signs on: {possible.join('; ')}.</p>}
              </div>
            )}
          </div>
        )
      })}
    </section>
  )
}
