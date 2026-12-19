import { useEffect, useState, type ReactNode } from 'react'
import { apiUrl } from '../lib/api'
import { type FitReport, getJson, type Side, SIDES, type Validation } from '../model/fitData'

/**
 * The "How it works" tab: one diagram of how the X-rays became the 3D model.
 *
 * Main flow: X-rays → normalise → landmarks → viewing angles → fit → model with fractures.
 * The CT bone atlas joins at the fit, and the fracture branch (marked by eye on the normalised
 * X-rays) joins at the end. On a computer the two side inputs sit in lanes beside the main flow;
 * on a phone each is joined onto the step it feeds (see .flow in styles.css).
 */

// #/notes/<id> scrolls to and highlights these boxes. The old section names still work:
// the 3D tab links to #/notes/fractures and #/notes/bones.
const TARGETS: Record<string, string[]> = {
  xrays: ['xrays'],
  normalise: ['normalise'],
  landmarks: ['landmarks'],
  angles: ['angles'],
  atlas: ['atlas'],
  fit: ['fit'],
  fractures: ['fractures', 'model'],
  model: ['model'],
  data: ['data'],
  bones: ['fit', 'atlas'],
  method: ['xrays'],
}

function showTarget(hash: string) {
  const ids = TARGETS[hash.split('/')[2] ?? '']
  if (!ids) return
  const els = ids.map((id) => document.getElementById(`step-${id}`)).filter((e): e is HTMLElement => !!e)
  els[0]?.scrollIntoView({ block: 'center' })
  for (const el of els) {
    el.classList.remove('lit')
    void el.offsetWidth // restart the highlight if it's already showing
    el.classList.add('lit')
  }
}

/** Held-out check: fitted on 5 views, tested on the 6th, in turn. */
type Check = Partial<Record<Side, Validation>>

async function loadCheck(side: Side): Promise<Validation | null> {
  const report = await getJson<FitReport>(apiUrl(`fit/${side}.json`))
  return getJson<Validation>(apiUrl(`fit/${side}_validation_${report?.mode ?? 'full'}.json`))
}

function Box(props: {
  id: string
  badge: string
  title: string
  kind?: 'side' | 'frac' | 'end'
  tag?: string
  children: ReactNode
}) {
  return (
    <div id={`step-${props.id}`} className={`flow-box fa-${props.id} ${props.kind ?? ''}`}>
      <div className="flow-head">
        <span className="flow-badge">{props.badge}</span>
        <b>{props.title}</b>
        {props.tag && <span className="flow-tag">{props.tag}</span>}
      </div>
      {props.children}
    </div>
  )
}

const Down = ({ n }: { n: number }) => <div className={`flow-arrow fa-a${n}`} aria-hidden />

export function NotesPage() {
  const [check, setCheck] = useState<Check>({})
  const [loaded, setLoaded] = useState(false)

  useEffect(() => {
    Promise.all(SIDES.map(loadCheck))
      .then(([left, right]) => setCheck({ left: left ?? undefined, right: right ?? undefined }))
      .catch(() => undefined)
      .finally(() => setLoaded(true))
  }, [])

  // Links like #/notes/fractures (from the 3D tab) jump to the matching step, once the check line
  // above it is in so the layout doesn't shift afterwards.
  useEffect(() => {
    if (!loaded) return
    const onHash = () => showTarget(window.location.hash)
    onHash()
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [loaded])

  const { left, right } = check

  return (
    <div className="notes">
      <article className="notes-inner">
        <h1>How it works</h1>
        <p className="muted">
          How 12 plain X-rays became a 3D model of both feet, with any fractures on it. Image analysis, not a
          diagnosis.
        </p>

        <div className="flow">
          <Box id="xrays" badge="1" title="12 X-rays">
            <p>Left and right foot and ankle: AP, oblique and lateral views of each (4 exams × 3 views).</p>
          </Box>
          <Down n={1} />

          <Box id="normalise" badge="2" title="Normalise">
            <p>
              All turned to one orientation (left sides mirrored), brightness converted to how much X-ray each spot
              absorbed, and every pixel sorted into anatomy, air, side marker or unusable.
            </p>
          </Box>
          <Down n={2} />

          <Box id="landmarks" badge="3" title="Landmarks, by eye">
            <p>
              29 bony landmarks and the tibial and fibular shaft lines marked on every view, each graded sure (±0.75 mm),
              approximate (±2 mm) or rough (±5 mm).
            </p>
          </Box>
          <Down n={3} />

          <Box id="angles" badge="4" title="Viewing angles">
            <p>
              For each side, all six views are solved together: the beam angle and magnification of every shot, and how
              the foot moved between shots. Each landmark then sits in 3D where its sightlines from the different views
              cross.
            </p>
          </Box>
          <Down n={4} />

          <Box id="atlas" badge="CT" title="CT bone atlas" kind="side" tag="Outside data">
            <p>
              The average shape of each of 28 bones, and the main ways it varies between people, from 60 feet in 30
              public cadaver CT scans.
            </p>
          </Box>

          <Box id="fit" badge="5" title="Fit to the X-rays">
            <p>
              The atlas foot is sized and placed on the landmarks. A GPU then draws simulated X-rays of it and adjusts
              the foot's size, each bone's shape and each view's angle until the bone edges line up with the real
              X-rays. Toes are placed from landmarks only.
            </p>
            {left && right && (
              <p className="flow-note">
                Check: fitted to 5 views and tested on the 6th, in turn, it matched the unseen view better than the
                landmarks alone in {right.improved} of {right.folds.length} (right) and {left.improved} of{' '}
                {left.folds.length} (left).
              </p>
            )}
          </Box>
          <Down n={5} />

          <div className="flow-lane fa-fx">
            <Box id="fractures" badge="Fx" title="Fractures, by eye" kind="frac" tag="From step 2">
              <p>Read on the normalised X-rays, each against the same view of the other foot.</p>
              <p>
                A break at the base of the 5th metatarsal is traced as a line on each view that shows it; a small break in
                the neck of the talus is marked as a spot.
              </p>
            </Box>
          </div>

          <Box id="model" badge="6" title="3D model with fractures" kind="end">
            <p>
              Each break is located in 3D where the beams through its marks on the different views cross, then cut into the
              fitted bone in red, drawn wider than it is so it can be seen. Where there is a CT of the ankle, the talus can be
              the real one instead: segmented from the CT with its breaks in red, nothing widened, and set into the fitted foot.
            </p>
            <p className="flow-note">
              <a href="#/model">Open the 3D model</a>
            </p>
          </Box>

          {/* Connectors for the side lanes (computer layout only). */}
          <div className="flow-wire fa-w1" aria-hidden />
          <div className="flow-wire fa-w2" aria-hidden />
          <div className="flow-wire fa-w3" aria-hidden />
          <div className="flow-wire fa-w4" aria-hidden />
          <div className="flow-wire fa-w5" aria-hidden />
        </div>

        <footer id="step-data" className="flow-foot muted">
          <p>
            Bone shapes adapted from{' '}
            <a href="https://huggingface.co/datasets/BoneHub/vsd-feet-seg" target="_blank" rel="noreferrer">
              BoneHub/vsd-feet-seg
            </a>{' '}
            (doi:10.57967/hf/10470; Fischer et al. 2023, <i>Scientific Data</i> 10:763), licensed{' '}
            <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/" target="_blank" rel="noreferrer">
              CC BY-NC-SA 4.0
            </a>
            . Non-commercial use only; the models made from it carry the same licence.
          </p>
        </footer>
      </article>
    </div>
  )
}
