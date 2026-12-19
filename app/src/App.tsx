import { lazy, Suspense, useEffect, useState } from 'react'
import { AnnotatePage } from './annotate/AnnotatePage'
import { NotesPage } from './notes/NotesPage'

// The 3D page pulls in three.js; load it only when it's opened.
const ModelPage = lazy(() => import('./model/ModelPage'))
// Visual Verification: loaded when opened too (its camera views use three.js).
const VerifyPage = lazy(() => import('./verify/VerifyPage'))

type Tab = 'landmarks' | 'model' | 'verify' | 'notes'

function tabFromHash(): Tab {
  const h = window.location.hash
  if (h === '#/model') return 'model'
  // #/verify/<image name> opens that X-ray in the model-on-each-X-ray check.
  if (h === '#/verify' || h.startsWith('#/verify/')) return 'verify'
  // #/notes/<step> links straight to a step of the How it works diagram.
  if (h === '#/notes' || h.startsWith('#/notes/')) return 'notes'
  return 'landmarks'
}

export function App() {
  const [tab, setTab] = useState<Tab>(tabFromHash)

  useEffect(() => {
    const onHash = () => setTab(tabFromHash())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  return (
    <div className="app">
      <header className="topbar">
        <span className="brand">Bones</span>
        <nav>
          <a className={`tab ${tab === 'landmarks' ? 'on' : ''}`} href="#/landmarks">
            Landmarks
          </a>
          <a className={`tab ${tab === 'model' ? 'on' : ''}`} href="#/model">
            3D model
          </a>
          <a className={`tab ${tab === 'verify' ? 'on' : ''}`} href="#/verify">
            <span className="long">Visual Verification</span>
            <span className="short">Verify</span>
          </a>
          <a className={`tab ${tab === 'notes' ? 'on' : ''}`} href="#/notes">
            {/* The full name doesn't fit a phone's tab bar. */}
            <span className="long">How it works</span>
            <span className="short">Notes</span>
          </a>
        </nav>
      </header>
      {tab === 'landmarks' ? (
        <AnnotatePage />
      ) : tab === 'notes' ? (
        <NotesPage />
      ) : tab === 'verify' ? (
        <Suspense fallback={<div className="loading">Loading…</div>}>
          <VerifyPage />
        </Suspense>
      ) : (
        <Suspense fallback={<div className="loading">Loading 3D viewer…</div>}>
          <ModelPage />
        </Suspense>
      )}
    </div>
  )
}
