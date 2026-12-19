import { createRoot } from 'react-dom/client'
import { App } from './App'
import './styles.css'

// Safari on iPhone/iPad: a two-finger pinch on the X-ray or 3D canvas should zoom the picture, not the
// page. The canvases also set `touch-action: none`; these Safari-only gesture events are a backstop.
for (const type of ['gesturestart', 'gesturechange']) {
  document.addEventListener(type, (e) => {
    if (e.target instanceof HTMLCanvasElement) e.preventDefault()
  })
}

// A long press or slow drag that starts on either picture must not turn into a selection that swallows the
// canvas. styles.css sets user-select: none there; this is the backstop for when Safari starts the selection
// on an ancestor instead. The flag lasts until the finger lifts (a cancelled press keeps it until the next one).
let pressOnPicture = false
const inPicture = (t: EventTarget | null) =>
  !!(t instanceof Element ? t : t instanceof Node ? t.parentElement : null)?.closest('.canvas-wrap')
document.addEventListener('pointerdown', (e) => (pressOnPicture = inPicture(e.target)), true)
document.addEventListener('pointerup', () => (pressOnPicture = false), true)
document.addEventListener('selectstart', (e) => {
  if (pressOnPicture || inPicture(e.target)) e.preventDefault()
})

createRoot(document.getElementById('root')!).render(<App />)
