import { FitOverlays } from './FitOverlays'
import { CameraViews } from './CameraViews'

/**
 * Visual Verification: two checks, by eye, that the 3D model really matches the X-rays.
 *
 * 1. The model on each X-ray (FitOverlays.tsx): the fitted model, simulated as an X-ray from
 *    each shot's solved camera, drawn over the real X-ray, before and after fitting.
 * 2. Where each X-ray was taken from (CameraViews.tsx, owned by the verify-cameras work):
 *    the X-rays at their solved viewing angles around the 3D foot.
 *
 * #/verify/<image name> opens that X-ray in the first section.
 */
export function VerifyPage() {
  return (
    <div className="verify">
      <div className="verify-inner">
        <h1>Visual Verification</h1>
        <p className="verify-intro">Two checks that the 3D model really matches the X-rays.</p>

        <section className="verify-section" id="verify-overlays">
          <h2>The model on each X-ray</h2>
          <FitOverlays />
        </section>

        <section className="verify-section" id="verify-cameras">
          <h2>Where each X-ray was taken from</h2>
          <CameraViews />
        </section>
      </div>
    </div>
  )
}

export default VerifyPage
