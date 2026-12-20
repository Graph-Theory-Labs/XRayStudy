import { FitOverlays } from './FitOverlays'
import { CameraViews } from './CameraViews'

/**
 * Visual Verification: two ways to check the 3D model against the X-rays by eye.
 *
 * 1. The model on each X-ray (FitOverlays.tsx): the fitted model, simulated as an X-ray from
 *    each shot's solved camera, drawn over the real X-ray, before and after fitting.
 * 2. Where each X-ray was taken from (CameraViews.tsx): the X-rays at their solved viewing
 *    angles around the 3D foot.
 *
 * #/verify/<image name> opens that X-ray in the first section.
 */
export function VerifyPage() {
  return (
    <div className="verify">
      <div className="verify-inner">
        <h1>Visual Verification</h1>
        <p className="verify-intro">Two ways to check the 3D model against the X-rays by eye.</p>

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
