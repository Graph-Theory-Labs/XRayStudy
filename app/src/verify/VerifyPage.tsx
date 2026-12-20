import { FitOverlays } from './FitOverlays'
import { CameraViews } from './CameraViews'

/** Two ways to check the 3D model against the X-rays. #/verify/<image name> opens that X-ray in both. */
export default function VerifyPage() {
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
