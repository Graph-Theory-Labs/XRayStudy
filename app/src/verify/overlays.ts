import { apiUrl } from '../lib/api'
import type { ImageInfo } from '../lib/types'

/**
 * The stage 5 fit's overlay images (data/fit/overlays/<name>_<before|after>.png), turned into a layer
 * that can be drawn straight onto the X-ray.
 *
 * What the PNGs hold (overlay_png in src/bones/fit/fit.py): three panels side by side, each the fit's
 * own picture of the X-ray at 2 mm pixels, enlarged 2x:
 *   1. the real X-ray, high-pass filtered so bone edges stand out;
 *   2. the model, simulated as an X-ray from this shot's solved camera, filtered the same way;
 *   3. both together (red real, green simulated), dimmed to 30% outside the area the fit compares.
 * "before" is the average CT-atlas foot placed by the landmarks; "after" is the fitted model.
 *
 * Pixel frame: the canonical stage 1 frame, the same as the X-ray the app shows (left feet mirrored
 * to look like right feet). The fit averages k x k blocks of X-ray pixels from the top-left corner,
 * k = round(2 mm / pixel spacing), dropping any partial block at the right and bottom edges. So fit
 * pixel (i, j) covers X-ray pixels [j*k, (j+1)*k) x [i*k, (i+1)*k).
 *
 * The layer keeps panel 2's bright side (the simulated bones) as green with matching opacity, fainter
 * outside the compared area (found from panel 3's dimming), and leaves everything else clear.
 */

/** The fit's pixel size (load_side(side, 2.0) in src/bones/fit/cli.py). */
const FIT_PIXEL_MM = 2.0
/** The model's colour: the green the fit uses for simulated edges. */
export const MODEL_GREEN = 'rgb(64, 240, 140)'
const GREEN: [number, number, number] = [64, 240, 140]
/** Opacity of the model inside, and outside, the area the fit compares. */
const IN_ROI = 0.9
const OUT_ROI = 0.35

export type FitStage = 'before' | 'after'

export interface OverlayLayer {
  /** The model at the fit's resolution: draw it scaled by `k` onto the X-ray's top-left corner. */
  canvas: HTMLCanvasElement
  /** X-ray pixels per fit pixel. */
  k: number
}

const cache = new Map<string, Promise<OverlayLayer>>()

/** The model layer for one X-ray and stage; cached for the session (each is ~100 KB). */
export function loadOverlay(info: ImageInfo, stage: FitStage): Promise<OverlayLayer> {
  const key = `${info.name}_${stage}`
  let p = cache.get(key)
  if (!p) {
    p = build(info, stage)
    p.catch(() => cache.delete(key))
    cache.set(key, p)
  }
  return p
}

async function build(info: ImageInfo, stage: FitStage): Promise<OverlayLayer> {
  const url = apiUrl(`fit/overlays/${encodeURIComponent(info.name)}_${stage}.png`)
  const res = await fetch(url)
  if (!res.ok) throw new Error(`${stage} overlay for ${info.name}: ${res.status}`)
  const bitmap = await createImageBitmap(await res.blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' })
  const { width: pw, height: ph } = bitmap

  // Three panels, each enlarged 2x: the fit's image is pw/6 x ph/2.
  const wf = pw / 6
  const hf = ph / 2
  const k = Math.max(1, Math.round(FIT_PIXEL_MM / info.spacingMm))
  if (wf !== Math.floor(info.width / k) || hf !== Math.floor(info.height / k)) {
    bitmap.close()
    throw new Error(`the ${stage} overlay (${pw}x${ph}) doesn't match this X-ray (${info.width}x${info.height})`)
  }

  const scratch = document.createElement('canvas')
  scratch.width = pw
  scratch.height = ph
  const sctx = scratch.getContext('2d', { willReadFrequently: true })
  if (!sctx) throw new Error('2D canvas unavailable')
  sctx.drawImage(bitmap, 0, 0)
  bitmap.close()
  const src = sctx.getImageData(0, 0, pw, ph).data
  scratch.width = 0
  scratch.height = 0

  // One sample per fit pixel: the top-left of its 2x2 block in each panel.
  const n = wf * hf
  const real = new Uint8Array(n)
  const model = new Uint8Array(n)
  const bothR = new Uint8Array(n)
  const bothG = new Uint8Array(n)
  const hist = new Uint32Array(256)
  for (let i = 0; i < hf; i++) {
    const row = 2 * i * pw
    for (let j = 0; j < wf; j++) {
      const q = i * wf + j
      real[q] = src[(row + 2 * j) * 4]
      model[q] = src[(row + 2 * (wf + j)) * 4]
      const b = (row + 2 * (2 * wf + j)) * 4
      bothR[q] = src[b]
      bothG[q] = src[b + 1]
      hist[model[q]]++
    }
  }

  // Panel 2 is mostly flat background (no bone): its commonest value is "no edge".
  let bg = 0
  for (let v = 1; v < 256; v++) if (hist[v] > hist[bg]) bg = v

  const out = document.createElement('canvas')
  out.width = wf
  out.height = hf
  const octx = out.getContext('2d')
  if (!octx) throw new Error('2D canvas unavailable')
  const img = octx.createImageData(wf, hf)
  const d = img.data
  for (let q = 0; q < n; q++) {
    const t = (model[q] - bg) / (255 - bg)
    if (t <= 0) continue
    // Panel 3 copies panels 1 and 2 inside the compared area and dims them to 30% outside it.
    const inRoi =
      model[q] >= 10 ? Math.abs(bothG[q] - model[q]) <= 1 : real[q] >= 10 ? Math.abs(bothR[q] - real[q]) <= 1 : true
    d[q * 4] = GREEN[0]
    d[q * 4 + 1] = GREEN[1]
    d[q * 4 + 2] = GREEN[2]
    d[q * 4 + 3] = Math.round(255 * Math.min(1, t) ** 0.8 * (inRoi ? IN_ROI : OUT_ROI))
  }
  octx.putImageData(img, 0, 0)
  return { canvas: out, k }
}
