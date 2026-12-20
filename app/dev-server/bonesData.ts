/**
 * Vite plugin serving the pipeline's local data to the app under /api.
 *
 * GET  /api/catalog              landmark catalog (catalog/landmarks.json)
 * GET  /api/images               image list from data/stage1/manifest.json
 * GET  /api/image/:name/raw      canonical 12-bit pixels (TIFF)
 * GET  /api/image/:name/labels   pixel labels (PNG): 0 unusable, 1 air, 2 anatomy, 3 marker
 * GET  /api/atlas/mean_foot.glb  mean right foot from the CT atlas (data/atlas)
 * GET  /api/atlas/summary        per-bone atlas statistics
 * GET  /api/atlas/template       CT-measured landmark template (catalog/foot_template_ct.json)
 * GET  /api/fit/<side>_foot.glb  personal model fitted to the X-rays (data/fit), side = right | left
 * GET  /api/fit/<side>.json      fit report; <side>_validation.json: leave-one-view-out check
 * GET  /api/fit/overlays/<name>_<before|after>.png
 *                                the stage 5 fit's bone-edge comparison for one X-ray (data/fit/overlays),
 *                                before and after fitting; name must be in the stage 1 manifest
 * GET  /api/annotations          data/stage2/annotations.json (empty document if none yet)
 *                                read-only: any other method gets 405, so the landmarks can't be changed
 * GET  /api/fracture-sites       where each fracture shows on the X-rays: a whitelisted subset of
 *                                data/findings/fractures.json (trimFractureFindings, src/lib/fractureSites.ts);
 *                                that file itself is never served
 * GET  /api/camera-views         each X-ray's solved viewing direction in the fitted model's frame: the
 *                                subset of data/stage3/geometry.json that src/verify/CameraViews.tsx draws
 *                                (trimCameraViews, src/verify/cameraViewsData.ts)
 * GET  /api/camera-views/<name>.png
 *                                a 256-pixel greyscale copy of one X-ray, as taken (not mirrored), for its
 *                                film in that view (dev-server/xrayThumbnail.ts); name must be in the manifest
 *
 * Only files named in the stage 1 manifest are served. Nothing leaves this machine.
 */
import fs from 'node:fs/promises'
import path from 'node:path'
import type { ServerResponse } from 'node:http'
import type { Connect, Plugin } from 'vite'
import { trimFractureFindings } from '../src/lib/fractureSites.ts'
import { trimCameraViews } from '../src/verify/cameraViewsData.ts'
import { xrayThumbnailPng } from './xrayThumbnail.ts'

interface ManifestImage {
  name: string
  id: string
  exam: { key: string; side: string; part: string }
  view: { code: string; label: string; shot_order_in_exam?: number }
  geometry: { rows: number; cols: number; imager_pixel_spacing_mm: number[] }
  canonical: { mirrored: boolean }
  outputs: { raw: string; labels: string }
}

const NAME_RE = /^[A-Za-z0-9._-]+$/

export function bonesData(opts: { projectRoot: string }): Plugin {
  const stage1 = path.join(opts.projectRoot, 'data', 'stage1')
  const stage2 = path.join(opts.projectRoot, 'data', 'stage2')
  const catalogPath = path.join(opts.projectRoot, 'catalog', 'landmarks.json')
  const annotationsPath = path.join(stage2, 'annotations.json')
  const atlasDir = path.join(opts.projectRoot, 'data', 'atlas')
  const ctTemplatePath = path.join(opts.projectRoot, 'catalog', 'foot_template_ct.json')
  const fitDir = path.join(opts.projectRoot, 'data', 'fit')
  const findingsPath = path.join(opts.projectRoot, 'data', 'findings', 'fractures.json')

  async function manifestImages(): Promise<ManifestImage[]> {
    const text = await fs.readFile(path.join(stage1, 'manifest.json'), 'utf8').catch(() => null)
    if (text === null) throw new HttpError(404, 'no X-rays yet: run bones-stage1 first (see the README)')
    return (JSON.parse(text) as { images: ManifestImage[] }).images
  }

  function send(res: ServerResponse, status: number, body: string | Buffer, type: string) {
    res.statusCode = status
    res.setHeader('Content-Type', type)
    res.setHeader('Cache-Control', 'no-store')
    res.end(body)
  }

  function sendJson(res: ServerResponse, status: number, value: unknown) {
    send(res, status, JSON.stringify(value), 'application/json')
  }

  const handler: Connect.NextHandleFunction = (req, res, next) => {
    const url = new URL(req.url ?? '/', 'http://localhost')
    const route = async () => {
      if (req.method === 'GET' && url.pathname === '/catalog') {
        return send(res, 200, await fs.readFile(catalogPath), 'application/json')
      }
      if (req.method === 'GET' && url.pathname === '/atlas/mean_foot.glb') {
        return send(res, 200, await fs.readFile(path.join(atlasDir, 'mean_foot.glb')), 'model/gltf-binary')
      }
      if (req.method === 'GET' && url.pathname === '/atlas/summary') {
        return send(res, 200, await fs.readFile(path.join(atlasDir, 'summary.json')), 'application/json')
      }
      if (req.method === 'GET' && url.pathname === '/atlas/template') {
        return send(res, 200, await fs.readFile(ctTemplatePath), 'application/json')
      }
      const fitted = url.pathname.match(/^\/fit\/(right|left)(_foot\.glb|\.json|_fractures\.json|_validation_(?:full|conservative)\.json)$/)
      if (req.method === 'GET' && fitted) {
        const [, side, kind] = fitted
        const file = path.join(fitDir, `${side}${kind}`)
        const body = await fs.readFile(file).catch(() => null)
        if (!body) throw new HttpError(404, 'not fitted yet')
        return send(res, 200, body, kind.endsWith('.glb') ? 'model/gltf-binary' : 'application/json')
      }
      const overlay = url.pathname.match(/^\/fit\/overlays\/([^/]+)_(before|after)\.png$/)
      if (req.method === 'GET' && overlay) {
        const [, name, when] = overlay
        if (!NAME_RE.test(name)) throw new HttpError(400, 'bad image name')
        if (!(await manifestImages()).some((m) => m.name === name)) throw new HttpError(404, 'unknown image')
        const body = await fs.readFile(path.join(fitDir, 'overlays', `${name}_${when}.png`)).catch(() => null)
        if (!body) throw new HttpError(404, 'no overlay for this image yet')
        return send(res, 200, body, 'image/png')
      }
      if (req.method === 'GET' && url.pathname === '/fracture-sites') {
        const findings = await fs.readFile(findingsPath, 'utf8').catch(() => null)
        if (findings === null) throw new HttpError(404, 'no fracture findings yet')
        const fitDocs = []
        for (const side of ['right', 'left']) {
          const fit = await fs.readFile(path.join(fitDir, `${side}_fractures.json`), 'utf8').catch(() => null)
          if (fit !== null) fitDocs.push(JSON.parse(fit) as unknown)
        }
        return sendJson(res, 200, trimFractureFindings(JSON.parse(findings), fitDocs))
      }
      if (req.method === 'GET' && url.pathname === '/camera-views') {
        const geometry = await fs.readFile(path.join(opts.projectRoot, 'data', 'stage3', 'geometry.json'), 'utf8').catch(() => null)
        if (geometry === null) throw new HttpError(404, 'no stage 3 geometry yet')
        // stage 3 was solved with this template (not the CT one); its ankle centre is the foot's pivot
        const template = JSON.parse(await fs.readFile(path.join(opts.projectRoot, 'catalog', 'foot_template.json'), 'utf8')) as { ankle_center: number[] }
        const aspects = Object.fromEntries((await manifestImages()).map((m) => [m.name, m.geometry.cols / m.geometry.rows]))
        return sendJson(res, 200, trimCameraViews(JSON.parse(geometry), template.ankle_center, aspects))
      }
      const thumb = url.pathname.match(/^\/camera-views\/([^/]+)\.png$/)
      if (req.method === 'GET' && thumb) {
        const name = thumb[1]
        if (!NAME_RE.test(name)) throw new HttpError(400, 'bad image name')
        const rec = (await manifestImages()).find((m) => m.name === name)
        if (!rec) throw new HttpError(404, 'unknown image')
        const [raw, labels] = await Promise.all([rec.outputs.raw, rec.outputs.labels].map((rel) => {
          const file = path.resolve(stage1, rel)
          if (!file.startsWith(stage1 + path.sep)) throw new HttpError(400, 'bad path')
          return fs.readFile(file)
        }))
        return send(res, 200, await xrayThumbnailPng(raw, labels, rec.canonical.mirrored), 'image/png')
      }
      if (req.method === 'GET' && url.pathname === '/images') {
        const images = (await manifestImages()).map((m) => ({
          name: m.name,
          id: m.id,
          examKey: m.exam.key,
          side: m.exam.side,
          part: m.exam.part,
          view: m.view.code,
          viewKey: `${m.exam.part}-${m.view.code}`,
          label: m.view.label,
          width: m.geometry.cols,
          height: m.geometry.rows,
          spacingMm: m.geometry.imager_pixel_spacing_mm[0],
          mirrored: m.canonical.mirrored,
        }))
        return sendJson(res, 200, images)
      }
      const img = url.pathname.match(/^\/image\/([^/]+)\/(raw|labels)$/)
      if (req.method === 'GET' && img) {
        const [, name, kind] = img
        if (!NAME_RE.test(name)) throw new HttpError(400, 'bad image name')
        const rec = (await manifestImages()).find((m) => m.name === name)
        if (!rec) throw new HttpError(404, 'unknown image')
        const rel = kind === 'raw' ? rec.outputs.raw : rec.outputs.labels
        const file = path.resolve(stage1, rel)
        if (!file.startsWith(stage1 + path.sep)) throw new HttpError(400, 'bad path')
        return send(res, 200, await fs.readFile(file), kind === 'raw' ? 'image/tiff' : 'image/png')
      }
      if (url.pathname === '/annotations') {
        if (req.method === 'GET') {
          try {
            return send(res, 200, await fs.readFile(annotationsPath), 'application/json')
          } catch {
            return sendJson(res, 200, emptyAnnotations())
          }
        }
        // Landmarking is finished; the marks are kept as a fixed record.
        res.setHeader('Allow', 'GET')
        return sendJson(res, 405, { error: 'read-only: the stage 2 landmarks are a finished record and cannot be changed' })
      }
      next()
    }
    route().catch((err: unknown) => {
      const status = err instanceof HttpError ? err.status : 500
      sendJson(res, status, { error: err instanceof Error ? err.message : String(err) })
    })
  }

  return {
    name: 'bones-data',
    configureServer(server) {
      server.middlewares.use('/api', handler)
    },
    configurePreviewServer(server) {
      server.middlewares.use('/api', handler)
    },
  }
}

class HttpError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message)
  }
}

function emptyAnnotations() {
  return { version: 1, catalogVersion: 1, updated: null, images: {} }
}
