/**
 * Serves the pipeline's files in catalog/ and data/ to the app under /api, in development and for
 * the static export. Image names are checked against the stage 1 manifest, and the fracture
 * findings are trimmed first (src/lib/fractureSites.ts).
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
  exam: { key: string; side: string; part: string }
  view: { code: string }
  geometry: { rows: number; cols: number; imager_pixel_spacing_mm: number[] }
  canonical: { mirrored: boolean }
  outputs: { raw: string; labels: string }
}

const NAME_RE = /^[A-Za-z0-9._-]+$/

export function dataHandler(projectRoot: string): Connect.NextHandleFunction {
  const catalogDir = path.join(projectRoot, 'catalog')
  const dataDir = path.join(projectRoot, 'data')
  const stage1 = path.join(dataDir, 'stage1')
  const fitDir = path.join(dataDir, 'fit')

  /** A file's text, or null if it isn't there yet. */
  const readText = (file: string) => fs.readFile(file, 'utf8').catch(() => null)

  async function manifestImages(): Promise<ManifestImage[]> {
    const text = await readText(path.join(stage1, 'manifest.json'))
    if (text === null) throw new HttpError(404, 'no X-rays yet: run bones-stage1 first (see the README)')
    return (JSON.parse(text) as { images: ManifestImage[] }).images
  }

  async function manifestImage(name: string): Promise<ManifestImage> {
    if (!NAME_RE.test(name)) throw new HttpError(400, 'bad image name')
    const image = (await manifestImages()).find((m) => m.name === name)
    if (!image) throw new HttpError(404, 'unknown image')
    return image
  }

  /** A file the manifest names, which must be inside data/stage1. */
  async function readStage1(rel: string): Promise<Buffer> {
    const file = path.resolve(stage1, rel)
    if (!file.startsWith(stage1 + path.sep)) throw new HttpError(400, 'bad path')
    return fs.readFile(file)
  }

  return (req, res, next) => {
    if (req.method !== 'GET') return next()
    const { pathname } = new URL(req.url ?? '/', 'http://localhost')

    const route = async () => {
      if (pathname === '/catalog') {
        return send(res, 200, await fs.readFile(path.join(catalogDir, 'landmarks.json')), 'application/json')
      }
      if (pathname === '/images') {
        const images = (await manifestImages()).map((m) => ({
          name: m.name,
          examKey: m.exam.key,
          side: m.exam.side,
          part: m.exam.part,
          view: m.view.code,
          viewKey: `${m.exam.part}-${m.view.code}`,
          width: m.geometry.cols,
          height: m.geometry.rows,
          spacingMm: m.geometry.imager_pixel_spacing_mm[0],
          mirrored: m.canonical.mirrored,
        }))
        return sendJson(res, 200, images)
      }
      // The 12-bit pixels (TIFF), or the pixel labels (PNG): 0 unusable, 1 air, 2 anatomy, 3 side marker.
      const image = pathname.match(/^\/image\/([^/]+)\/(raw|labels)$/)
      if (image) {
        const raw = image[2] === 'raw'
        const { outputs } = await manifestImage(image[1])
        return send(res, 200, await readStage1(raw ? outputs.raw : outputs.labels), raw ? 'image/tiff' : 'image/png')
      }
      if (pathname === '/annotations') {
        const marks = await readText(path.join(dataDir, 'stage2', 'annotations.json'))
        return send(res, 200, marks ?? '{"images":{}}', 'application/json')
      }
      if (pathname === '/fracture-sites') {
        const findings = await readText(path.join(dataDir, 'findings', 'fractures.json'))
        if (findings === null) throw new HttpError(404, 'no fracture findings yet')
        const fitDocs: unknown[] = []
        for (const side of ['right', 'left']) {
          const fit = await readText(path.join(fitDir, `${side}_fractures.json`))
          if (fit !== null) fitDocs.push(JSON.parse(fit))
        }
        return sendJson(res, 200, trimFractureFindings(JSON.parse(findings), fitDocs))
      }
      const fitted = pathname.match(/^\/fit\/((?:right|left)(?:_foot\.glb|\.json|_fractures\.json|_validation_(?:full|conservative)\.json))$/)
      if (fitted) {
        const body = await fs.readFile(path.join(fitDir, fitted[1])).catch(() => null)
        if (!body) throw new HttpError(404, 'not fitted yet')
        return send(res, 200, body, fitted[1].endsWith('.glb') ? 'model/gltf-binary' : 'application/json')
      }
      const overlay = pathname.match(/^\/fit\/overlays\/([^/]+)_(before|after)\.png$/)
      if (overlay) {
        const { name } = await manifestImage(overlay[1])
        const body = await fs.readFile(path.join(fitDir, 'overlays', `${name}_${overlay[2]}.png`)).catch(() => null)
        if (!body) throw new HttpError(404, 'no overlay for this image yet')
        return send(res, 200, body, 'image/png')
      }
      if (pathname === '/camera-views') {
        const geometry = await readText(path.join(dataDir, 'stage3', 'geometry.json'))
        if (geometry === null) throw new HttpError(404, 'no stage 3 geometry yet')
        // Stage 3 is solved with this template, not the CT one. Its ankle center is the foot's pivot.
        const template = JSON.parse(await fs.readFile(path.join(catalogDir, 'foot_template.json'), 'utf8')) as { ankle_center: number[] }
        const aspects = Object.fromEntries((await manifestImages()).map((m) => [m.name, m.geometry.cols / m.geometry.rows]))
        return sendJson(res, 200, trimCameraViews(JSON.parse(geometry), template.ankle_center, aspects))
      }
      const thumb = pathname.match(/^\/camera-views\/([^/]+)\.png$/)
      if (thumb) {
        const { outputs, canonical } = await manifestImage(thumb[1])
        const [raw, labels] = await Promise.all([readStage1(outputs.raw), readStage1(outputs.labels)])
        return send(res, 200, await xrayThumbnailPng(raw, labels, canonical.mirrored), 'image/png')
      }
      next()
    }
    route().catch((err: unknown) => {
      const status = err instanceof HttpError ? err.status : 500
      sendJson(res, status, { error: err instanceof Error ? err.message : String(err) })
    })
  }
}

export function bonesData(projectRoot: string): Plugin {
  const handler = dataHandler(projectRoot)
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

function send(res: ServerResponse, status: number, body: string | Buffer, type: string) {
  res.statusCode = status
  res.setHeader('Content-Type', type)
  res.setHeader('Cache-Control', 'no-store')
  res.end(body)
}

const sendJson = (res: ServerResponse, status: number, value: unknown) => send(res, status, JSON.stringify(value), 'application/json')

class HttpError extends Error {
  readonly status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}
