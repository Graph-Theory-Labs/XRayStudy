#!/usr/bin/env node
/**
 * Writes the data the app fetches as plain files, so the static build (npm run build:static) can be
 * served by any web server with no code behind it. Each route the dev server answers at
 * /api/<route> becomes <out>/data/<dataFile(route)>: catalog -> data/catalog.json,
 * image/<name>/raw -> data/image/<name>/raw.tif. apiUrl in src/lib/api.ts fetches the same
 * names, through the same dataFile().
 *
 * Only what the client fetches is written. The atlas mean foot and the CT template are served
 * in dev but aren't fetched by the app, so they stay out.
 *
 * The bytes come from the dev plugin's own handler (dev-server/bonesData.ts, loaded through
 * vite.config.ts and called once per route with a GET). So this copies no route logic, and
 * the files are exactly what the dev server sends. Each file's extension is checked against
 * the content type the plugin sends, so a host that types files by extension serves them
 * correctly.
 *
 * Local only: this uploads nothing. The result holds the X-rays themselves, so whoever can open it can
 * download them.
 *
 *   node scripts/export-static.mjs --out dist
 */
import fs from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'
import { loadConfigFromFile } from 'vite'
import { dataFile } from '../src/lib/dataFiles.ts'

const appDir = path.dirname(path.dirname(fileURLToPath(import.meta.url)))

const { values } = parseArgs({ options: { out: { type: 'string' } } })
if (!values.out) {
  console.error('usage: export-static.mjs --out <the static build, e.g. dist>')
  process.exit(2)
}
const dataDir = path.join(path.resolve(values.out), 'data')

// --- the plugin's handler, as the dev server mounts it at /api ---------------------------
const loaded = await loadConfigFromFile({ command: 'serve', mode: 'development' }, path.join(appDir, 'vite.config.ts'), appDir)
if (!loaded) throw new Error('could not load vite.config.ts')
const plugin = loaded.config.plugins?.flat(Infinity).find((p) => p && p.name === 'bones-data')
if (!plugin) throw new Error('vite.config.ts has no bones-data plugin')
const hook = typeof plugin.configurePreviewServer === 'function' ? plugin.configurePreviewServer : plugin.configurePreviewServer?.handler
let handler
hook.call({}, { middlewares: { use: (mount, fn) => mount === '/api' && (handler = fn) } })
if (!handler) throw new Error('the bones-data plugin mounted nothing at /api')

/** GET /api/<route> through the plugin. Resolves with status, content type and body. */
function get(route) {
  return new Promise((resolve, reject) => {
    const headers = {}
    const res = {
      statusCode: 200,
      setHeader: (k, v) => (headers[k.toLowerCase()] = v),
      end(body) {
        resolve({ status: this.statusCode, type: headers['content-type'], body: Buffer.from(body ?? '') })
      },
    }
    try {
      handler({ method: 'GET', url: `/${route}`, headers: {} }, res, () => resolve({ status: 404, body: Buffer.alloc(0) }))
    } catch (err) {
      reject(err)
    }
  })
}

// --- what the client fetches (apiUrl call sites in src/) ----------------------------------
// fracture-sites is the trimmed subset of data/findings/fractures.json (src/lib/fractureSites.ts);
// the findings file itself has no route and is never written here.
const routes = ['catalog', 'images', 'annotations', 'atlas/summary', 'fracture-sites']
const images = JSON.parse((await get('images')).body.toString('utf8'))
for (const { name } of images) routes.push(`image/${encodeURIComponent(name)}/raw`, `image/${encodeURIComponent(name)}/labels`)
// Visual Verification: the fit's bone-edge comparison for each X-ray, before and after (~40 KB each).
for (const { name } of images) {
  for (const when of ['before', 'after']) routes.push(`fit/overlays/${encodeURIComponent(name)}_${when}.png`)
}
// Visual Verification, where each X-ray was taken from: the solved viewing directions (the trimmed
// subset of data/stage3/geometry.json, src/verify/cameraViewsData.ts) and a small copy of each X-ray.
routes.push('camera-views')
for (const { name } of images) routes.push(`camera-views/${encodeURIComponent(name)}.png`)
for (const side of ['right', 'left']) {
  for (const kind of ['_foot.glb', '.json', '_fractures.json', '_validation_full.json', '_validation_conservative.json']) {
    routes.push(`fit/${side}${kind}`)
  }
}

const TYPE_BY_EXTENSION = { '.json': 'application/json', '.tif': 'image/tiff', '.png': 'image/png', '.glb': 'model/gltf-binary' }

// --- write them ----------------------------------------------------------------------------
await fs.rm(dataDir, { recursive: true, force: true })
let bytes = 0
let files = 0
const missing = []
for (const route of routes) {
  const r = await get(route)
  if (r.status === 404) {
    // a side not fitted yet: the app shows that state itself, as it does in dev
    missing.push(route)
    continue
  }
  if (r.status !== 200) throw new Error(`/api/${route}: ${r.status} ${r.body.toString('utf8').slice(0, 200)}`)
  const name = dataFile(route)
  const want = TYPE_BY_EXTENSION[path.extname(name)]
  if (!want || !r.type?.startsWith(want)) throw new Error(`/api/${route} is ${r.type}, but ${name} would be served as ${want}`)
  const file = path.join(dataDir, ...name.split('/'))
  if (!file.startsWith(dataDir + path.sep)) throw new Error(`refusing to write outside ${dataDir}: ${route}`)
  await fs.mkdir(path.dirname(file), { recursive: true })
  await fs.writeFile(file, r.body)
  bytes += r.body.length
  files++
}

console.log(`Exported ${files} data files (${(bytes / 1e6).toFixed(1)} MB) to ${dataDir}`)
if (missing.length) console.log(`Not available, so left out: ${missing.join(', ')}`)
