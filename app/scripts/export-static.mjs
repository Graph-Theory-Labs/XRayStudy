#!/usr/bin/env node
/**
 * Writes the data the app fetches as plain files, for the static build (npm run build:static).
 * Each dev-server route /api/<route> becomes <out>/data/<dataFile(route)>, with the same bytes.
 * The result holds the X-rays themselves, so whoever can open it can download them.
 *
 * --project names another folder to read catalog/ and data/ from, instead of this repository.
 */
import fs from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'
import { dataHandler } from '../dev-server/bonesData.ts'
import { dataFile } from '../src/lib/dataFiles.ts'

const { values } = parseArgs({ options: { out: { type: 'string' }, project: { type: 'string' } } })
if (!values.out) {
  console.error('usage: export-static.mjs --out <the static build, e.g. dist> [--project <folder>]')
  process.exit(2)
}
const dataDir = path.join(path.resolve(values.out), 'data')
const handler = dataHandler(path.resolve(values.project ?? fileURLToPath(new URL('../..', import.meta.url))))

/** GET /api/<route> from the dev server's handler: status, content type and body. */
function get(route) {
  return new Promise((resolve) => {
    const headers = {}
    const res = {
      statusCode: 200,
      setHeader: (k, v) => (headers[k.toLowerCase()] = v),
      end(body) {
        resolve({ status: this.statusCode, type: headers['content-type'], body: Buffer.from(body) })
      },
    }
    handler({ method: 'GET', url: `/${route}` }, res, () => resolve({ status: 404 }))
  })
}

// What the app fetches.
const routes = ['catalog', 'images', 'annotations', 'fracture-sites', 'camera-views']
const manifest = await get('images')
if (manifest.status !== 200) throw new Error(manifest.body.toString('utf8'))
for (const { name } of JSON.parse(manifest.body.toString('utf8'))) {
  routes.push(`image/${name}/raw`, `image/${name}/labels`)
  routes.push(`fit/overlays/${name}_before.png`, `fit/overlays/${name}_after.png`, `camera-views/${name}.png`)
}
for (const side of ['right', 'left']) {
  for (const kind of ['_foot.glb', '.json', '_fractures.json', '_validation_full.json', '_validation_conservative.json']) {
    routes.push(`fit/${side}${kind}`)
  }
}

// A host sets the content type from the extension, so each extension must match the type the dev server sends.
const TYPE_BY_EXTENSION = { '.json': 'application/json', '.tif': 'image/tiff', '.png': 'image/png', '.glb': 'model/gltf-binary' }

await fs.rm(dataDir, { recursive: true, force: true })
let bytes = 0
let files = 0
const missing = []
for (const route of routes) {
  const r = await get(route)
  if (r.status === 404) {
    missing.push(route) // not made yet; the app says so itself
    continue
  }
  if (r.status !== 200) throw new Error(`/api/${route}: ${r.status} ${r.body.toString('utf8').slice(0, 200)}`)
  const name = dataFile(route)
  const want = TYPE_BY_EXTENSION[path.extname(name)]
  if (r.type !== want) throw new Error(`/api/${route} is ${r.type}, but ${name} would be served as ${want}`)
  const file = path.join(dataDir, name)
  await fs.mkdir(path.dirname(file), { recursive: true })
  await fs.writeFile(file, r.body)
  bytes += r.body.length
  files++
}

console.log(`Exported ${files} data files (${(bytes / 1e6).toFixed(1)} MB) to ${dataDir}`)
if (missing.length) console.log(`Not available, so left out: ${missing.join(', ')}`)
