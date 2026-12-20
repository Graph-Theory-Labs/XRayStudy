import { fromArrayBuffer } from 'geotiff'
import { dataFile } from './dataFiles'
import type { FractureSites } from './fractureSites'
import type { AnnotationsDoc, Catalog, ImageInfo, RawImage } from './types'

/**
 * The address of a data `route` (no leading slash), such as 'catalog' or 'fit/left_foot.glb'.
 *
 * - On the dev server it is /api/<route>, answered by dev-server/bonesData.ts.
 * - In the static build (npm run build:static) it is a plain file under <base>data/, written by
 *   scripts/export-static.mjs and named by dataFile().
 */
export const apiUrl = (route: string): string =>
  import.meta.env.MODE === 'static' ? `${import.meta.env.BASE_URL}data/${dataFile(route)}` : `/api/${route}`

async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(url)
  if (!res.ok) throw new Error(`${url}: ${res.status} ${await res.text()}`)
  return (await res.json()) as T
}

export const fetchCatalog = () => getJson<Catalog>(apiUrl('catalog'))
export const fetchImages = () => getJson<ImageInfo[]>(apiUrl('images'))
/** Stage 2 landmarks. Read-only: the server refuses writes. */
export const fetchAnnotations = () => getJson<AnnotationsDoc>(apiUrl('annotations'))
/** Where each fracture shows on the X-rays (the trimmed subset in src/lib/fractureSites.ts). */
export const fetchFractureSites = () => getJson<FractureSites>(apiUrl('fracture-sites'))

const cache = new Map<string, Promise<RawImage>>()
// Each decoded X-ray takes ~15-20 MB. Phones keep only the last few so iOS Safari doesn't run out of
// memory and reload the tab; computers keep all 12.
const CACHE_LIMIT = window.matchMedia('(pointer: coarse)').matches ? 3 : Infinity

/** Load an image's canonical pixels and pixel labels; cached per session (most recent few on phones). */
export function loadImage(name: string): Promise<RawImage> {
  let p = cache.get(name)
  if (p) {
    // Mark as most recently used.
    cache.delete(name)
    cache.set(name, p)
  } else {
    p = (async () => {
      const [tiffBuf, labelBlob] = await Promise.all([
        fetch(apiUrl(`image/${encodeURIComponent(name)}/raw`)).then((r) => {
          if (!r.ok) throw new Error(`raw ${name}: ${r.status}`)
          return r.arrayBuffer()
        }),
        fetch(apiUrl(`image/${encodeURIComponent(name)}/labels`)).then((r) => {
          if (!r.ok) throw new Error(`labels ${name}: ${r.status}`)
          return r.blob()
        }),
      ])
      const tiff = await fromArrayBuffer(tiffBuf)
      const img = await tiff.getImage()
      const width = img.getWidth()
      const height = img.getHeight()
      const [band] = (await img.readRasters()) as unknown as Uint16Array[]
      const pixels = band instanceof Uint16Array ? band : Uint16Array.from(band as ArrayLike<number>)

      // Labels are small integers; keep the browser from colour-managing them.
      const bitmap = await createImageBitmap(labelBlob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' })
      const canvas = new OffscreenCanvas(bitmap.width, bitmap.height)
      const ctx = canvas.getContext('2d')
      if (!ctx) throw new Error('2D canvas unavailable')
      ctx.drawImage(bitmap, 0, 0)
      const rgba = ctx.getImageData(0, 0, bitmap.width, bitmap.height).data
      const labels = new Uint8Array(bitmap.width * bitmap.height)
      for (let i = 0; i < labels.length; i++) labels[i] = rgba[i * 4]
      // Free the scratch canvas now rather than at the next garbage collection.
      bitmap.close()
      canvas.width = 0
      canvas.height = 0
      return { width, height, pixels, labels }
    })()
    p.catch(() => cache.delete(name))
    cache.set(name, p)
    while (cache.size > CACHE_LIMIT) cache.delete(cache.keys().next().value!)
  }
  return p
}
