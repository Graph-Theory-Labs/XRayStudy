/**
 * A small greyscale PNG of one X-ray, for the films in the Visual Verification tab's
 * "Where each X-ray was taken from" view (src/verify/CameraViews.tsx).
 *
 * Made from the canonical 12-bit pixels and pixel labels the app already serves: box-averaged
 * down to `longSide` pixels, windowed as the Landmarks tab's auto contrast does (0.5-99.5% of
 * the usable pixels; MONOCHROME1, so low values are bone, shown white), unusable areas dimmed,
 * and flipped back if stage 1 mirrored it, so it shows the X-ray the way it was taken.
 */
import zlib from 'node:zlib'
import { fromArrayBuffer } from 'geotiff'

export async function xrayThumbnailPng(rawTiff: Buffer, labelsPng: Buffer, mirrored: boolean, longSide = 256): Promise<Buffer> {
  const ab = rawTiff.buffer.slice(rawTiff.byteOffset, rawTiff.byteOffset + rawTiff.byteLength) as ArrayBuffer
  const img = await (await fromArrayBuffer(ab)).getImage()
  const w = img.getWidth()
  const h = img.getHeight()
  const [band] = (await img.readRasters()) as unknown as ArrayLike<number>[]
  const labels = decodeGreyPng(labelsPng)
  if (labels.width !== w || labels.height !== h) throw new Error('labels and image differ in size')

  // Window: 0.5-99.5% of the usable pixels.
  const hist = new Uint32Array(4096)
  let n = 0
  for (let i = 0; i < w * h; i += 3) {
    if (labels.data[i] === 0) continue
    hist[band[i] & 4095]++
    n++
  }
  const pick = (q: number) => {
    let acc = 0
    for (let v = 0; v < 4096; v++) if ((acc += hist[v]) >= q * n) return v
    return 4095
  }
  const lo = pick(0.005)
  const hi = pick(0.995)
  const span = Math.max(1, hi - lo)

  // Box-average down.
  const k = Math.max(1, Math.ceil(Math.max(w, h) / longSide))
  const tw = Math.floor(w / k)
  const th = Math.floor(h / k)
  const out = new Uint8Array(tw * th)
  for (let ty = 0; ty < th; ty++) {
    for (let tx = 0; tx < tw; tx++) {
      let sum = 0
      let unusable = 0
      for (let y = ty * k; y < ty * k + k; y++) {
        for (let x = tx * k; x < tx * k + k; x++) {
          const i = y * w + x
          sum += band[i] & 4095
          if (labels.data[i] === 0) unusable++
        }
      }
      const v = sum / (k * k)
      let g = Math.round(Math.min(1, Math.max(0, (hi - v) / span)) * 255)
      if (unusable * 2 > k * k) g = g >> 2
      out[ty * tw + (mirrored ? tw - 1 - tx : tx)] = g
    }
  }
  return encodeGreyPng(out, tw, th)
}

// ----- minimal PNG, 8-bit greyscale only --------------------------------------------------

function decodeGreyPng(buf: Buffer): { width: number; height: number; data: Uint8Array } {
  if (buf.readUInt32BE(0) !== 0x89504e47) throw new Error('not a PNG')
  let pos = 8
  let width = 0
  let height = 0
  const idat: Buffer[] = []
  while (pos < buf.length) {
    const len = buf.readUInt32BE(pos)
    const type = buf.toString('ascii', pos + 4, pos + 8)
    const body = buf.subarray(pos + 8, pos + 8 + len)
    if (type === 'IHDR') {
      width = body.readUInt32BE(0)
      height = body.readUInt32BE(4)
      const [depth, colour, , , interlace] = body.subarray(8, 13)
      if (depth !== 8 || colour !== 0 || interlace !== 0) throw new Error('labels PNG is not 8-bit greyscale')
    } else if (type === 'IDAT') idat.push(body)
    else if (type === 'IEND') break
    pos += 12 + len
  }
  const raw = zlib.inflateSync(Buffer.concat(idat))
  const data = new Uint8Array(width * height)
  for (let y = 0; y < height; y++) {
    const f = raw[y * (width + 1)]
    const src = raw.subarray(y * (width + 1) + 1, (y + 1) * (width + 1))
    const row = data.subarray(y * width, (y + 1) * width)
    const up = y > 0 ? data.subarray((y - 1) * width, y * width) : new Uint8Array(width)
    for (let x = 0; x < width; x++) {
      const a = x > 0 ? row[x - 1] : 0
      const b = up[x]
      const c = x > 0 ? up[x - 1] : 0
      let p = 0
      if (f === 1) p = a
      else if (f === 2) p = b
      else if (f === 3) p = (a + b) >> 1
      else if (f === 4) {
        const pa = Math.abs(b - c)
        const pb = Math.abs(a - c)
        const pc = Math.abs(a + b - 2 * c)
        p = pa <= pb && pa <= pc ? a : pb <= pc ? b : c
      }
      row[x] = (src[x] + p) & 255
    }
  }
  return { width, height, data }
}

function encodeGreyPng(pixels: Uint8Array, width: number, height: number): Buffer {
  // Filter "Sub" on every row: neighbouring X-ray pixels are close, so the differences compress well.
  const raw = Buffer.alloc((width + 1) * height)
  for (let y = 0; y < height; y++) {
    raw[y * (width + 1)] = 1
    for (let x = 0; x < width; x++) {
      const v = pixels[y * width + x]
      raw[y * (width + 1) + 1 + x] = (v - (x > 0 ? pixels[y * width + x - 1] : 0)) & 255
    }
  }
  const chunk = (type: string, body: Buffer) => {
    const head = Buffer.alloc(8)
    head.writeUInt32BE(body.length, 0)
    head.write(type, 4, 'ascii')
    const crc = Buffer.alloc(4)
    crc.writeUInt32BE(zlib.crc32(Buffer.concat([head.subarray(4), body])) >>> 0, 0)
    return Buffer.concat([head, body, crc])
  }
  const ihdr = Buffer.alloc(13)
  ihdr.writeUInt32BE(width, 0)
  ihdr.writeUInt32BE(height, 4)
  ihdr.set([8, 0, 0, 0, 0], 8)
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk('IHDR', ihdr),
    chunk('IDAT', zlib.deflateSync(raw, { level: 9 })),
    chunk('IEND', Buffer.alloc(0)),
  ])
}
