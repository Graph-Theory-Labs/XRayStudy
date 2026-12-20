import type { ImageInfo } from './types'

export const VIEW_NAMES: Record<string, string> = { ap: 'Front (AP)', oblique: 'Angled (oblique)', lateral: 'Side (lateral)' }
export const VIEW_WORDS: Record<string, string> = { ap: 'front', oblique: 'angled', lateral: 'side' }

export const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1)

/** Such as "Left foot · Front (AP)". */
export const shortName = (im: ImageInfo) => `${cap(im.side)} ${im.part} · ${VIEW_NAMES[im.view]}`

/** Such as "Foot, front", from an image name. Other names are returned unchanged. */
export function viewLabel(name: string): string {
  const m = name.match(/^(left|right)-(foot|ankle)-\d-(ap|oblique|lateral)/)
  return m ? `${cap(m[2])}, ${VIEW_WORDS[m[3]]}` : name
}

/** The X-ray named by #/verify/<image name>, if any. */
export function imageFromHash(): string | null {
  const m = window.location.hash.match(/^#\/verify\/([^/]+)$/)
  if (!m) return null
  try {
    return decodeURIComponent(m[1])
  } catch {
    return null
  }
}
