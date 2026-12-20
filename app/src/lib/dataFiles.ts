/**
 * The file that holds a data route in the static build, where each route needs a real extension:
 * catalog -> catalog.json, image/<name>/raw -> image/<name>/raw.tif, fit/left_foot.glb unchanged.
 * Used by apiUrl (api.ts) and scripts/export-static.mjs.
 */
export function dataFile(route: string): string {
  if (route.endsWith('/raw')) return `${route}.tif`
  if (route.endsWith('/labels')) return `${route}.png`
  const last = route.slice(route.lastIndexOf('/') + 1)
  return last.includes('.') ? route : `${route}.json`
}
