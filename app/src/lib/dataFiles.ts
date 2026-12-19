/**
 * The file that holds a data route in the static build (npm run build:static). The dev server
 * answers /api/<route>. The static build serves each route as a plain file under
 * <base>data/, so it needs a real extension:
 *
 *   catalog            -> catalog.json
 *   atlas/summary      -> atlas/summary.json
 *   image/<name>/raw   -> image/<name>/raw.tif
 *   image/<name>/labels -> image/<name>/labels.png
 *   fit/left_foot.glb  -> fit/left_foot.glb   (already has one)
 *
 * Shared by apiUrl (api.ts) and scripts/export-static.mjs, so the app and the export can't
 * disagree. Plain TypeScript with no imports, so Node can load it as-is.
 */
export function dataFile(route: string): string {
  if (route.endsWith('/raw')) return `${route}.tif`
  if (route.endsWith('/labels')) return `${route}.png`
  const last = route.slice(route.lastIndexOf('/') + 1)
  return last.includes('.') ? route : `${route}.json`
}
