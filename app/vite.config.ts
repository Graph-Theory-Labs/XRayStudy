import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { bonesData } from './dev-server/bonesData.ts'

const projectRoot = fileURLToPath(new URL('..', import.meta.url))

export default defineConfig(({ mode }) => ({
  // Relative addresses, so the static build works from any folder of a site.
  base: mode === 'static' ? './' : '/',
  plugins: [react(), bonesData(projectRoot)],
  // Localhost only: X-rays are personal health information.
  server: { host: '127.0.0.1', port: 5202, strictPort: true },
  preview: { host: '127.0.0.1', port: 4173 },
}))
