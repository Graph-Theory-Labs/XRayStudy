import { useEffect, useState } from 'react'

/**
 * Phone-sized screens: narrow, or a short touch screen (a phone on its side).
 * Keep in step with the `@media` blocks in styles.css.
 */
export const COMPACT_QUERY = '(max-width: 760px), (max-height: 520px) and (pointer: coarse)'

/** Whether a media query matches, kept up to date as the window or orientation changes. */
export function useMediaQuery(query: string): boolean {
  const [matches, setMatches] = useState(() => window.matchMedia(query).matches)
  useEffect(() => {
    const mq = window.matchMedia(query)
    const onChange = () => setMatches(mq.matches)
    onChange()
    mq.addEventListener('change', onChange)
    return () => mq.removeEventListener('change', onChange)
  }, [query])
  return matches
}

export const useCompact = () => useMediaQuery(COMPACT_QUERY)
