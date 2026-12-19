import type { Confidence, ImageMarks } from '../lib/types'

export type MarkStatus = { state: 'placed'; confidence: Confidence } | { state: 'hidden' } | { state: 'missing' }

export function statusOf(marks: ImageMarks | undefined, id: string): MarkStatus {
  if (!marks) return { state: 'missing' }
  const p = marks.points[id] ?? marks.lines[id]
  if (p) return { state: 'placed', confidence: p.confidence }
  if (marks.notVisible.includes(id)) return { state: 'hidden' }
  return { state: 'missing' }
}
