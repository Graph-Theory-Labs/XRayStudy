/** Contrast window from an X-ray's own 12-bit values: 0.5-99.5% of the usable pixels (label 0 is unusable). */
export function autoWindow(pixels: ArrayLike<number>, labels: ArrayLike<number>): [number, number] {
  const hist = new Uint32Array(4096)
  let n = 0
  for (let i = 0; i < pixels.length; i += 3) {
    if (labels[i] === 0) continue
    hist[pixels[i] & 4095]++
    n++
  }
  const pick = (q: number) => {
    let acc = 0
    for (let v = 0; v < 4096; v++) {
      acc += hist[v]
      if (acc >= q * n) return v
    }
    return 4095
  }
  return [pick(0.005), pick(0.995)]
}
