export interface Lut {
  name: string
  /** 256 colors as the uint32 that a little-endian ImageData holds: alpha, blue, green, red from the high byte. */
  packed: Uint32Array
  css: string[]
}

export function parseLut(name: string, base64: string): Lut {
  const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0))
  const packed = new Uint32Array(256)
  const css: string[] = []
  for (let i = 0; i < 256; i++) {
    const r = bytes[i * 3], g = bytes[i * 3 + 1], b = bytes[i * 3 + 2]
    packed[i] = (255 << 24) | (b << 16) | (g << 8) | r
    css.push(`rgb(${r} ${g} ${b})`)
  }
  return { name, packed, css }
}

export function gradient(lut: Lut, stops = 12): string {
  const colors = Array.from({ length: stops }, (_, i) => lut.css[Math.round((i * 255) / (stops - 1))])
  return `linear-gradient(to right, ${colors.join(', ')})`
}
