import type { Frame } from './stream'
import type { Lut } from './luts'

const DROPPED = 0xfff2efec // the stage color, for depth below the confidence threshold
const DROPPED_LINE = 0xffbfb4aa

function sized(canvas: HTMLCanvasElement, width: number, height: number): CanvasRenderingContext2D {
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width
    canvas.height = height
  }
  return canvas.getContext('2d')!
}

export function drawSource(canvas: HTMLCanvasElement, frame: Frame, showRadar = false) {
  const [w, h] = frame.header.size
  const ctx = sized(canvas, w, h)
  ctx.drawImage(frame.rgb, 0, 0, w, h)
  if (!showRadar) return
  ctx.fillStyle = '#f2b134'
  ctx.strokeStyle = '#1b2027'
  ctx.lineWidth = 1
  for (let i = 0; i < frame.radar.length; i += 3) {
    ctx.beginPath()
    ctx.arc(frame.radar[i] * w, frame.radar[i + 1] * h, 3.5, 0, 2 * Math.PI)
    ctx.fill()
    ctx.stroke()
  }
}

/** The depth through the LUT. With a threshold (0..255), pixels in grid cells of lower confidence are hatched out. */
export function drawDepth(canvas: HTMLCanvasElement, frame: Frame, lut: Lut, threshold: number | null) {
  const [w, h] = frame.header.size
  const [gw, gh] = frame.header.grid
  const ctx = sized(canvas, w, h)
  const image = ctx.createImageData(w, h)
  const out = new Uint32Array(image.data.buffer)
  const { depth, confidence } = frame
  const colors = lut.packed
  if (threshold === null) {
    for (let i = 0; i < out.length; i++) out[i] = colors[depth[i]]
  } else {
    const column = new Uint16Array(w)
    for (let x = 0; x < w; x++) column[x] = Math.min(gw - 1, Math.floor((x * gw) / w))
    for (let y = 0, i = 0; y < h; y++) {
      const row = Math.min(gh - 1, Math.floor((y * gh) / h)) * gw
      for (let x = 0; x < w; x++, i++) {
        if (confidence[row + column[x]] >= threshold) out[i] = colors[depth[i]]
        else out[i] = (x + y) % 8 === 0 ? DROPPED_LINE : DROPPED
      }
    }
  }
  ctx.putImageData(image, 0, 0)
}

/** The confidence grid through the LUT as crisp cells, over the source frame when `blend` is below 1. */
export function drawConfidence(canvas: HTMLCanvasElement, frame: Frame, lut: Lut, blend: number, scratch: HTMLCanvasElement) {
  const [w, h] = frame.header.size
  const [gw, gh] = frame.header.grid
  const grid = sized(scratch, gw, gh)
  const image = grid.createImageData(gw, gh)
  const out = new Uint32Array(image.data.buffer)
  for (let i = 0; i < out.length; i++) out[i] = lut.packed[frame.confidence[i]]
  grid.putImageData(image, 0, 0)
  const ctx = sized(canvas, w, h)
  ctx.globalAlpha = 1
  if (blend < 1) ctx.drawImage(frame.rgb, 0, 0, w, h)
  ctx.imageSmoothingEnabled = false
  ctx.globalAlpha = blend
  ctx.drawImage(scratch, 0, 0, w, h)
  ctx.globalAlpha = 1
}

/**
 * The vehicle boxes over a frame that is drawn already. A vehicle below the confidence threshold (0..1) gets a
 * dashed box. The selected one stands out and carries its label.
 */
export function drawBoxes(canvas: HTMLCanvasElement, frame: Frame, selected: number | null, labels: string[], threshold: number) {
  const [w, h] = frame.header.size
  const ctx = canvas.getContext('2d')!
  ctx.font = '600 24px "IBM Plex Sans", sans-serif'
  for (const { track, box, distance, confidence, predicted } of frame.header.boxes) {
    const [x, y, bw, bh] = [box[0] * w, box[1] * h, (box[2] - box[0]) * w, (box[3] - box[1]) * h]
    const chosen = track === selected
    const trusted = confidence >= threshold
    ctx.setLineDash([])
    ctx.lineWidth = chosen ? 6 : 4
    ctx.strokeStyle = '#1b2027'
    ctx.strokeRect(x, y, bw, bh)
    ctx.setLineDash(trusted ? [] : [8, 6])
    ctx.lineWidth = chosen ? 3 : 2
    ctx.strokeStyle = chosen ? '#ffc04d' : '#ffffff'
    ctx.strokeRect(x, y, bw, bh)
    ctx.setLineDash([])
    if (!chosen) continue
    const meters = predicted === null ? `${distance.toFixed(0)} m` : `${predicted.toFixed(0)} m predicted`
    const text = `${labels[track] ?? `track ${track}`}, ${meters}, ${trusted ? 'trusted' : 'not trusted'}`
    const tw = ctx.measureText(text).width + 12
    const ty = y > 34 ? y - 32 : y + bh + 2
    const tx = Math.min(x - 2, w - tw)
    ctx.fillStyle = '#1b2027'
    ctx.fillRect(tx, ty, tw, 30)
    ctx.fillStyle = '#ffc04d'
    ctx.fillText(text, tx + 6, ty + 23)
  }
}

export interface Bins {
  kept: number[]
  dropped: number[]
  total: number
}

/** Cells per bin of `values` (0..255). A cell counts as dropped when its confidence is below the threshold. */
export function histogram(values: Uint8Array, bins: number, confidence: Uint8Array, threshold: number | null, reverse = false): Bins {
  const kept = new Array<number>(bins).fill(0)
  const dropped = new Array<number>(bins).fill(0)
  for (let i = 0; i < values.length; i++) {
    const v = reverse ? 255 - values[i] : values[i]
    const bin = Math.min(bins - 1, Math.floor((v * bins) / 256))
    if (threshold !== null && confidence[i] < threshold) dropped[bin]++
    else kept[bin]++
  }
  return { kept, dropped, total: values.length }
}
