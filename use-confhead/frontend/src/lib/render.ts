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

const INK = '#1b2027'
const TRUSTED = '#3ddc84'
const UNSURE = '#ffcf33'
// Lucide "check" and the inside of "circle-help", on a 24 unit grid.
const CHECK = new Path2D('M20 6 9 17l-5-5')
const QUESTION = new Path2D('M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3M12 17h.01')

function badge(ctx: CanvasRenderingContext2D, cx: number, cy: number, radius: number, trusted: boolean) {
  ctx.beginPath()
  ctx.arc(cx, cy, radius, 0, 2 * Math.PI)
  ctx.fillStyle = trusted ? TRUSTED : UNSURE
  ctx.fill()
  ctx.lineWidth = 2
  ctx.strokeStyle = INK
  ctx.stroke()
  const scale = (radius * 1.5) / 24
  ctx.save()
  ctx.translate(cx - 12 * scale, cy - 12 * scale)
  ctx.scale(scale, scale)
  ctx.lineWidth = 3
  ctx.lineCap = 'round'
  ctx.lineJoin = 'round'
  ctx.stroke(trusted ? CHECK : QUESTION)
  ctx.restore()
}

/**
 * The vehicle boxes over a frame that is drawn already. A vehicle at or above the confidence threshold (0..1) gets
 * a solid green box and a check, one below it a dashed yellow box and a question mark. The selected one also
 * carries its name above the box and its distance below.
 */
export function drawBoxes(canvas: HTMLCanvasElement, frame: Frame, selected: number | null, labels: string[], threshold: number) {
  const [w, h] = frame.header.size
  const ctx = canvas.getContext('2d')!
  const boxes = [...frame.header.boxes].sort((a, b) => Number(a.track === selected) - Number(b.track === selected))
  for (const { track, box, distance, confidence, predicted } of boxes) {
    const [x, y, bw, bh] = [box[0] * w, box[1] * h, (box[2] - box[0]) * w, (box[3] - box[1]) * h]
    const chosen = track === selected
    const trusted = confidence >= threshold
    const color = trusted ? TRUSTED : UNSURE
    ctx.setLineDash([])
    ctx.lineWidth = chosen ? 9 : 5
    ctx.strokeStyle = INK
    ctx.strokeRect(x, y, bw, bh)
    ctx.setLineDash(trusted ? [] : [10, 7])
    ctx.lineWidth = chosen ? 5 : 2.5
    ctx.strokeStyle = color
    ctx.strokeRect(x, y, bw, bh)
    ctx.setLineDash([])
    if (!chosen) {
      badge(ctx, x + bw, y, 12, trusted)
      continue
    }

    ctx.font = '600 26px "IBM Plex Sans", sans-serif'
    const name = labels[track] ?? `track ${track}`
    const nameWidth = ctx.measureText(name).width + 50
    const nameX = Math.max(0, Math.min(x - 4, w - nameWidth))
    const nameY = y > 44 ? y - 40 : y + 6
    ctx.fillStyle = color
    ctx.fillRect(nameX, nameY, nameWidth, 36)
    badge(ctx, nameX + 19, nameY + 18, 12, trusted)
    ctx.fillStyle = INK
    ctx.fillText(name, nameX + 38, nameY + 27)

    ctx.font = '400 20px "IBM Plex Sans", sans-serif'
    const meters = predicted === null ? `${distance.toFixed(0)} m` : `${predicted.toFixed(0)} m predicted`
    const metersWidth = ctx.measureText(meters).width + 16
    const metersX = Math.max(0, Math.min(x + bw / 2 - metersWidth / 2, w - metersWidth))
    const metersY = y + bh + 36 < h ? y + bh + 8 : y + bh - 36
    ctx.fillStyle = 'rgba(27, 32, 39, 0.82)'
    ctx.fillRect(metersX, metersY, metersWidth, 28)
    ctx.fillStyle = '#ffffff'
    ctx.fillText(meters, metersX + 8, metersY + 21)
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
