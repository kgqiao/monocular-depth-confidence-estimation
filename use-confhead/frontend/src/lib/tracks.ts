import type { Frame } from './stream'

export const CONFIDENCE_BINS = 100
export const MIN_PIXELS = 20
export const MIN_FRAMES = 24

interface Sample {
  index: number
  distance: number
  confidence: number
  error: number | null
  predicted: number | null
  truth: number | null
  /** Per confidence bin: the disparity sum of the box's pixels, then their count. */
  stats: Float32Array
}

/** What each tracked vehicle measured in every frame seen so far. A frame seen again replaces its earlier sample. */
export class TrackLog {
  private tracks = new Map<number, Map<number, Sample>>()

  clear() {
    this.tracks.clear()
  }

  add(frame: Frame) {
    const size = 2 * CONFIDENCE_BINS
    frame.header.boxes.forEach((box, i) => {
      let samples = this.tracks.get(box.track)
      if (!samples) this.tracks.set(box.track, (samples = new Map()))
      samples.set(frame.header.frame.index, {
        index: frame.header.frame.index,
        distance: box.distance,
        confidence: box.confidence,
        error: box.error,
        predicted: box.predicted,
        truth: box.truth,
        stats: frame.boxStats.slice(i * size, (i + 1) * size),
      })
    })
  }

  ids(): number[] {
    return [...this.tracks.keys()]
  }

  frames(track: number): number {
    return this.tracks.get(track)?.size ?? 0
  }

  /** Every vehicle and frame that has a depth error against lidar. */
  trustPoints(): TrustPoint[] {
    const out: TrustPoint[] = []
    for (const [track, samples] of this.tracks) {
      for (const s of samples.values()) {
        if (s.error !== null && s.predicted !== null && s.truth !== null) {
          out.push({ track, frame: s.index, confidence: s.confidence, error: s.error, predicted: s.predicted, truth: s.truth })
        }
      }
    }
    return out
  }

  /** The series of one track, with the filtered mean over the pixels in bins at or above `bin`. */
  series(track: number, bin: number): Series {
    const samples = [...(this.tracks.get(track)?.values() ?? [])].sort((a, b) => a.index - b.index)
    const out: Series = { index: [], all: [], confident: [], truth: [], kept: 0 }
    let keptShare = 0
    for (const s of samples) {
      let sum = 0, count = 0, keptSum = 0, keptCount = 0
      for (let b = 0; b < CONFIDENCE_BINS; b++) {
        sum += s.stats[b]
        count += s.stats[CONFIDENCE_BINS + b]
        if (b >= bin) {
          keptSum += s.stats[b]
          keptCount += s.stats[CONFIDENCE_BINS + b]
        }
      }
      if (count === 0) continue
      out.index.push(s.index)
      out.all.push(sum / count)
      out.confident.push(keptCount >= MIN_PIXELS ? keptSum / keptCount : NaN)
      out.truth.push(1 / s.distance)
      keptShare += keptCount / count
    }
    out.kept = out.index.length ? keptShare / out.index.length : 0
    return out
  }
}

export interface Series {
  index: number[]
  all: number[]
  confident: number[]
  truth: number[]
  /** Mean share of the box's pixels at or above the threshold. */
  kept: number
}

/**
 * How far a frame's value lies from the midpoint of its two neighbors, as a percentage of the value, averaged
 * over the frames that have both neighbors. A value that changes at a steady rate scores 0. NaN without such frames.
 */
export function jitter(index: number[], values: number[]): number {
  let sum = 0, n = 0
  for (let i = 1; i < values.length - 1; i++) {
    const gap = index[i] - index[i - 1]
    if (gap > 3 || index[i + 1] - index[i] !== gap) continue
    const [a, b, c] = [values[i - 1], values[i], values[i + 1]]
    if (Number.isNaN(a) || Number.isNaN(b) || Number.isNaN(c)) continue
    sum += Math.abs(b - (a + c) / 2) / b
    n++
  }
  return n ? (100 * sum) / n : NaN
}

export interface Summary {
  tracks: number
  smoother: number
  all: number
  confident: number
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b)
  const mid = sorted.length >> 1
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
}

/** Over the tracks with enough frames and a filtered jitter: how many are smoother filtered, and the median jitters. */
export function summarize(log: TrackLog, bin: number): Summary | null {
  const pairs: [number, number][] = []
  for (const id of log.ids()) {
    if (log.frames(id) < MIN_FRAMES) continue
    const s = log.series(id, bin)
    const [a, c] = [jitter(s.index, s.all), jitter(s.index, s.confident)]
    if (!Number.isNaN(a) && !Number.isNaN(c)) pairs.push([a, c])
  }
  if (!pairs.length) return null
  return {
    tracks: pairs.length,
    smoother: pairs.filter(([a, c]) => c < a).length,
    all: median(pairs.map((p) => p[0])),
    confident: median(pairs.map((p) => p[1])),
  }
}

export interface TrustPoint {
  track: number
  frame: number
  confidence: number
  error: number
  predicted: number
  truth: number
}

export interface TrustSummary {
  trusted: { count: number; error: number }
  rest: { count: number; error: number }
  /** The same number of vehicles, chosen as the nearest by true distance instead of by confidence. */
  nearest: { error: number }
  farthest: { error: number }
}

/** Median depth error of the vehicles at or above the confidence threshold and of the rest; null until both groups exist. */
export function trustSummary(points: TrustPoint[], threshold: number): TrustSummary | null {
  const trusted = points.filter((p) => p.confidence >= threshold)
  const rest = points.filter((p) => p.confidence < threshold)
  if (!trusted.length || !rest.length) return null
  const byDistance = [...points].sort((a, b) => a.truth - b.truth)
  const errors = (group: TrustPoint[]) => median(group.map((p) => p.error))
  return {
    trusted: { count: trusted.length, error: errors(trusted) },
    rest: { count: rest.length, error: errors(rest) },
    nearest: { error: errors(byDistance.slice(0, trusted.length)) },
    farthest: { error: errors(byDistance.slice(trusted.length)) },
  }
}
