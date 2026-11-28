import { useState } from 'react'
import { YLabel } from '@/components/Help'
import type { Series } from '@/lib/tracks'

const WIDTH = 1000
const HEIGHT = 150
const COLORS = { all: '#2f6fb5', confident: '#c26a00', truth: 'var(--muted-foreground)' }

interface Props {
  series: Series
  frames: number
  current: number | null
}

function indexed(values: number[]): number[] {
  const finite = values.filter((v) => !Number.isNaN(v))
  const mean = finite.reduce((a, b) => a + b, 0) / (finite.length || 1)
  return values.map((v) => v / mean)
}

/** One SVG path that breaks where a value is missing or frames were skipped by more than 3. */
function path(index: number[], values: number[], x: (i: number) => number, y: (v: number) => number): string {
  let d = ''
  let pen = false
  for (let i = 0; i < values.length; i++) {
    if (Number.isNaN(values[i])) {
      pen = false
      continue
    }
    const joined = pen && index[i] - index[i - 1] <= 3
    d += `${joined ? 'L' : 'M'}${x(index[i]).toFixed(1)} ${y(values[i]).toFixed(1)}`
    pen = true
  }
  return d
}

/** Each series divided by its own mean, so the three share one axis. */
export function TrackChart({ series, frames, current }: Props) {
  const [hover, setHover] = useState<number | null>(null)
  const lines = { all: indexed(series.all), confident: indexed(series.confident), truth: indexed(series.truth) }
  const every = [...lines.all, ...lines.confident, ...lines.truth].filter((v) => !Number.isNaN(v))
  const [low, high] = [Math.min(0.9, ...every), Math.max(1.1, ...every)]
  const lo = low - 0.08 * (high - low), hi = high + 0.08 * (high - low)
  const x = (i: number) => (i / Math.max(1, frames - 1)) * WIDTH
  const y = (v: number) => HEIGHT - ((v - lo) / (hi - lo)) * HEIGHT
  const at = hover === null ? -1 : series.index.reduce((best, v, i) => (Math.abs(v - hover) < Math.abs(series.index[best] - hover) ? i : best), 0)
  const show = (v: number) => (Number.isNaN(v) ? 'no data' : v.toFixed(3))
  return (
    <div className="flex min-h-0 flex-1 gap-1">
      <YLabel>inverse depth</YLabel>
      <div className="flex min-h-0 min-w-0 flex-1 flex-col gap-1">
      <div className="relative min-h-0 flex-1">
        <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} preserveAspectRatio="none" className="absolute inset-0 h-full w-full" role="img"
          aria-label="Mean inverse depth of the vehicle per frame, each series divided by its own mean"
          onMouseMove={(e) => {
            const box = e.currentTarget.getBoundingClientRect()
            setHover(Math.round(((e.clientX - box.left) / box.width) * (frames - 1)))
          }}
          onMouseLeave={() => setHover(null)}>
          <line x1={0} x2={WIDTH} y1={y(1)} y2={y(1)} stroke="var(--border)" vectorEffect="non-scaling-stroke" />
          {current !== null && <line x1={x(current)} x2={x(current)} y1={0} y2={HEIGHT} stroke="var(--input)" vectorEffect="non-scaling-stroke" />}
          <path d={path(series.index, lines.truth, x, y)} fill="none" stroke={COLORS.truth} strokeWidth={1.5} strokeDasharray="5 4" vectorEffect="non-scaling-stroke" />
          <path d={path(series.index, lines.all, x, y)} fill="none" stroke={COLORS.all} strokeWidth={2} strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
          <path d={path(series.index, lines.confident, x, y)} fill="none" stroke={COLORS.confident} strokeWidth={2} strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
          {at >= 0 && <line x1={x(series.index[at])} x2={x(series.index[at])} y1={0} y2={HEIGHT} stroke="var(--foreground)" vectorEffect="non-scaling-stroke" />}
        </svg>
        <span className="absolute left-0 top-0 text-xs text-muted-foreground">{hi.toFixed(2)}</span>
        <span className="absolute bottom-0 left-0 text-xs text-muted-foreground">{lo.toFixed(2)}</span>
      </div>
      <div className="flex justify-between gap-4 text-xs text-muted-foreground">
        <span>1</span>
        <span className="truncate">
          {at >= 0
            ? `frame ${series.index[at] + 1}: all pixels ${show(lines.all[at])}, confident pixels ${show(lines.confident[at])}, true ${show(lines.truth[at])}, ${series.truth[at] ? (1 / series.truth[at]).toFixed(1) : '?'} m away`
            : 'frame'}
        </span>
        <span>{frames}</span>
      </div>
      </div>
    </div>
  )
}

export function Key({ color, dashed, children }: { color: keyof typeof COLORS; dashed?: boolean; children: React.ReactNode }) {
  return (
    <span className="flex items-center gap-1.5 whitespace-nowrap">
      <svg width="18" height="6" aria-hidden><line x1="0" x2="18" y1="3" y2="3" stroke={COLORS[color]} strokeWidth="2" strokeDasharray={dashed ? '5 4' : undefined} /></svg>
      {children}
    </span>
  )
}
