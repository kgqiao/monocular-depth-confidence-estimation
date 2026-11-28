import { useState, type ReactNode } from 'react'
import type { Bins } from '@/lib/render'

interface Props {
  title: string
  help?: ReactNode
  summary: string
  bins: Bins | null
  /** The color of each bin: its own color in the frame beside it. */
  color: (bin: number) => string
  /** What a bin covers, for the readout. */
  describe: (bin: number) => string
  axis: [string, string]
  /** A position along the x axis, 0..1, marked with a line. */
  marker?: number | null
}

const WIDTH = 480
const HEIGHT = 110
const GAP = 2

export function Histogram({ title, help, summary, bins, color, describe, axis, marker }: Props) {
  const [hover, setHover] = useState<number | null>(null)
  const n = bins?.kept.length ?? 0
  const peak = bins ? Math.max(1, ...bins.kept.map((k, i) => k + bins.dropped[i])) : 1
  const step = n ? WIDTH / n : WIDTH
  const share = (count: number) => `${((100 * count) / (bins?.total || 1)).toFixed(1)}%`
  const readout = bins && hover !== null
    ? `${describe(hover)}: ${share(bins.kept[hover] + bins.dropped[hover])} of cells` +
      (bins.dropped[hover] ? `, ${share(bins.dropped[hover])} below the threshold` : '')
    : summary
  return (
    <section className="flex min-w-0 flex-1 flex-col gap-1">
      <header className="flex items-baseline justify-between gap-3 text-sm">
        <h2 className="flex items-center gap-1.5 font-medium">{title}{help}</h2>
        <p className="truncate text-muted-foreground" aria-live="off">{readout}</p>
      </header>
      <svg viewBox={`0 0 ${WIDTH} ${HEIGHT + 4}`} preserveAspectRatio="none" className="h-28 w-full" role="img" aria-label={`${title}. ${summary}`}
        onMouseLeave={() => setHover(null)}>
        {bins?.kept.map((kept, i) => {
          const dropped = bins.dropped[i]
          const keptHeight = (kept / peak) * HEIGHT
          const droppedHeight = (dropped / peak) * HEIGHT
          const x = i * step + GAP / 2
          const width = step - GAP
          return (
            <g key={i} onMouseEnter={() => setHover(i)}>
              <rect x={i * step} y={0} width={step} height={HEIGHT} fill={hover === i ? 'var(--accent)' : 'transparent'} />
              {dropped > 0 && (
                <rect x={x} y={HEIGHT - keptHeight - droppedHeight} width={width} height={droppedHeight}
                  fill="none" stroke="var(--muted-foreground)" strokeWidth={1} strokeDasharray="2 2" vectorEffect="non-scaling-stroke" />
              )}
              {kept > 0 && (
                <rect x={x} y={HEIGHT - keptHeight} width={width} height={keptHeight} fill={color(i)}
                  stroke="var(--input)" strokeWidth={1} vectorEffect="non-scaling-stroke" />
              )}
            </g>
          )
        })}
        <line x1={0} x2={WIDTH} y1={HEIGHT + 0.5} y2={HEIGHT + 0.5} stroke="var(--input)" vectorEffect="non-scaling-stroke" />
        {marker != null && (
          <line x1={marker * WIDTH} x2={marker * WIDTH} y1={0} y2={HEIGHT} stroke="var(--signal)" strokeWidth={2} vectorEffect="non-scaling-stroke" />
        )}
      </svg>
      <div className="flex justify-between text-xs text-muted-foreground">
        <span>{axis[0]}</span>
        <span>{axis[1]}</span>
      </div>
    </section>
  )
}
