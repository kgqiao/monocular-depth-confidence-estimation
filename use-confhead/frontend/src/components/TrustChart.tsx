import { useState } from 'react'
import { YLabel } from '@/components/Help'
import type { TrustPoint } from '@/lib/tracks'

const WIDTH = 400
const HEIGHT = 150
const MAX_ERROR = 0.5

interface Props {
  points: TrustPoint[]
  /** The vehicle whose points stand out. */
  selected: number | null
  threshold: number
  labels: string[]
}

/** One dot per vehicle and frame: the confidence of the vehicle against the error of its depth. */
export function TrustChart({ points, selected, threshold, labels }: Props) {
  const [hover, setHover] = useState<TrustPoint | null>(null)
  const x = (c: number) => c * WIDTH
  const y = (e: number) => HEIGHT - (Math.min(e, MAX_ERROR) / MAX_ERROR) * HEIGHT
  const ordered = [...points].sort((a, b) => Number(a.track === selected) - Number(b.track === selected))
  return (
    <div className="flex min-h-0 flex-1 gap-1">
      <YLabel>depth error</YLabel>
      <div className="flex min-h-0 min-w-0 flex-1 flex-col gap-1">
      <div className="relative min-h-0 flex-1">
        <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} preserveAspectRatio="none" className="absolute inset-0 h-full w-full" role="img"
          aria-label="Depth error of each vehicle against its confidence"
          onMouseMove={(e) => {
            const box = e.currentTarget.getBoundingClientRect()
            const [px, py] = [((e.clientX - box.left) / box.width) * WIDTH, ((e.clientY - box.top) / box.height) * HEIGHT]
            let best: TrustPoint | null = null, distance = 400
            for (const p of points) {
              const d = (x(p.confidence) - px) ** 2 + (y(p.error) - py) ** 2
              if (d < distance) [best, distance] = [p, d]
            }
            setHover(best)
          }}
          onMouseLeave={() => setHover(null)}>
          <line x1={0} x2={WIDTH} y1={y(0.1)} y2={y(0.1)} stroke="var(--border)" vectorEffect="non-scaling-stroke" />
          <line x1={x(threshold)} x2={x(threshold)} y1={0} y2={HEIGHT} stroke="var(--signal)" strokeWidth={2} vectorEffect="non-scaling-stroke" />
          {ordered.map((p) => (
            <ellipse key={`${p.track}-${p.frame}`} cx={x(p.confidence)} cy={y(p.error)} rx={p === hover ? 4 : 2} ry={p === hover ? 5 : 2.5}
              fill={p.track === selected ? '#c26a00' : '#2f6fb5'} fillOpacity={p.track === selected ? 0.9 : 0.3} />
          ))}
        </svg>
        <span className="absolute left-0 top-0 text-xs text-muted-foreground">{100 * MAX_ERROR}%+</span>
        <span className="absolute left-0 text-xs text-muted-foreground" style={{ top: `${(y(0.1) / HEIGHT) * 100}%` }}>10%</span>
      </div>
      <div className="flex justify-between gap-4 text-xs text-muted-foreground">
        <span>0</span>
        <span className="truncate">
          {hover
            ? `${labels[hover.track] ?? `track ${hover.track}`}, frame ${hover.frame + 1}: ${hover.predicted.toFixed(1)} m predicted, ${hover.truth.toFixed(1)} m by lidar, error ${(100 * hover.error).toFixed(0)}%`
            : 'vehicle confidence'}
        </span>
        <span>1</span>
      </div>
      </div>
    </div>
  )
}
