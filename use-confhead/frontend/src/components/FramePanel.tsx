import { useEffect, useRef, type ReactNode } from 'react'
import type { Frame } from '@/lib/stream'

interface Props {
  title: string
  note?: ReactNode
  frame: Frame | null
  /** Draws the frame. A change of `deps` draws again, so a paused frame follows the display settings. */
  draw: (canvas: HTMLCanvasElement, frame: Frame) => void
  deps: unknown[]
  /** A click on the frame, as fractions of its width and height. */
  onPick?: (u: number, v: number) => void
}

export function FramePanel({ title, note, frame, draw, deps, onPick }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    if (canvas.current && frame) draw(canvas.current, frame)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [frame, ...deps])
  const [w, h] = frame?.header.size ?? [16, 9]
  return (
    <figure className="flex min-h-0 min-w-0 flex-1 flex-col gap-1.5">
      <figcaption className="flex items-baseline justify-between gap-3 text-sm">
        <span className="font-medium">{title}</span>
        <span className="truncate text-muted-foreground">{note}</span>
      </figcaption>
      <canvas ref={canvas} aria-label={title} width={w} height={h}
        style={onPick ? { cursor: 'pointer' } : undefined}
        onClick={onPick && ((e) => {
          const box = e.currentTarget.getBoundingClientRect()
          const scale = Math.min(box.width / w, box.height / h)
          const left = box.left + (box.width - w * scale) / 2
          onPick((e.clientX - left) / (w * scale), (e.clientY - box.top) / (h * scale))
        })}
        className="min-h-0 w-full flex-1 object-contain object-top" />
    </figure>
  )
}
