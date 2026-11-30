import type { ReactNode } from 'react'
import { CircleHelp } from 'lucide-react'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'

/** A faint question mark that opens the explanation of a chart. */
export function Help({ about, children }: { about: string; children: ReactNode }) {
  return (
    <Popover>
      <PopoverTrigger aria-label={`About: ${about}`}
        className="rounded-full text-muted-foreground/50 outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring">
        <CircleHelp className="size-4" />
      </PopoverTrigger>
      <PopoverContent className="w-96 space-y-2 text-sm leading-relaxed">{children}</PopoverContent>
    </Popover>
  )
}

/** The y-axis label of a chart, reading upward along its left side. */
export function YLabel({ children }: { children: ReactNode }) {
  return (
    <span className="shrink-0 rotate-180 text-center text-xs text-muted-foreground [writing-mode:vertical-rl]">{children}</span>
  )
}
