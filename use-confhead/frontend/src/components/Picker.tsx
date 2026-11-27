import type { ReactNode } from 'react'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'

export interface PickerItem {
  value: string
  label: string
  adornment?: ReactNode
}

interface Props {
  label: string
  value: string | null
  items: PickerItem[]
  placeholder?: string
  disabled?: boolean
  className?: string
  onChange: (value: string) => void
}

export function Picker({ label, value, items, placeholder, disabled, className, onChange }: Props) {
  const current = items.find((i) => i.value === value)
  return (
    <Select value={value} disabled={disabled} onValueChange={(v) => v !== null && onChange(v as string)}>
      <SelectTrigger aria-label={label} className={className ?? 'w-full'}>
        <SelectValue placeholder={placeholder}>
          {current ? (
            <span className="flex min-w-0 items-center gap-2">
              {current.adornment}
              <span className="truncate">{current.label}</span>
            </span>
          ) : placeholder}
        </SelectValue>
      </SelectTrigger>
      <SelectContent>
        {items.map((item) => (
          <SelectItem key={item.value} value={item.value}>
            <span className="flex items-center gap-2">
              {item.adornment}
              {item.label}
            </span>
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  )
}
