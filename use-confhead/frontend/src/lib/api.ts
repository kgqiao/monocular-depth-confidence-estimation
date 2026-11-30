export interface HeadInfo {
  name: string
  channels: number
  groups: string[]
  zero_filled: string[]
  tau: number
  pos_weight: number
  short_side: number
  dev_loss: number | null
}

export interface Settings {
  checkpoint: string | null
  precision: string
  short_side: number
  calibrated: boolean
  pacing: string
}

export interface SourceInfo {
  kind: 'camera' | 'video'
  label: string
  fps: number
  frames: number | null
  tracks: string[]
  index?: number
  name?: string
}

export interface Status {
  state: 'loading' | 'idle' | 'running' | 'paused'
  error: string | null
  device: string | null
  head: HeadInfo | null
  source: SourceInfo | null
  settings: Settings
}

export interface Options {
  checkpoints: HeadInfo[]
  cameras: { index: number; name: string }[]
  videos: { name: string; width: number; height: number; fps: number; frames: number; radar: boolean; boxes: boolean }[]
  short_sides: number[]
  precisions: string[]
  pacings: string[]
}

export type SourceSpec = { kind: 'camera'; index: number } | { kind: 'video'; name: string }

async function request<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(path, body === undefined ? undefined : {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!response.ok) {
    const detail = await response.json().then((d) => d.detail, () => response.statusText)
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail))
  }
  return response.json()
}

export const api = {
  state: () => request<{ status: Status; options: Options }>('/api/state'),
  luts: () => request<{ name: string; rgb: string }[]>('/api/luts'),
  start: (source: SourceSpec) => request('/api/source', source),
  stop: () => request('/api/source/stop', {}),
  pause: (paused: boolean) => request('/api/pause', { paused }),
  settings: (changes: Partial<Settings>) => request<Settings>('/api/settings', changes),
}
