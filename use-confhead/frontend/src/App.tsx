import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import { Pause, Play, Square } from 'lucide-react'
import { FramePanel } from '@/components/FramePanel'
import { Help } from '@/components/Help'
import { Histogram } from '@/components/Histogram'
import { Picker, type PickerItem } from '@/components/Picker'
import { Key, TrackChart } from '@/components/TrackChart'
import { TrustChart } from '@/components/TrustChart'
import { Button } from '@/components/ui/button'
import { Label } from '@/components/ui/label'
import { Slider } from '@/components/ui/slider'
import { Switch } from '@/components/ui/switch'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import { api, type Options, type Settings, type SourceSpec } from '@/lib/api'
import { gradient, parseLut, type Lut } from '@/lib/luts'
import { drawBoxes, drawConfidence, drawDepth, drawSource, histogram } from '@/lib/render'
import { Stream } from '@/lib/stream'
import { jitter, summarize, TrackLog, trustSummary } from '@/lib/tracks'

const stream = new Stream()
const trackLog = new TrackLog()
const DEPTH_BINS = 32
const CONFIDENCE_BINS = 25
const VIEWS = [
  { value: 'all', label: 'Side by side' },
  { value: 'source', label: 'Source' },
  { value: 'depth', label: 'Depth' },
  { value: 'confidence', label: 'Confidence' },
]
const STAGES = ['capture', 'preprocess', 'depth', 'head', 'display']
const GROUP_NAMES: Record<string, string> = { temporal: 'temporal spread', radar: 'radar' }

function sourceKey(spec: SourceSpec): string {
  return spec.kind === 'camera' ? `camera:${spec.index}` : `video:${spec.name}`
}

function parseSource(key: string): SourceSpec {
  const [kind, rest] = [key.slice(0, key.indexOf(':')), key.slice(key.indexOf(':') + 1)]
  return kind === 'camera' ? { kind: 'camera', index: Number(rest) } : { kind: 'video', name: rest }
}

function Field({ label, children, hint }: { label: string; children: React.ReactNode; hint?: React.ReactNode }) {
  return (
    <div className="flex flex-col gap-1.5">
      <Label className="text-muted-foreground">{label}</Label>
      {children}
      {hint && <p className="text-xs leading-snug text-muted-foreground">{hint}</p>}
    </div>
  )
}

function Segmented({ label, value, items, onChange }: { label: string; value: string; items: { value: string; label: string }[]; onChange: (v: string) => void }) {
  return (
    <ToggleGroup aria-label={label} variant="outline" size="sm" value={[value]} className="w-full"
      onValueChange={(v) => v.length && onChange(v[v.length - 1] as string)}>
      {items.map((item) => (
        <ToggleGroupItem key={item.value} value={item.value} className="flex-1">{item.label}</ToggleGroupItem>
      ))}
    </ToggleGroup>
  )
}

export default function App() {
  const status = useSyncExternalStore(stream.subscribe, stream.getStatus)
  const frame = useSyncExternalStore(stream.subscribe, stream.getFrame)
  const connected = useSyncExternalStore(stream.subscribe, stream.getConnected)
  const [options, setOptions] = useState<Options | null>(null)
  const [luts, setLuts] = useState<Lut[]>([])
  const [failure, setFailure] = useState<string | null>(null)
  const [source, setSource] = useState<string | null>(null)
  const [view, setView] = useState('all')
  const [depthLut, setDepthLut] = useState('mpl-inferno')
  const [confidenceLut, setConfidenceLut] = useState('mpl-viridis')
  const [blend, setBlend] = useState(100)
  const [gate, setGate] = useState(false)
  const [threshold, setThreshold] = useState(50)
  const [showRadar, setShowRadar] = useState(true)
  const [picked, setPicked] = useState<number | null>(null)
  const scratch = useRef<HTMLCanvasElement>(document.createElement('canvas'))

  useEffect(() => {
    stream.connect()
    return () => stream.close()
  }, [])

  useEffect(() => {
    if (!connected) return
    api.state().then(({ options }) => {
      setOptions(options)
      setSource((current) => current ?? (options.videos[0] ? `video:${options.videos[0].name}` : options.cameras[0] ? `camera:${options.cameras[0].index}` : null))
    }).catch((e: Error) => setFailure(e.message))
    api.luts().then((tables) => setLuts(tables.map((t) => parseLut(t.name, t.rgb)))).catch((e: Error) => setFailure(e.message))
  }, [connected])

  const act = (call: Promise<unknown>) => {
    setFailure(null)
    call.catch((e: Error) => setFailure(e.message))
  }
  const change = (changes: Partial<Settings>) => act(api.settings(changes))

  const lutNamed = (name: string) => luts.find((l) => l.name === name) ?? luts[0]
  const depthColors = lutNamed(depthLut)
  const confidenceColors = lutNamed(confidenceLut)
  const lutItems: PickerItem[] = useMemo(() => luts.map((lut) => ({
    value: lut.name,
    label: lut.name,
    adornment: <span className="h-3 w-10 shrink-0 rounded-[2px]" style={{ background: gradient(lut) }} />,
  })), [luts])

  const sourceItems: PickerItem[] = [
    ...(options?.cameras ?? []).map((c) => ({ value: `camera:${c.index}`, label: `Camera ${c.index}, ${c.name}` })),
    ...(options?.videos ?? []).map((v) => ({ value: `video:${v.name}`, label: [v.name, v.radar && 'radar', v.boxes && 'vehicle boxes'].filter(Boolean).join(', ') })),
  ]
  const checkpointItems: PickerItem[] = (options?.checkpoints ?? []).map((c) => ({ value: c.name, label: c.name }))

  const settings = status?.settings
  const head = status?.head
  const live = status?.source ?? null
  const running = status?.state === 'running'
  const cut = gate ? Math.round((threshold / 100) * 255) : null

  const depthBins = useMemo(
    () => frame && histogram(frame.depthGrid, DEPTH_BINS, frame.confidence, cut, true),
    [frame, cut])
  const confidenceBins = useMemo(
    () => frame && histogram(frame.confidence, CONFIDENCE_BINS, frame.confidence, cut),
    [frame, cut])
  const stats = useMemo(() => {
    if (!frame) return null
    let sum = 0, kept = 0
    for (const c of frame.confidence) {
      sum += c
      if (cut === null || c >= cut) kept++
    }
    return { mean: sum / frame.confidence.length / 255, kept: kept / frame.confidence.length }
  }, [frame, cut])

  const error = failure ?? status?.error ?? (connected ? null : 'No connection to the backend. Start it with `use-confhead serve`.')
  const [gw, gh] = frame?.header.grid ?? [0, 0]
  const progress = frame && live?.frames ? (frame.header.frame.index + 1) / live.frames : null

  const labels = live?.tracks ?? []
  const logKey = [live?.label, settings?.checkpoint, settings?.short_side, settings?.precision, settings?.calibrated].join('|')
  const lastKey = useRef('')
  const tracking = useMemo(() => {
    if (lastKey.current !== logKey) {
      trackLog.clear()
      lastKey.current = logKey
    }
    if (!frame || !labels.length) return null
    trackLog.add(frame)
    const ids = trackLog.ids().sort((a, b) => trackLog.frames(b) - trackLog.frames(a))
    const selected = picked !== null && ids.includes(picked) ? picked : ids[0] ?? null
    if (selected === null) return null
    const series = trackLog.series(selected, threshold)
    const points = trackLog.trustPoints()
    return {
      ids, selected, series, points,
      trust: trustSummary(points, threshold / 100),
      all: jitter(series.index, series.all),
      confident: jitter(series.index, series.confident),
      summary: summarize(trackLog, threshold),
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [frame, logKey, picked, threshold])
  const selectedTrack = tracking?.selected ?? null
  const pick = (u: number, v: number) => {
    const hits = (frame?.header.boxes ?? []).filter(({ box }) => u >= box[0] && u <= box[2] && v >= box[1] && v <= box[3])
    hits.sort((a, b) => (a.box[2] - a.box[0]) * (a.box[3] - a.box[1]) - (b.box[2] - b.box[0]) * (b.box[3] - b.box[1]))
    if (hits.length) setPicked(hits[0].track)
  }
  const percent = (v: number | undefined) => (v === undefined || Number.isNaN(v) ? 'no data yet' : `${v.toFixed(2)}%`)

  const radarPoints = frame ? frame.radar.length / 3 : 0
  const zeroFilled = (live && frame ? frame.header.zero_filled : head?.zero_filled) ?? []

  const panels = {
    source: (
      <FramePanel key="source" title="Source" frame={frame} deps={[showRadar, selectedTrack, threshold]} onPick={labels.length ? pick : undefined}
        draw={(canvas, f) => {
          drawSource(canvas, f, showRadar)
          drawBoxes(canvas, f, selectedTrack, labels, threshold / 100)
        }}
        note={frame ? `${frame.header.size[0]} × ${frame.header.size[1]}${radarPoints ? `, ${radarPoints} radar points` : ''}` : undefined} />
    ),
    depth: (
      <FramePanel key="depth" title="Depth" frame={frame} deps={[depthColors, cut, selectedTrack, threshold]} onPick={labels.length ? pick : undefined}
        note={gate && stats ? `${(100 * stats.kept).toFixed(0)}% of cells kept` : 'relative, near is high'}
        draw={(canvas, f) => {
          if (!depthColors) return
          drawDepth(canvas, f, depthColors, cut)
          drawBoxes(canvas, f, selectedTrack, labels, threshold / 100)
        }} />
    ),
    confidence: (
      <FramePanel key="confidence" title="Confidence" frame={frame} deps={[confidenceColors, blend]}
        note={frame ? `${gw} × ${gh} cells` : undefined}
        draw={(canvas, f) => confidenceColors && drawConfidence(canvas, f, confidenceColors, blend / 100, scratch.current)} />
    ),
  }

  return (
    <div className="flex h-screen flex-col bg-stage text-foreground">
      <header className="flex flex-wrap items-center gap-3 border-b border-border bg-background px-4 py-2.5">
        <h1 className="mr-2 text-base font-semibold">confhead live</h1>
        <Picker label="Source" value={source} items={sourceItems} onChange={setSource} placeholder="No source found" className="w-80" />
        <Button disabled={!source || !head} onClick={() => source && act(api.start(parseSource(source)))}>
          <Play /> {live && sourceKey(live as SourceSpec) === source ? 'Restart' : 'Start'}
        </Button>
        <Button variant="outline" disabled={!live} onClick={() => act(api.pause(running))}>
          {running || !live ? <><Pause /> Pause</> : <><Play /> Resume</>}
        </Button>
        <Button variant="outline" disabled={!live} onClick={() => act(api.stop())}><Square /> Stop</Button>
        <div className="ml-auto flex items-baseline gap-5 text-sm text-muted-foreground">
          {frame && live && (
            <span>
              {live.frames ? `frame ${frame.header.frame.index + 1} of ${live.frames}` : `${frame.header.frame.time.toFixed(1)} s`}
            </span>
          )}
          <span>{status?.state ?? 'connecting'}{status?.device ? ` on ${status.device}` : ''}</span>
          <span className="w-24 text-right text-2xl font-semibold text-foreground">
            {frame && live ? frame.header.fps.toFixed(1) : '0.0'} <span className="text-sm font-normal text-muted-foreground">fps</span>
          </span>
        </div>
      </header>
      <div className="h-0.5 bg-background">
        {progress !== null && <div className="h-full bg-signal" style={{ width: `${100 * progress}%` }} />}
      </div>
      {error && <p role="alert" className="border-b border-border bg-background px-4 py-2 text-sm text-destructive">{error}</p>}

      <div className="flex min-h-0 flex-1">
        <main className="flex min-w-0 flex-1 flex-col gap-3 p-4">
          <div className="w-[26rem] max-w-full">
            <Segmented label="View" value={view} items={VIEWS} onChange={setView} />
          </div>
          <div className="flex min-h-0 flex-1 gap-3">
            {frame
              ? view === 'all' ? Object.values(panels) : panels[view as keyof typeof panels]
              : (
                <p className="m-auto max-w-md text-center text-muted-foreground">
                  {options && !options.checkpoints.length
                    ? 'The app data holds no checkpoint. Run `use-confhead setup`, then reload.'
                    : 'Pick a camera or a video above and press Start.'}
                </p>
              )}
          </div>
          {tracking && live && (
            <div className="flex h-72 shrink-0 gap-3">
              <section className="flex min-w-0 flex-[3] flex-col gap-2 rounded-md bg-background p-3">
                <header className="flex flex-wrap items-center gap-x-5 gap-y-1 text-sm">
                  <h2 className="flex items-center gap-1.5 font-medium">
                    Depth of one vehicle over time
                    <Help about="Depth of one vehicle over time">
                      <p>The mean depth inside one vehicle's box, frame by frame. It tests whether dropping low-confidence pixels makes that depth steadier.</p>
                      <p>Blue takes every pixel in the box. Orange takes only the pixels at or above the confidence threshold. The dashed line is the true inverse distance, from the nuScenes annotation.</p>
                      <p>Depth is inverse depth, as the model gives it. Each line is divided by its own mean, so the three share one axis.</p>
                      <p>Jitter is how far a frame's value lies from the midpoint of its two neighbors, as a share of the value. A vehicle that nears at a steady rate scores 0.</p>
                      <p>Click a box on the source or depth frame to pick the vehicle. Use "Every frame" playback so that no frame is skipped.</p>
                    </Help>
                  </h2>
                  <Picker label="Vehicle" className="w-44" value={String(tracking.selected)} onChange={(v) => setPicked(Number(v))}
                    items={tracking.ids.map((id) => ({ value: String(id), label: `${labels[id] ?? `track ${id}`}, ${trackLog.frames(id)} frames` }))} />
                  <Key color="all">All pixels, jitter {percent(tracking.all)}</Key>
                  <Key color="confident">Confidence {(threshold / 100).toFixed(2)} or above, jitter {percent(tracking.confident)}</Key>
                  <Key color="truth" dashed>True inverse distance</Key>
                </header>
                <TrackChart series={tracking.series} frames={live.frames ?? 1} current={frame ? frame.header.frame.index : null} />
                {tracking.summary && (
                  <p className="text-xs text-muted-foreground">
                    Smoother with the filter: {tracking.summary.smoother} of {tracking.summary.tracks} vehicles. Median jitter {tracking.summary.all.toFixed(2)}% for all pixels, {tracking.summary.confident.toFixed(2)}% filtered.
                  </p>
                )}
              </section>
              <section className="flex min-w-0 flex-[2] flex-col gap-2 rounded-md bg-background p-3">
                <header className="flex flex-wrap items-baseline justify-between gap-x-4 text-sm">
                  <h2 className="flex items-center gap-1.5 font-medium">
                    Can a vehicle's distance be trusted?
                    <Help about="Can a vehicle's distance be trusted?">
                      <p>Each dot is one vehicle in one frame. The orange dots are the selected vehicle.</p>
                      <p>Across: the vehicle's confidence, the mean over the middle of its box. Up: the error of its depth against the lidar points on it, after the depth is scaled to meters with the lidar of that frame.</p>
                      <p>The vertical line is the confidence threshold. Vehicles to its right count as trusted, and get a green box with a check on the frames. The others get a dashed yellow box with a question mark.</p>
                      <p>"By distance alone" splits the same dots into the nearest vehicles and the rest, with the same count as the trusted group. The head is useful where its split beats that one.</p>
                    </Help>
                  </h2>
                  <span className="text-muted-foreground">{tracking.points.length} sightings</span>
                </header>
                <TrustChart points={tracking.points} selected={tracking.selected} threshold={threshold / 100} labels={labels} />
                {tracking.trust && (
                  <p className="text-xs text-muted-foreground">
                    Median error {(100 * tracking.trust.trusted.error).toFixed(1)}% trusted ({tracking.trust.trusted.count}), {(100 * tracking.trust.rest.error).toFixed(1)}% not trusted ({tracking.trust.rest.count}). By distance alone: {(100 * tracking.trust.nearest.error).toFixed(1)}% and {(100 * tracking.trust.farthest.error).toFixed(1)}%.
                  </p>
                )}
              </section>
            </div>
          )}
          <div className="flex gap-6 rounded-md bg-background p-3">
            <Histogram title="Depth of grid cells" bins={depthBins} axis={['near', 'far']}
              summary="relative depth"
              help={<Help about="Depth of grid cells">
                <p>How many grid cells lie at each depth, from the nearest on the left to the farthest on the right. Each bar has the color of its depth in the depth frame.</p>
                <p>The depth is relative: the model gives no meters. With "Drop low-confidence depth" on, the dashed part of a bar is the cells below the threshold.</p>
              </Help>}
              color={(i) => depthColors?.css[255 - Math.round(((i + 0.5) * 256) / DEPTH_BINS)] ?? 'gray'}
              describe={(i) => `depth step ${i + 1} of ${DEPTH_BINS} from the nearest`} />
            <Histogram title="Confidence of grid cells" bins={confidenceBins}
              help={<Help about="Confidence of grid cells">
                <p>How many grid cells have each confidence. Confidence is the head's estimate that the depth of a cell is within {head ? (100 * head.tau).toFixed(0) : 10}% of the truth.</p>
                <p>The vertical line is the threshold of "Drop low-confidence depth".</p>
              </Help>} axis={['0', '1']}
              summary={stats ? `mean ${stats.mean.toFixed(2)}${gate ? `, ${(100 * stats.kept).toFixed(0)}% at or above ${(threshold / 100).toFixed(2)}` : ''}` : ''}
              color={(i) => confidenceColors?.css[Math.min(255, Math.round(((i + 0.5) * 256) / CONFIDENCE_BINS))] ?? 'gray'}
              describe={(i) => `confidence ${(i / CONFIDENCE_BINS).toFixed(2)} to ${((i + 1) / CONFIDENCE_BINS).toFixed(2)}`}
              marker={gate ? threshold / 100 : null} />
          </div>
        </main>

        <aside className="flex w-72 shrink-0 flex-col gap-4 overflow-y-auto border-l border-border bg-background p-4">
          <Field label="Confidence head" hint={head && (
            <>
              {head.channels} input channels, error threshold {(100 * head.tau).toFixed(0)}%.
              {zeroFilled.length > 0 && (
                <span className="mt-1 block text-signal">
                  This head also reads {zeroFilled.map((g) => GROUP_NAMES[g] ?? g).join(' and ')}, which this source does not give. Those channels are zero here.
                </span>
              )}
              {head.groups.includes('radar') && !zeroFilled.includes('radar') && (
                <span className="mt-1 block">The radar channels come from the radar points of the clip.</span>
              )}
            </>
          )}>
            <Picker label="Confidence head" value={settings?.checkpoint ?? null} items={checkpointItems}
              placeholder="No checkpoint" onChange={(checkpoint) => change({ checkpoint })} />
          </Field>
          <Field label="Model input, short side" hint={head && settings && settings.short_side !== head.short_side
            ? `Faster, but the head trained at ${head.short_side} px.` : undefined}>
            <Picker label="Model input, short side" value={settings ? String(settings.short_side) : null}
              items={(options?.short_sides ?? []).map((s) => ({ value: String(s), label: `${s} px` }))}
              onChange={(v) => change({ short_side: Number(v) })} />
          </Field>
          <Field label="Precision">
            <Segmented label="Precision" value={settings?.precision ?? 'fp16'} onChange={(precision) => change({ precision })}
              items={[{ value: 'fp16', label: 'Half' }, { value: 'fp32', label: 'Full' }]} />
          </Field>
          <Field label="Video playback">
            <Segmented label="Video playback" value={settings?.pacing ?? 'realtime'} onChange={(pacing) => change({ pacing })}
              items={[{ value: 'realtime', label: 'Real time' }, { value: 'every', label: 'Every frame' }]} />
          </Field>
          <div className="flex items-center justify-between gap-3">
            <Label>Undo the class weight</Label>
            <Switch aria-label="Undo the class weight" checked={settings?.calibrated ?? true} onCheckedChange={(calibrated) => change({ calibrated })} />
          </div>

          <hr className="border-border" />

          <Field label="Depth colors">
            <Picker label="Depth colors" value={depthColors?.name ?? null} items={lutItems} onChange={setDepthLut} />
          </Field>
          <Field label="Confidence colors">
            <Picker label="Confidence colors" value={confidenceColors?.name ?? null} items={lutItems} onChange={setConfidenceLut} />
          </Field>
          <Field label={`Confidence over the source, ${blend}%`}>
            <Slider aria-label="Confidence over the source" value={[blend]} min={0} max={100} step={5}
              onValueChange={(v) => setBlend(Array.isArray(v) ? v[0] : v)} />
          </Field>

          <div className="flex items-center justify-between gap-3">
            <Label>Show radar points</Label>
            <Switch aria-label="Show radar points" checked={showRadar} onCheckedChange={setShowRadar} />
          </div>

          <hr className="border-border" />

          <div className="flex items-center justify-between gap-3">
            <Label>Drop low-confidence depth</Label>
            <Switch aria-label="Drop low-confidence depth" checked={gate} onCheckedChange={setGate} />
          </div>
          <Field label={`Keep cells at or above ${(threshold / 100).toFixed(2)}`}>
            <Slider aria-label="Confidence threshold" value={[threshold]} min={0} max={100} step={1}
              onValueChange={(v) => setThreshold(Array.isArray(v) ? v[0] : v)} />
          </Field>

          {frame && (
            <dl className="mt-auto grid grid-cols-[1fr_auto] gap-x-3 gap-y-0.5 pt-2 text-xs text-muted-foreground">
              <dt className="col-span-2 pb-1 text-foreground">Milliseconds per frame</dt>
              {STAGES.map((stage) => (
                <div key={stage} className="contents">
                  <dt>{stage === 'depth' ? 'Depth Anything V2' : stage}</dt>
                  <dd className="text-right text-foreground">{(frame.header.timing[stage] ?? 0).toFixed(1)}</dd>
                </div>
              ))}
            </dl>
          )}
        </aside>
      </div>
    </div>
  )
}
