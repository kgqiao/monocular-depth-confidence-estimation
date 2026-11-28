import type { Status } from './api'

export interface FrameHeader {
  seq: number
  size: [number, number]
  grid: [number, number]
  parts: [string, number][]
  frame: { index: number; time: number }
  fps: number
  timing: Record<string, number>
  zero_filled: string[]
  /** The vehicles in view: the track number, the box as fractions of the frame (x0, y0, x1, y1), the true distance in meters. */
  boxes: {
    track: number
    box: [number, number, number, number]
    distance: number
    /** Mean confidence over the middle of the box. */
    confidence: number
    /** Median relative error of the depth at the lidar points on the vehicle; null without lidar on it. */
    error: number | null
    predicted: number | null
    truth: number | null
  }[]
}

export interface Frame {
  header: FrameHeader
  rgb: ImageBitmap
  depth: Uint8Array
  confidence: Uint8Array
  depthGrid: Uint8Array
  /** Triples of (u, v, z): the radar points the head used, u and v as fractions of the frame. */
  radar: Float32Array
  /** Per box: the disparity sum per confidence bin, then the pixel count per bin. */
  boxStats: Float32Array
}

type Listener = () => void

/** The socket to the backend. It keeps the newest status and the newest decoded frame, and connects again when the socket closes. */
export class Stream {
  status: Status | null = null
  frame: Frame | null = null
  connected = false
  private listeners = new Set<Listener>()
  private socket: WebSocket | null = null
  private closed = false
  private newest = 0

  subscribe = (listener: Listener) => {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }

  getStatus = () => this.status
  getFrame = () => this.frame
  getConnected = () => this.connected

  private emit() {
    this.listeners.forEach((l) => l())
  }

  connect() {
    this.closed = false
    const protocol = location.protocol === 'https:' ? 'wss' : 'ws'
    const socket = new WebSocket(`${protocol}://${location.host}/ws`)
    socket.binaryType = 'arraybuffer'
    this.socket = socket
    socket.onopen = () => {
      this.connected = true
      this.emit()
    }
    socket.onmessage = (event) => {
      if (typeof event.data === 'string') {
        this.status = JSON.parse(event.data)
        this.emit()
      } else {
        void this.decode(event.data as ArrayBuffer)
      }
    }
    socket.onclose = () => {
      this.connected = false
      this.emit()
      if (!this.closed) setTimeout(() => this.connect(), 1000)
    }
  }

  close() {
    this.closed = true
    this.socket?.close()
  }

  private async decode(buffer: ArrayBuffer) {
    const headerLength = new DataView(buffer).getUint32(0, true)
    const header: FrameHeader = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, headerLength)))
    const parts: Record<string, Uint8Array> = {}
    let offset = 4 + headerLength
    for (const [name, size] of header.parts) {
      parts[name] = new Uint8Array(buffer, offset, size)
      offset += size
    }
    const rgb = await createImageBitmap(new Blob([parts.rgb as BlobPart], { type: 'image/jpeg' }))
    if (header.seq < this.newest) {
      rgb.close()
      return
    }
    this.newest = header.seq
    this.frame?.rgb.close()
    this.frame = { header, rgb, depth: parts.depth, confidence: parts.confidence, depthGrid: parts.depth_grid,
      radar: new Float32Array(parts.radar.slice().buffer),
      boxStats: new Float32Array(parts.box_stats.slice().buffer) }
    this.emit()
  }
}
