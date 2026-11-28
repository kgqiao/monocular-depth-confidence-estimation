"""The worker: one thread that owns the model and the source, and publishes each frame.

Other threads only state what they want: a source, settings, a pause. The
worker thread brings the model and the source in line with that between two
frames, so the model is used from one thread only. Listeners get a status dict
when the state changes, and the bytes of a frame message per frame.

A frame message is a little-endian uint32 with the length of a JSON header,
the header, then the parts the header lists in `parts`, in order:

    rgb         JPEG of the frame at the model input size
    depth       w * h bytes, 255 nearest
    confidence  gw * gh bytes, 255 for a p_error of 0
    depth_grid  gw * gh bytes, the depth averaged over each grid cell
    radar       float32 triples (u, v, z) of the radar points the head used, u and v as fractions of the frame
    box_stats   float32, per box of the header's `boxes`: the disparity sum per confidence bin, then the pixel count per bin
"""

from __future__ import annotations

import json
import logging
import struct
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

import cv2
import numpy as np

from .assets import DEFAULT_RUN, LocalRun, local_runs
from .model import PRECISIONS, SCORE_COLUMNS, FrameResult, HeadInfo, Pipeline
from .sources import PACINGS, Frame, open_source

log = logging.getLogger("use_confhead.engine")

SHORT_SIDES = (518, 448, 392, 336, 280)
JPEG_QUALITY = 85
FPS_SMOOTHING = 0.9
IDLE_WAIT = 0.25

Listener = Callable[[dict | bytes], None]


@dataclass(frozen=True)
class Settings:
    checkpoint: str | None = None  # a run folder of the checkpoint folder
    precision: str = "fp16"
    short_side: int = SHORT_SIDES[0]
    calibrated: bool = True
    pacing: str = "realtime"

    def validated(self) -> Settings:
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision {self.precision!r}: use one of {', '.join(PRECISIONS)}")
        if self.short_side not in SHORT_SIDES:
            raise ValueError(f"short_side {self.short_side!r}: use one of {', '.join(map(str, SHORT_SIDES))}")
        if self.pacing not in PACINGS:
            raise ValueError(f"pacing {self.pacing!r}: use one of {', '.join(PACINGS)}")
        if self.checkpoint is not None and self.checkpoint not in {r.name for r in local_runs()}:
            raise ValueError(f"no checkpoint {self.checkpoint!r}; run `use-confhead fetch head {self.checkpoint}`")
        return self


def default_checkpoint() -> str | None:
    names = [r.name for r in local_runs()]
    return DEFAULT_RUN if DEFAULT_RUN in names else (names[0] if names else None)


def encode_frame(result: FrameResult, frame: Frame, header: dict) -> bytes:
    ok, jpeg = cv2.imencode(".jpg", np.ascontiguousarray(result.rgb[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError("OpenCV could not encode the frame as JPEG")
    parts = {"rgb": jpeg.tobytes(), "depth": result.depth.tobytes(), "confidence": result.confidence.tobytes(),
             "depth_grid": result.depth_grid.tobytes(),
             "radar": b"" if result.radar is None else result.radar.astype("<f4").tobytes(),
             "box_stats": b"" if result.box_stats is None else result.box_stats.astype("<f4").tobytes()}
    height, width = frame.image.shape[:2]
    boxes = [] if frame.boxes is None or result.box_stats is None else [
        {"track": int(b[0]), "box": [round(float(v), 4) for v in (b[1] / width, b[2] / height, b[3] / width, b[4] / height)],
         "distance": round(float(b[5]), 2),
         **{k: None if np.isnan(v) else round(float(v), 4) for k, v in zip(SCORE_COLUMNS, score)}}
        for b, score in zip(frame.boxes, result.box_scores)]
    h, w = result.depth.shape
    gh, gw = result.confidence.shape
    head = json.dumps({
        "type": "frame", "size": [w, h], "grid": [gw, gh], "parts": [[k, len(v)] for k, v in parts.items()],
        "frame": {"index": frame.index, "time": round(frame.time, 3)},
        "disparity_range": [round(v, 4) for v in result.disparity_range],
        "zero_filled": list(result.zero_filled), "boxes": boxes, **header,
    }).encode()
    return b"".join([struct.pack("<I", len(head)), head, *parts.values()])


class Engine:
    def __init__(self, device: str = "auto", settings: Settings | None = None):
        self._device = device
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._settings = settings or Settings(checkpoint=default_checkpoint())
        self._source_spec: dict | None = None
        self._paused = False
        self._listeners: set[Listener] = set()
        self._status: dict = {"type": "status", "state": "loading", "error": None, "device": None, "head": None,
                              "source": None, "settings": asdict(self._settings)}
        self._stopping = False
        self._thread = threading.Thread(target=self._run, name="engine", daemon=True)

    # ----- called from any thread --------------------------------------------

    def start(self) -> None:
        self._thread.start()

    def shutdown(self) -> None:
        self._stopping = True
        self._wake.set()
        self._thread.join(timeout=10.0)

    def subscribe(self, listener: Listener) -> None:
        with self._lock:
            self._listeners.add(listener)

    def unsubscribe(self, listener: Listener) -> None:
        with self._lock:
            self._listeners.discard(listener)

    def status(self) -> dict:
        with self._lock:
            return dict(self._status)

    def update_settings(self, **changes) -> Settings:
        with self._lock:
            self._settings = replace(self._settings, **changes).validated()
            settings = self._settings
        self._wake.set()
        return settings

    def set_source(self, spec: dict | None) -> None:
        """Open a source and run, or stop with None. Opening the source that runs already starts it again."""
        with self._lock:
            self._source_spec = None if spec is None else {**spec, "token": time.monotonic_ns()}
            self._paused = False
        self._wake.set()

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = paused
        self._wake.set()

    # ----- the worker thread -------------------------------------------------

    def _publish(self, message: dict | bytes) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener(message)
            except Exception:
                log.exception("a listener failed")

    def _set_status(self, **changes) -> None:
        with self._lock:
            status = {**self._status, **changes, "settings": asdict(self._settings)}
            changed = status != self._status
            self._status = status
        if changed:
            self._publish(dict(status))

    def _load(self, pipeline: Pipeline, settings: Settings) -> tuple[HeadInfo | None, str | None]:
        if settings.checkpoint is None:
            return None, "No checkpoint in the app data. Run `use-confhead setup`."
        self._set_status(state="loading", error=None)
        try:
            run = next(r for r in local_runs() if r.name == settings.checkpoint)
            return pipeline.load(run, settings.precision), None
        except StopIteration:
            return None, f"The checkpoint {settings.checkpoint} is no longer in the app data."
        except Exception as e:
            log.exception("loading %s failed", settings.checkpoint)
            return None, f"Loading {settings.checkpoint} failed: {e}"

    def _run(self) -> None:
        pipeline = Pipeline(self._device)
        self._set_status(device=str(pipeline.device))
        head: HeadInfo | None = None
        loaded: tuple | None = None
        source = None
        opened: dict | None = None
        was_paused = False
        seq, fps, last = 0, 0.0, None

        def close_source() -> None:
            nonlocal source
            if source is not None:
                source.close()
                source = None

        try:
            while not self._stopping:
                with self._lock:
                    settings, spec, paused = self._settings, self._source_spec, self._paused
                error: str | None = None

                if (settings.checkpoint, settings.precision) != loaded:
                    loaded = (settings.checkpoint, settings.precision)
                    head, error = self._load(pipeline, settings)
                    self._set_status(head=head.to_dict() if head else None, error=error)

                if spec != opened:
                    close_source()
                    opened = spec
                    fps, last = 0.0, None
                    pipeline.reset()
                    if spec is not None:
                        try:
                            if head is None:
                                raise RuntimeError("no checkpoint is loaded")
                            source = open_source(spec, settings.pacing)
                        except Exception as e:
                            error = f"The source did not start: {e}"
                            with self._lock:
                                if self._source_spec == spec:
                                    self._source_spec = opened = None
                    described = None if source is None else {
                        "kind": source.kind, "label": source.label, "fps": round(source.fps, 2), "frames": source.frames,
                        "tracks": source.track_labels,
                        **{k: v for k, v in spec.items() if k != "token"}}
                    self._set_status(source=described, **({"error": error} if error or spec is not None else {}))

                if source is not None and getattr(source, "pacing", settings.pacing) != settings.pacing:
                    source.pacing = settings.pacing
                    source.resume()

                running = source is not None and head is not None and not paused
                self._set_status(state="running" if running else "paused" if source is not None else "idle")
                if not running:
                    was_paused = source is not None
                    self._wake.wait(IDLE_WAIT)
                    self._wake.clear()
                    continue
                if was_paused:
                    source.resume()
                    was_paused, last = False, None

                try:
                    t0 = time.perf_counter()
                    frame = source.read()
                    if frame is None:
                        continue
                    t1 = time.perf_counter()
                    result = pipeline.infer(frame.image, settings.short_side, settings.calibrated, frame.radar, frame.boxes, frame.lidar)
                    t2 = time.perf_counter()
                    if last is not None:
                        rate = 1.0 / max(t2 - last, 1e-6)
                        fps = rate if fps == 0.0 else FPS_SMOOTHING * fps + (1 - FPS_SMOOTHING) * rate
                    last = t2
                    seq += 1
                    timing = {"capture": (t1 - t0) * 1e3, **result.timing}
                    self._publish(encode_frame(result, frame, {
                        "seq": seq, "fps": round(fps, 2), "timing": {k: round(v, 2) for k, v in timing.items()}}))
                except Exception as e:
                    log.exception("the stream stopped")
                    close_source()
                    with self._lock:
                        self._source_spec = opened = None
                    self._set_status(source=None, state="idle", error=f"The stream stopped: {e}")
        finally:
            close_source()
