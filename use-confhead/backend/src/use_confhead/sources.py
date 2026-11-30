"""Frames from a camera or a video file, as OpenCV reads them (BGR, uint8).

A camera source keeps only its newest frame, so a slow reader gets the present
and never a backlog. A video source plays at the frame rate of the file and
skips the frames a slow reader has no time for, or gives every frame in order
when `pacing` is "every". A video starts again from its first frame at its end.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .nuscenes_clip import boxes_file, load_boxes, load_lidar, load_radar, sidecar
from .paths import VIDEO_DIR, VIDEO_SUFFIXES

PACINGS = ("realtime", "every")
DEFAULT_FPS = 30.0


class SourceError(RuntimeError):
    """A source that cannot be opened or read; the message says what to do."""


@dataclass
class Frame:
    image: np.ndarray  # (H, W, 3) BGR
    index: int  # position in the source, from 0
    time: float  # seconds from the start of the source
    radar: np.ndarray | None = None  # (N, 5) rows of (u, v, z, dt, sweep) in pixels of `image`, when the source has them
    boxes: np.ndarray | None = None  # (N, 6) rows of (track, x0, y0, x1, y1, distance), the box in pixels of `image`
    lidar: np.ndarray | None = None  # (N, 4) rows of (u, v, z, track) in pixels of `image`, the reference for scoring


@dataclass(frozen=True)
class VideoInfo:
    name: str
    width: int
    height: int
    fps: float
    frames: int
    radar: bool  # a radar file lies beside the video
    boxes: bool  # a file of vehicle boxes lies beside the video


def video_path(name: str) -> Path:
    path = VIDEO_DIR / name
    if path.parent != VIDEO_DIR or path.suffix.lower() not in VIDEO_SUFFIXES or not path.is_file():
        raise SourceError(f"no video {name!r} in {VIDEO_DIR}")
    return path


def probe_video(path: Path) -> VideoInfo | None:
    """The size, frame rate, and length of a video; None when OpenCV cannot open it."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None
        return VideoInfo(path.name, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                         cap.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), sidecar(path).is_file(), boxes_file(path).is_file())
    finally:
        cap.release()


def list_videos() -> list[VideoInfo]:
    paths = sorted(p for p in VIDEO_DIR.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES) if VIDEO_DIR.is_dir() else []
    return [info for info in map(probe_video, paths) if info is not None]


def list_cameras() -> list[dict]:
    """The cameras by OpenCV index, with a name where the system gives one.

    OpenCV has no camera list. On macOS it orders the cameras by their unique id,
    so the names of `system_profiler` in that order are the likely match.
    `use-confhead camera --index N` shows what an index really opens.
    """
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["system_profiler", "SPCameraDataType", "-json"], capture_output=True, timeout=10)
            cameras = sorted(json.loads(out.stdout)["SPCameraDataType"], key=lambda c: c.get("spcamera_unique-id", ""))
            if cameras:
                return [{"index": i, "name": c.get("_name", f"Camera {i}")} for i, c in enumerate(cameras)]
        except (OSError, subprocess.SubprocessError, ValueError, KeyError):
            pass
    return [{"index": 0, "name": "Camera 0"}]


class CameraSource:
    kind = "camera"

    def __init__(self, index: int = 0):
        self.index = index
        backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
        self._cap = cv2.VideoCapture(index, backend)
        if not self._cap.isOpened():
            self._cap.release()
            raise SourceError(f"camera {index} did not open. If macOS has not asked for camera access yet, run "
                              "`use-confhead camera` once in this terminal and allow it, then start again.")
        self.fps = self._cap.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS
        self.frames: int | None = None
        self.label = f"camera {index}"
        self.track_labels: list[str] = []
        self._cond = threading.Condition()
        self._latest: Frame | None = None
        self._taken = -1
        self._error: str | None = None
        self._closed = False
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._capture, name=f"camera-{index}", daemon=True)
        self._thread.start()

    def _capture(self) -> None:
        index = 0
        while not self._closed:
            ok, image = self._cap.read()
            with self._cond:
                if not ok:
                    self._error = f"camera {self.index} stopped giving frames"
                    self._cond.notify_all()
                    return
                self._latest = Frame(image, index, time.perf_counter() - self._t0)
                self._cond.notify_all()
            index += 1

    def read(self, timeout: float = 1.0) -> Frame | None:
        """The newest frame that this method has not returned yet; None when none came within `timeout`."""
        with self._cond:
            self._cond.wait_for(lambda: self._error or (self._latest and self._latest.index > self._taken), timeout)
            if self._error:
                raise SourceError(self._error)
            if self._latest is None or self._latest.index <= self._taken:
                return None
            self._taken = self._latest.index
            return self._latest

    def resume(self) -> None:
        pass

    def close(self) -> None:
        self._closed = True
        self._thread.join(timeout=2.0)
        self._cap.release()


class VideoSource:
    kind = "video"

    def __init__(self, path: Path, pacing: str = "realtime"):
        if pacing not in PACINGS:
            raise ValueError(f"pacing {pacing!r}: use one of {', '.join(PACINGS)}")
        self.path = path
        self.pacing = pacing
        self.label = path.name
        self._cap = cv2.VideoCapture(str(path))
        if not self._cap.isOpened():
            self._cap.release()
            raise SourceError(f"OpenCV cannot open {path}")
        self.fps = self._cap.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS
        self.frames: int | None = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
        self._next = 0  # index of the frame the next decode gives
        self._radar = load_radar(path)
        self._lidar = load_lidar(path)
        self._boxes, self.track_labels = load_boxes(path) or (None, [])
        self._t0 = time.perf_counter()

    def _rewind(self) -> None:
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._next = 0
        self._t0 = time.perf_counter()

    def resume(self) -> None:
        """Continue from the current frame after a pause, instead of jumping ahead by the time paused."""
        self._t0 = time.perf_counter() - self._next / self.fps

    def read(self, timeout: float = 1.0) -> Frame | None:
        if self.pacing == "realtime":
            due = int((time.perf_counter() - self._t0) * self.fps)
            if due < self._next:
                time.sleep(min(timeout, self._next / self.fps - (time.perf_counter() - self._t0)))
            while self._next < due:
                if not self._cap.grab():
                    self._rewind()
                    break
                self._next += 1
        ok, image = self._cap.read()
        if not ok:
            if self._next == 0:
                raise SourceError(f"{self.path.name} holds no frame that OpenCV can decode")
            self._rewind()
            return None
        self._next += 1
        index = self._next - 1
        radar = self._radar[index] if self._radar is not None and index < len(self._radar) else None
        boxes = self._boxes[index] if self._boxes is not None and index < len(self._boxes) else None
        lidar = self._lidar[index] if self._lidar is not None and index < len(self._lidar) else None
        return Frame(image, index, index / self.fps, radar, boxes, lidar)

    def close(self) -> None:
        self._cap.release()


def open_source(spec: dict, pacing: str = "realtime") -> CameraSource | VideoSource:
    """`{"kind": "camera", "index": 0}` or `{"kind": "video", "name": "clip.mp4"}`."""
    kind = spec.get("kind")
    if kind == "camera":
        return CameraSource(int(spec.get("index", 0)))
    if kind == "video":
        return VideoSource(video_path(str(spec.get("name", ""))), pacing)
    raise SourceError(f"source kind {kind!r}: use camera or video")
