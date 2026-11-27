"""A nuScenes scene as a video of one camera, with the radar points of every frame.

The video holds every image of the camera, keyframes and sweeps, at 12 fps.
Beside it goes `<video name>.radar.npz`: for each frame, the radar points
projected into the image as rows of (u, v, z, dt, sweep), as the cache holds
them. A keyframe takes the radar sweeps of its own sample, as the cache build
does, so its points equal the cache entry's. A frame between keyframes takes,
per radar, the sweep nearest to it in time. Both add the sweeps before it.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from confhead.items import PointFile, load_points
from confhead.nuscenes import RADAR_CHANNELS, NuScenes, read_radar

from .paths import VIDEO_DIR

CAMERA_FPS = 12.0
RADAR_SWEEPS = 5  # per radar, as in the training cache
MIN_DEPTH, MAX_DEPTH = 1.0, 80.0


def sidecar(video: Path) -> Path:
    return video.with_suffix(".radar.npz")


def load_radar(video: Path) -> list[np.ndarray] | None:
    """The (N, 5) radar points of each frame of a video; None when it has no radar file."""
    path = sidecar(video)
    if not path.is_file():
        return None
    with np.load(path) as data:
        points, starts = data["points"], data["starts"]
    return [points[a:b] for a, b in zip(starts[:-1], starts[1:])]


def _chain(nusc: NuScenes, first_token: str) -> list[dict]:
    out, sd = [], nusc.get("sample_data", first_token)
    while sd is not None:
        out.append(sd)
        sd = nusc.get("sample_data", sd["next"]) if sd["next"] else None
    return out


def write_clip(nusc: NuScenes, scene_name: str, camera: str) -> tuple[Path, int, int]:
    """Write the video and its radar file; the video path, its frame count, and the mean radar points per frame."""
    scene = nusc.scene(scene_name)
    first = nusc._keyframe_sd[scene.samples[0]]
    samples = set(scene.samples)
    frames = [sd for sd in _chain(nusc, first[camera]["token"]) if sd["sample_token"] in samples and nusc._on_disk(sd)]
    radars = {c: [sd for sd in _chain(nusc, first[c]["token"]) if sd["sample_token"] in samples]
              for c in RADAR_CHANNELS if c in first}
    times = {c: np.array([sd["timestamp"] for sd in sds]) for c, sds in radars.items()}

    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    out = VIDEO_DIR / f"nuscenes-{scene_name}-{camera}.mp4"
    writer, per_frame = None, []
    for cam_sd in frames:
        view = nusc._view(cam_sd)
        global_to_cam = np.linalg.inv(view.cam_to_global)
        files = []
        for channel, sds in radars.items():
            if cam_sd["is_key_frame"]:
                start = sds.index(nusc._keyframe_sd[cam_sd["sample_token"]][channel])
            else:
                start = int(np.abs(times[channel] - cam_sd["timestamp"]).argmin())
            kept = [sd for sd in sds[max(0, start - 4 * RADAR_SWEEPS):start + 1][::-1] if nusc._on_disk(sd)][:RADAR_SWEEPS]
            files += [PointFile(nusc.dataroot / sd["filename"], read_radar, global_to_cam @ nusc._sensor_to_global(sd),
                                (sd["timestamp"] - cam_sd["timestamp"]) / 1e6, i) for i, sd in enumerate(kept)]
        per_frame.append(load_points(tuple(files), view, MIN_DEPTH, MAX_DEPTH))
        image = cv2.imread(str(view.image_path))
        if writer is None:
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), CAMERA_FPS, (view.width, view.height))
        writer.write(image)
    if writer is None:
        raise FileNotFoundError(f"no {camera} image of {scene_name} is on disk")
    writer.release()
    starts = np.concatenate([[0], np.cumsum([len(p) for p in per_frame])])
    np.savez_compressed(sidecar(out), points=np.concatenate(per_frame).astype(np.float32), starts=starts)
    return out, len(frames), int(starts[-1] / len(frames))
