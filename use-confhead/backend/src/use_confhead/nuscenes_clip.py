"""A nuScenes scene as a video of one camera, with the radar points of every frame.

The video holds every image of the camera, keyframes and sweeps, at 12 fps.
Beside it goes `<video name>.radar.npz`: for each frame, the radar points
projected into the image as rows of (u, v, z, dt, sweep), as the cache holds
them. A keyframe takes the radar sweeps of its own sample, as the cache build
does, so its points equal the cache entry's. A frame between keyframes takes,
per radar, the sweep nearest to it in time. Both add the sweeps before it.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from confhead.geometry import quat_to_mat
from confhead.items import PointFile, load_points
from confhead.geometry import apply
from confhead.nuscenes import LIDAR_CHANNEL, RADAR_CHANNELS, NuScenes, read_lidar, read_radar

from .paths import VIDEO_DIR

CAMERA_FPS = 12.0
RADAR_SWEEPS = 5  # per radar, as in the training cache
MIN_DEPTH, MAX_DEPTH = 1.0, 80.0
BOX_CATEGORY = "vehicle."
BOX_MIN_VISIBILITY = 2  # of 4: at least 40 % of the object is visible from the cameras
BOX_MIN_SIDE = 24  # pixels of the original image
BOX_MIN_INSIDE = 0.5  # share of the projected box that lies inside the image
BOX_COLUMNS = ("track", "x0", "y0", "x1", "y1", "distance")


def sidecar(video: Path) -> Path:
    return video.with_suffix(".radar.npz")


def boxes_file(video: Path) -> Path:
    return video.with_suffix(".boxes.npz")


def load_boxes(video: Path) -> tuple[list[np.ndarray], list[str]] | None:
    """Per frame, (N, 6) rows of BOX_COLUMNS with the box in pixels of the image; and the label of each track."""
    path = boxes_file(video)
    if not path.is_file():
        return None
    with np.load(path) as data:
        boxes, starts, labels = data["boxes"], data["starts"], [str(x) for x in data["labels"]]
    return [boxes[a:b] for a, b in zip(starts[:-1], starts[1:])], labels


class Annotations:
    """The vehicle annotations of one scene, and each vehicle's pose at any time between its keyframes."""

    def __init__(self, nusc: NuScenes, scene_samples: tuple[str, ...]):
        tables = nusc.dataroot / nusc.version
        category = {c["token"]: c["name"] for c in json.loads((tables / "category.json").read_text())}
        kind = {i["token"]: category[i["category_token"]] for i in json.loads((tables / "instance.json").read_text())}
        time = {t: nusc.get("sample", t)["timestamp"] for t in scene_samples}
        self.tracks: dict[str, list[tuple[int, dict]]] = {}
        for a in json.loads((tables / "sample_annotation.json").read_text()):
            if a["sample_token"] in time and kind[a["instance_token"]].startswith(BOX_CATEGORY):
                self.tracks.setdefault(a["instance_token"], []).append((time[a["sample_token"]], a))
        for track in self.tracks.values():
            track.sort(key=lambda p: p[0])
        counts: dict[str, int] = {}
        self.labels = []
        for token in self.tracks:
            name = kind[token].split(".")[-1]
            counts[name] = counts.get(name, 0) + 1
            self.labels.append(f"{name} {counts[name]}")

    def poses(self, timestamp: int):
        """(track number, box-to-global (4, 4), size (w, l, h)) of each vehicle annotated around `timestamp`."""
        for number, track in enumerate(self.tracks.values()):
            times = [t for t, _ in track]
            i = int(np.searchsorted(times, timestamp))
            before, after = (track[i - 1] if i > 0 else None), (track[i] if i < len(track) else None)
            if before is None or after is None:
                continue
            (t0, a), (t1, b) = before, after
            if a["next"] != b["token"] or min(int(a["visibility_token"]), int(b["visibility_token"])) < BOX_MIN_VISIBILITY:
                continue
            k = (timestamp - t0) / (t1 - t0)
            qa, qb = np.array(a["rotation"]), np.array(b["rotation"])
            q = (1 - k) * qa + k * (qb if qa @ qb >= 0 else -qb)
            m = np.eye(4)
            m[:3, :3] = quat_to_mat(q / np.linalg.norm(q))
            m[:3, 3] = (1 - k) * np.array(a["translation"]) + k * np.array(b["translation"])
            yield number, m, a["size"]


def project_box(box_to_cam: np.ndarray, size, K: np.ndarray, width: int, height: int) -> tuple[float, ...] | None:
    """(x0, y0, x1, y1, distance) of a 3D box in the image; None when too little of it is in view."""
    w, l, h = size
    corners = np.array([[sx * l / 2, sy * w / 2, sz * h / 2, 1.0] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    cam = corners @ box_to_cam.T
    distance = float(box_to_cam[2, 3])
    if distance < MIN_DEPTH or cam[:, 2].min() <= 0.1:
        return None
    u = K[0, 0] * cam[:, 0] / cam[:, 2] + K[0, 2]
    v = K[1, 1] * cam[:, 1] / cam[:, 2] + K[1, 2]
    full = (u.min(), v.min(), u.max(), v.max())
    x0, y0, x1, y1 = max(full[0], 0.0), max(full[1], 0.0), min(full[2], float(width)), min(full[3], float(height))
    if x1 - x0 < BOX_MIN_SIDE or y1 - y0 < BOX_MIN_SIDE:
        return None
    if (x1 - x0) * (y1 - y0) < BOX_MIN_INSIDE * (full[2] - full[0]) * (full[3] - full[1]):
        return None
    return x0, y0, x1, y1, distance


def lidar_file(video: Path) -> Path:
    return video.with_suffix(".lidar.npz")


def load_lidar(video: Path) -> list[np.ndarray] | None:
    """Per frame, (N, 4) rows of (u, v, z, track) in pixels of the image; None when the video has no lidar file."""
    path = lidar_file(video)
    if not path.is_file():
        return None
    with np.load(path) as data:
        points, starts = data["points"], data["starts"]
    return [points[a:b] for a, b in zip(starts[:-1], starts[1:])]


def lidar_in_view(points_global: np.ndarray, global_to_cam: np.ndarray, K: np.ndarray, width: int, height: int,
                  poses: list) -> np.ndarray:
    """(N, 4) rows of (u, v, z, track) of the lidar points inside the image; track -1 outside every vehicle box."""
    track = np.full(len(points_global), -1.0)
    for number, box_to_global, (w, l, h) in poses:
        local = apply(np.linalg.inv(box_to_global), points_global)
        track[(np.abs(local[:, 0]) < l / 2) & (np.abs(local[:, 1]) < w / 2) & (np.abs(local[:, 2]) < h / 2)] = number
    cam = apply(global_to_cam, points_global)
    ok = (cam[:, 2] > MIN_DEPTH) & (cam[:, 2] < MAX_DEPTH)
    cam, track = cam[ok], track[ok]
    u = K[0, 0] * cam[:, 0] / cam[:, 2] + K[0, 2]
    v = K[1, 1] * cam[:, 1] / cam[:, 2] + K[1, 2]
    ok = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return np.stack([u[ok], v[ok], cam[ok, 2], track[ok]], axis=1).astype(np.float32)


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


def write_clip(nusc: NuScenes, scene_name: str, camera: str) -> tuple[Path, int, int, int]:
    """Write the video, its radar file, and its boxes file.

    Returns the video path, its frame count, the mean radar points per frame, and the number of vehicle tracks in view.
    """
    scene = nusc.scene(scene_name)
    first = nusc._keyframe_sd[scene.samples[0]]
    samples = set(scene.samples)
    frames = [sd for sd in _chain(nusc, first[camera]["token"]) if sd["sample_token"] in samples and nusc._on_disk(sd)]
    radars = {c: [sd for sd in _chain(nusc, first[c]["token"]) if sd["sample_token"] in samples]
              for c in RADAR_CHANNELS if c in first}
    times = {c: np.array([sd["timestamp"] for sd in sds]) for c, sds in radars.items()}
    sweeps = [sd for sd in _chain(nusc, first[LIDAR_CHANNEL]["token"]) if sd["sample_token"] in samples and nusc._on_disk(sd)]
    sweep_times = np.array([sd["timestamp"] for sd in sweeps])

    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    out = VIDEO_DIR / f"nuscenes-{scene_name}-{camera}.mp4"
    annotations = Annotations(nusc, scene.samples)
    writer, per_frame, boxes, lidar = None, [], [], []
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
        poses = list(annotations.poses(cam_sd["timestamp"]))
        sweep = sweeps[int(np.abs(sweep_times - cam_sd["timestamp"]).argmin())]
        lidar.append(lidar_in_view(apply(nusc._sensor_to_global(sweep), read_lidar(nusc.dataroot / sweep["filename"])),
                                   global_to_cam, view.K, view.width, view.height, poses))
        rows = []
        for number, box_to_global, size in poses:
            box = project_box(global_to_cam @ box_to_global, size, view.K, view.width, view.height)
            if box is not None:
                rows.append((number, *box))
        boxes.append(np.array(rows, dtype=np.float32).reshape(-1, len(BOX_COLUMNS)))
        image = cv2.imread(str(view.image_path))
        if writer is None:
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), CAMERA_FPS, (view.width, view.height))
        writer.write(image)
    if writer is None:
        raise FileNotFoundError(f"no {camera} image of {scene_name} is on disk")
    writer.release()
    starts = np.concatenate([[0], np.cumsum([len(p) for p in per_frame])])
    np.savez_compressed(sidecar(out), points=np.concatenate(per_frame).astype(np.float32), starts=starts)
    lidar_starts = np.concatenate([[0], np.cumsum([len(p) for p in lidar])])
    np.savez_compressed(lidar_file(out), points=np.concatenate(lidar), starts=lidar_starts)
    box_starts = np.concatenate([[0], np.cumsum([len(b) for b in boxes])])
    all_boxes = np.concatenate(boxes)
    np.savez_compressed(boxes_file(out), boxes=all_boxes, starts=box_starts, labels=np.array(annotations.labels))
    return out, len(frames), int(starts[-1] / len(frames)), len(np.unique(all_boxes[:, 0]))
