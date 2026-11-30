"""One RGB frame -> the depth of Depth Anything V2 and the confidence of a head.

The frame goes through the steps of the cache build: the same resize and
normalization, the same decoder tap, and the same area average onto the grid.
The head then reads the channel groups of its training. A camera or a video
file gives the decoder features and the depth. It gives no temporal spread,
which needs camera poses and a metric fit, and no radar. Those channels are
filled with zeros and named in `FrameResult.zero_filled`.

A frame that comes with radar points gets the radar channels of the training:
the disparity is fitted to the inverse depth of the points, and the residual
of that fit at each point goes onto the grid. A head whose radar residual
uses the lidar fit gets zeros, because a video carries no lidar.

Two changes make Depth Anything faster on Apple GPUs, and neither changes the
method. Attention runs through `scaled_dot_product_attention`, which gives the
output of the vendored attention to 1e-5. "fp16" runs the model with half
precision weights, which changes the disparity in the third decimal place.

For each vehicle box of a frame, `box_stats` sums the disparity of the box's
pixels by the confidence of their grid cell, in CONFIDENCE_BINS bins. The mean
disparity of the pixels at or above any confidence threshold follows from
those sums, so the UI moves the threshold without a new inference.

When a frame also comes with lidar points, each vehicle gets a score against
them, in `box_scores`. The disparity is fitted to the inverse depth of all the
lidar points of the frame, as the training labels do. The error of a vehicle
is the median relative error of that metric depth at the lidar points on the
vehicle. Its confidence is the mean over the middle of its box, because the
rim of a box is mostly background.

Depth is the model's disparity: relative inverse depth, larger for nearer
surfaces. For display it is scaled to 0..255 between its 1st and 99th
percentile, which are smoothed over frames so that the colors do not flicker.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from confhead.cache.build import resize, with_disparity
from confhead.dataset import radar_channels
from confhead.depth import IMAGENET_MEAN, IMAGENET_STD, PATCH, FrozenDepthAnything, input_size, pick_device, tap_channels
from confhead.depth_anything_v2.dinov2_layers.attention import MemEffAttention
from confhead.geometry import fit_scale_shift
from confhead.head import load_head
from confhead.items import fit_to_points
from PIL import Image

from .assets import LocalRun, da2_path

GROUPS = ("features", "depth", "temporal", "radar")
LIVE_GROUPS = ("features", "depth")
PRECISIONS = ("fp32", "fp16")
RANGE_PERCENTILES = (1.0, 99.0)
RANGE_SMOOTHING = 0.9
CONFIDENCE_BINS = 100
BOX_CORE = 0.6  # the share of a box, per side and centered, that gives the confidence of its vehicle
MIN_VEHICLE_POINTS = 5
SCORE_COLUMNS = ("confidence", "error", "predicted", "truth")
MIN_FIT_POINTS = 20  # temporal.min_fit_points of the training cache, which the radar fit uses too


@dataclass(frozen=True)
class HeadInfo:
    name: str
    channels: int
    groups: tuple[str, ...]
    zero_filled: tuple[str, ...]  # groups of the head that a source without radar points cannot give
    radar_align: str | None  # the fit behind the radar residual, for a head that reads radar
    tau: float
    pos_weight: float
    encoder: str
    tap: str
    short_side: int  # of the training cache
    patch_multiple: int  # grid cells per 14 px patch, per side
    dev_loss: float | None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FrameResult:
    rgb: np.ndarray  # (h, w, 3) uint8, the frame at the model input size
    depth: np.ndarray  # (h, w) uint8, 255 nearest
    confidence: np.ndarray  # (gh, gw) uint8, 255 for a p_error of 0
    depth_grid: np.ndarray  # (gh, gw) uint8, the depth averaged over each grid cell
    disparity_range: tuple[float, float]  # the disparities shown as 0 and 255
    timing: dict[str, float]  # milliseconds per stage
    zero_filled: tuple[str, ...]  # groups of the head that this frame filled with zeros
    box_stats: np.ndarray | None  # (N, 2, CONFIDENCE_BINS): per box, the disparity sum and the pixel count per bin
    box_scores: np.ndarray | None  # (N, 4) rows of SCORE_COLUMNS; error and the two distances are NaN without lidar on the vehicle
    radar: np.ndarray | None  # (N, 3) rows of (u, v, z) with u and v as fractions of the frame, when the head used them


def describe(run: LocalRun) -> HeadInfo:
    """The settings of a checkpoint, read from the file without building a model."""
    fields = torch.load(run.path, map_location="cpu")
    inputs, model, grid = fields["inputs"], fields["cache"]["model"], fields["cache"]["grid"]
    groups = tuple(g for g in GROUPS if inputs[g])
    history = fields.get("history") or []
    return HeadInfo(
        name=run.name, channels=fields["in_channels"], groups=groups,
        zero_filled=tuple(g for g in groups if g not in LIVE_GROUPS),
        radar_align=inputs["radar_cfg"]["align"] if inputs["radar"] else None,
        tau=inputs["labels"]["tau"], pos_weight=float(fields.get("pos_weight") or 1.0),
        encoder=model["encoder"], tap=model["tap"], short_side=model["short_side"],
        patch_multiple=min(grid) // (model["short_side"] // PATCH),
        dev_loss=min(h["dev_loss"] for h in history) if history else None,
    )


def _fused_attention(self: MemEffAttention, x: torch.Tensor, attn_bias=None) -> torch.Tensor:
    B, N, C = x.shape
    q, k, v = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
    return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C))


MemEffAttention.forward = _fused_attention


def box_stats(disparity: np.ndarray, confidence: np.ndarray, boxes: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    """disparity (h, w), confidence (gh, gw) in 0..1, boxes (N, 4) of x0, y0, x1, y1 in pixels of the image.

    Returns (N, 2, CONFIDENCE_BINS) float32: the disparity sum and the pixel count of each box per confidence bin.
    """
    h, w = disparity.shape
    gh, gw = confidence.shape
    bins = np.minimum((confidence * CONFIDENCE_BINS).astype(np.int64), CONFIDENCE_BINS - 1)
    rows, cols = np.arange(h) * gh // h, np.arange(w) * gw // w
    out = np.zeros((len(boxes), 2, CONFIDENCE_BINS), dtype=np.float32)
    sx, sy = w / image_size[0], h / image_size[1]
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        c0, c1 = int(np.floor(x0 * sx)), max(int(np.ceil(x1 * sx)), int(np.floor(x0 * sx)) + 1)
        r0, r1 = int(np.floor(y0 * sy)), max(int(np.ceil(y1 * sy)), int(np.floor(y0 * sy)) + 1)
        c0, c1, r0, r1 = max(c0, 0), min(c1, w), max(r0, 0), min(r1, h)
        if c0 >= c1 or r0 >= r1:
            continue
        box_bins = bins[np.ix_(rows[r0:r1], cols[c0:c1])].ravel()
        out[i, 0] = np.bincount(box_bins, weights=disparity[r0:r1, c0:c1].ravel(), minlength=CONFIDENCE_BINS)
        out[i, 1] = np.bincount(box_bins, minlength=CONFIDENCE_BINS)
    return out


def box_scores(disparity: np.ndarray, confidence: np.ndarray, boxes: np.ndarray, lidar: np.ndarray | None,
               image_size: tuple[int, int]) -> np.ndarray:
    """(N, 4) rows of SCORE_COLUMNS for boxes (N, 6) of (track, x0, y0, x1, y1, distance).

    The error and the distances in meters are NaN when the frame has no lidar fit or the vehicle has too few points.
    """
    gh, gw = confidence.shape
    out = np.full((len(boxes), len(SCORE_COLUMNS)), np.nan, dtype=np.float32)
    points = fit = None
    if lidar is not None and len(lidar):
        points = with_disparity(lidar, disparity, image_size)  # u, v, z, track, disparity
        fit = fit_scale_shift(points[:, 4], 1.0 / points[:, 2], MIN_FIT_POINTS)
    margin = (1 - BOX_CORE) / 2
    for i, (track, x0, y0, x1, y1, _) in enumerate(boxes):
        cx0, cx1 = x0 + margin * (x1 - x0), x1 - margin * (x1 - x0)
        cy0, cy1 = y0 + margin * (y1 - y0), y1 - margin * (y1 - y0)
        c0, r0 = int(cx0 / image_size[0] * gw), int(cy0 / image_size[1] * gh)
        c1, r1 = max(int(np.ceil(cx1 / image_size[0] * gw)), c0 + 1), max(int(np.ceil(cy1 / image_size[1] * gh)), r0 + 1)
        out[i, 0] = confidence[r0:r1, c0:c1].mean()
        if fit is None:
            continue
        on = points[points[:, 3] == track]
        if len(on) < MIN_VEHICLE_POINTS:
            continue
        predicted = fit.depth(on[:, 4].astype(np.float64), 1.0, 80.0)
        out[i, 1:] = np.median(np.abs(predicted - on[:, 2]) / on[:, 2]), np.median(predicted), np.median(on[:, 2])
    return out


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


class Pipeline:
    """`Pipeline().load(run)`, then `infer(frame)` per frame. All calls must come from one thread."""

    def __init__(self, device: str = "auto"):
        self.device = pick_device(device)
        self.info: HeadInfo | None = None
        self.precision = "fp32"
        self._da2: FrozenDepthAnything | None = None
        self._da2_key: tuple[str, str] | None = None
        self._head = None
        self._inputs = None
        self._range: tuple[float, float] | None = None
        self._mean = torch.from_numpy(IMAGENET_MEAN).to(self.device).view(3, 1, 1)
        self._std = torch.from_numpy(IMAGENET_STD).to(self.device).view(3, 1, 1)

    def load(self, run: LocalRun, precision: str = "fp32") -> HeadInfo:
        if precision not in PRECISIONS:
            raise ValueError(f"precision {precision!r}: use one of {', '.join(PRECISIONS)}")
        info = describe(run)
        head, inputs, fields = load_head(run.path, self.device)
        names = inputs.channel_names(tap_channels(info.encoder, info.tap))
        if names != fields["channels"]:
            raise ValueError(f"{run.name}: the checkpoint lists {len(fields['channels'])} channels, but its inputs "
                             f"build {len(names)}; it comes from another version of confhead")
        if (info.encoder, info.tap) != self._da2_key:
            checkpoint = da2_path(info.encoder)
            if not checkpoint.is_file():
                raise FileNotFoundError(f"{checkpoint} does not exist; run `use-confhead fetch da2 --encoder {info.encoder}`")
            self._da2 = FrozenDepthAnything(checkpoint, info.encoder, info.tap, str(self.device))
            self._da2_key = (info.encoder, info.tap)
        self._da2.model.half() if precision == "fp16" else self._da2.model.float()
        self.precision = precision
        self._head, self._inputs, self.info = head, inputs, info
        return info

    def reset(self) -> None:
        """Forget the display range, for a new source."""
        self._range = None

    def _display_range(self, grid: torch.Tensor) -> tuple[float, float]:
        lo, hi = (float(v) for v in np.percentile(grid.cpu().numpy(), RANGE_PERCENTILES))
        if self._range is not None:
            k = RANGE_SMOOTHING
            lo, hi = k * self._range[0] + (1 - k) * lo, k * self._range[1] + (1 - k) * hi
        self._range = (lo, hi)
        return lo, hi

    def _radar_channels(self, radar: np.ndarray | None, disparity: torch.Tensor, image_size: tuple[int, int],
                        grid_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray] | None:
        """The radar residual and validity of the training, or None when this frame cannot give them."""
        cfg = self._inputs.radar_cfg
        if radar is None or len(radar) == 0 or cfg.align != "radar":
            return None
        points = with_disparity(radar, disparity.cpu().numpy(), image_size)
        fit = fit_to_points(points, MIN_FIT_POINTS)
        if fit is None:
            return None
        meta = {"grid_size": list(grid_size), "image": {"width": image_size[0], "height": image_size[1]},
                "fit_radar": fit.to_dict()}
        return radar_channels(meta, {"radar": points}, cfg)

    @torch.inference_mode()
    def infer(self, frame_bgr: np.ndarray, short_side: int | None = None, calibrated: bool = True,
              radar: np.ndarray | None = None, boxes: np.ndarray | None = None,
              lidar: np.ndarray | None = None) -> FrameResult:
        """frame_bgr: (H, W, 3) uint8 as OpenCV reads it. short_side: the model input size, None for the trained one.

        radar: (N, 5) rows of (u, v, z, dt, sweep) in pixels of the frame, for the radar channels.
        boxes: (N, 6) rows of (track, x0, y0, x1, y1, distance), the box in pixels of the frame, for `box_stats`.
        lidar: (N, 4) rows of (u, v, z, track) in pixels of the frame, for `box_scores`.
        calibrated: subtract log(pos_weight) from the logit, which undoes the class weight of the training loss.
        """
        if self.info is None:
            raise RuntimeError("load a checkpoint first")
        info, device = self.info, self.device
        t0 = time.perf_counter()
        height, width = frame_bgr.shape[:2]
        w, h = input_size(width, height, short_side or info.short_side)
        rgb = np.array(Image.fromarray(frame_bgr[:, :, ::-1]).resize((w, h), Image.BICUBIC))
        x = torch.from_numpy(rgb).to(device).permute(2, 0, 1).float().div_(255.0)
        x = ((x - self._mean) / self._std)[None]
        if self.precision == "fp16":
            x = x.half()
        t1 = time.perf_counter()

        disparity, features = self._da2(x)
        _sync(device)
        t2 = time.perf_counter()

        gw, gh = w // PATCH * info.patch_multiple, h // PATCH * info.patch_multiple
        disparity = disparity[0]
        disp_grid = resize(disparity[None], (gh, gw))[0]
        zeros = torch.zeros_like(disp_grid)
        parts = []
        if self._inputs.features:
            parts.append(resize(features[0], (gh, gw)))
        if self._inputs.depth:
            mean = disp_grid.mean()
            parts.append((disp_grid / mean if mean > 0 else disp_grid)[None])
        if self._inputs.temporal:
            parts.append(zeros[None])
        zero_filled = [g for g in info.zero_filled if g != "radar"]
        shown = None
        if self._inputs.radar:
            channels = self._radar_channels(radar, disparity, (width, height), (gw, gh))
            if channels is None:
                zero_filled.append("radar")
                parts += [zeros[None], zeros[None]]
            else:
                parts += [torch.from_numpy(c).to(device)[None] for c in channels]
                shown = (radar[:, :3] / np.array([width, height, 1.0])).astype(np.float32)
        logit = self._head(torch.cat(parts)[None])[0, 0]
        if calibrated:
            logit = logit - math.log(info.pos_weight)
        probability = torch.sigmoid(-logit)
        confidence = probability.mul(255).round().to(torch.uint8).cpu().numpy()
        stats = scores = None
        if boxes is not None and len(boxes):
            disparity_np, probability_np = disparity.cpu().numpy(), probability.cpu().numpy()
            stats = box_stats(disparity_np, probability_np, boxes[:, 1:5], (width, height))
            scores = box_scores(disparity_np, probability_np, boxes, lidar, (width, height))
        t3 = time.perf_counter()

        lo, hi = self._display_range(disp_grid)
        span = max(hi - lo, 1e-6)

        def to_u8(d: torch.Tensor) -> np.ndarray:
            return ((d - lo) / span).clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy()

        depth, depth_grid = to_u8(disparity), to_u8(disp_grid)
        t4 = time.perf_counter()
        timing = {"preprocess": t1 - t0, "depth": t2 - t1, "head": t3 - t2, "display": t4 - t3}
        return FrameResult(rgb, depth, confidence, depth_grid, (lo, hi), {k: v * 1e3 for k, v in timing.items()},
                           tuple(zero_filled), stats, scores, shown)
