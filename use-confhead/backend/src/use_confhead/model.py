"""One RGB frame -> the depth of Depth Anything V2 and the confidence of a head.

The frame goes through the steps of the cache build: the same resize and
normalization, the same decoder tap, and the same area average onto the grid.
The head then reads the channel groups of its training. A camera or a video
file gives the decoder features and the depth. It gives no temporal spread and
no radar, because those need camera poses, a metric fit, and radar points, so
their channels are filled with zeros and named in `HeadInfo.zero_filled`.

Two changes make Depth Anything faster on Apple GPUs, and neither changes the
method. Attention runs through `scaled_dot_product_attention`, which gives the
output of the vendored attention to 1e-5. "fp16" runs the model with half
precision weights, which changes the disparity in the third decimal place.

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
from confhead.cache.build import resize
from confhead.depth import IMAGENET_MEAN, IMAGENET_STD, PATCH, FrozenDepthAnything, input_size, pick_device, tap_channels
from confhead.depth_anything_v2.dinov2_layers.attention import MemEffAttention
from confhead.head import load_head
from PIL import Image

from .assets import LocalRun, da2_path

GROUPS = ("features", "depth", "temporal", "radar")
LIVE_GROUPS = ("features", "depth")
PRECISIONS = ("fp32", "fp16")
RANGE_PERCENTILES = (1.0, 99.0)
RANGE_SMOOTHING = 0.9


@dataclass(frozen=True)
class HeadInfo:
    name: str
    channels: int
    groups: tuple[str, ...]
    zero_filled: tuple[str, ...]  # groups of the head that a live stream cannot give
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


def describe(run: LocalRun) -> HeadInfo:
    """The settings of a checkpoint, read from the file without building a model."""
    fields = torch.load(run.path, map_location="cpu")
    inputs, model, grid = fields["inputs"], fields["cache"]["model"], fields["cache"]["grid"]
    groups = tuple(g for g in GROUPS if inputs[g])
    history = fields.get("history") or []
    return HeadInfo(
        name=run.name, channels=fields["in_channels"], groups=groups,
        zero_filled=tuple(g for g in groups if g not in LIVE_GROUPS),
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

    @torch.inference_mode()
    def infer(self, frame_bgr: np.ndarray, short_side: int | None = None, calibrated: bool = True) -> FrameResult:
        """frame_bgr: (H, W, 3) uint8 as OpenCV reads it. short_side: the model input size, None for the trained one.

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
        if self._inputs.radar:
            parts += [zeros[None], zeros[None]]
        logit = self._head(torch.cat(parts)[None])[0, 0]
        if calibrated:
            logit = logit - math.log(info.pos_weight)
        confidence = torch.sigmoid(-logit).mul(255).round().to(torch.uint8).cpu().numpy()
        t3 = time.perf_counter()

        lo, hi = self._display_range(disp_grid)
        span = max(hi - lo, 1e-6)

        def to_u8(d: torch.Tensor) -> np.ndarray:
            return ((d - lo) / span).clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy()

        depth, depth_grid = to_u8(disparity), to_u8(disp_grid)
        t4 = time.perf_counter()
        timing = {"preprocess": t1 - t0, "depth": t2 - t1, "head": t3 - t2, "display": t4 - t3}
        return FrameResult(rgb, depth, confidence, depth_grid, (lo, hi), {k: v * 1e3 for k, v in timing.items()})
